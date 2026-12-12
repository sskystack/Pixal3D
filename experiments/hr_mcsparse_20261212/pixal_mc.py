"""Batch-one Pixal3D HR self-attention adapter for the public MC-Sparse backend.

Install on a single HR sampler only. Pixal3D invokes all blocks once for the
positive branch, then again for the negative branch while CFG is active.
All branch metadata must be tracked separately. The adapter owns no weights.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, asdict
from unittest.mock import patch
import torch
from mcsparse.kernels.flash_mcsa import token_sparse as mc


@dataclass(frozen=True)
class Policy:
    density: float = .15
    anchors: tuple = (1,)  # One-based Euler steps
    full_layers: tuple = (0,)  # Zero-based blocks
    pca: bool = True
    residual: bool = True

    def config(self):
        assert self.anchors[0]==1 and all(1<=i<=12 for i in self.anchors)
        steps=[i-1 for i in self.anchors]
        return mc.TokenSparseConfig(topk=self.density, full_steps=steps,
               calibrate_steps=steps, full_layers=list(self.full_layers),
               bias_correction=self.residual, pca_reorder=self.pca,
               pca_pow_iters=4, selection_mode='topk', BLKQ=128, tile_n=128)


POLICIES = {
    'mc15':Policy(), 'mc50':Policy(.50), 'mc25':Policy(.25), 'mc42':Policy(.42),
    'nores15':Policy(residual=False), 'nosort15':Policy(pca=False),
    'refresh6':Policy(anchors=(1,6)), 'refresh10':Policy(anchors=(1,10)),
    'refresh3x':Policy(anchors=(1,6,10)),
    'noL0':Policy(full_layers=()), 'dense':Policy(full_layers=tuple(range(30))),
}


def to_bhld(t):
    return t.transpose(0,1).unsqueeze(0).contiguous()


def portable_forward(ctx, layer, q, k, v):
    out = ctx.forward(layer, to_bhld(q), to_bhld(k), to_bhld(v))
    return out.squeeze(0).transpose(0, 1).contiguous()


def runner_for(backend, options=None):
    if backend == 'sm8x':
        if __package__:
            from .sm8x import make_runner
        else:
            from sm8x import make_runner
        return make_runner(**(options or {}))
    if options or backend not in ('ada', 'hopper'):
        raise ValueError((backend, options))
    return portable_forward


class Controller:
    def __init__(self, policy, backend, n, options=None):
        self.policy = policy
        self.backend = backend
        self.runner = runner_for(backend, options)
        self.ctx = mc.TokenSparseContext(policy.config())
        self.n = n
        self.step = self.step_calls = self.calls = 0
        self.stats = []
        self.events = []
        self.counts = dict(full=0, full_calibrate=0, reuse=0, corrected=0)
        self.meta = {}
        self.top = min(n, ((max(1,int(n*policy.density))+127)//128)*128)

    def attention(self, qkv, *, operands=None, layer, **kwargs):
        assert self.step_calls % 30 == layer and self.step_calls < 60
        assert self.ctx._sc == self.step-1 and len(qkv.layout)==1
        slot = 'cond' if self.step_calls < 30 else 'uncond'
        q,k,v = operands if operands is not None else qkv.feats.unbind(1)
        if not self.meta:
            self.meta = dict(shape=list(q.shape), dtype=str(q.dtype), strides=list(q.stride()))
        assert q.dtype==k.dtype==v.dtype==torch.bfloat16 and q.size(0)==self.n
        if layer in self.policy.full_layers:
            mode = 'full'
            # This block never participates in calibration, including on anchors.
            out = torch.nn.functional.scaled_dot_product_attention(
                  *[a.transpose(0,1).unsqueeze(0) for a in (q,k,v)]).squeeze(0).transpose(0,1).contiguous()
        else:
            with self.ctx.cache_context(slot):
                cache = self.ctx._gc(layer)
                mode = cache.mode
                assert mode == ('full_calibrate' if self.step in self.policy.anchors else 'reuse')
                if mode=='reuse':
                    assert cache.has_cache and cache.has_residual == self.policy.residual
                    self.counts['corrected']+=int(cache.has_residual)
                out = self.runner(self.ctx, layer, q, k, v)
                if mode=='full_calibrate':
                    gi=cache._cached_indices
                    assert gi.shape==(1,q.size(1),(self.n+127)//128,self.top)
                    assert cache._cached_lengths is None
                    assert cache.has_residual == self.policy.residual
                    assert (cache._cached_perm is not None) == self.policy.pca
                    if layer==next(i for i in range(30) if i not in self.policy.full_layers):
                        self.stats.append((slot,self.step,gi.amin(),gi.amax()))
        self.step_calls+=1
        self.calls+=1
        self.counts[mode]+=1
        assert out.shape == q.shape and out.dtype == q.dtype and out.is_contiguous()
        return qkv.replace(out)

    def begin(self):
        self.step+=1
        self.step_calls=0
        event=torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append([event])

    def end(self):
        assert self.step_calls == (60 if self.step<=9 else 30), (self.step,self.step_calls)
        self.ctx.step()
        event=torch.cuda.Event(enable_timing=True)
        event.record()
        self.events[-1].append(event)

    def finish(self):
        assert self.step==12 and self.calls==630
        assert not mc._FALLBACK_WARNED, mc._FALLBACK_WARNED
        for slot,step,lo,hi in self.stats:
            assert 0<=int(lo)<=int(hi)<self.n
        a=sum(2 if i<=9 else 1 for i in self.policy.anchors)
        nl=30-len(self.policy.full_layers)
        dense=21*(30-nl)
        cal=a*nl
        reuse=(21-a)*nl
        assert self.counts==dict(full=dense,full_calibrate=cal,reuse=reuse,
                                 corrected=reuse if self.policy.residual else 0)
        if nl:
            u,v=[self.ctx._cache_slots[x] for x in ('cond','uncond')]
            assert len(u)==len(v)==nl and u.keys()==v.keys()
            for i in u:
                assert u[i]._cached_indices.data_ptr()!=v[i]._cached_indices.data_ptr()
        pairs=(dense+cal+reuse*self.top/self.n)/630
        return dict(policy=asdict(self.policy), backend=self.backend, calls=self.calls, **self.meta,
                    counts=self.counts, selected_kv=self.top if nl else self.n,
                    selected_fraction=self.top/self.n if nl else 1.,
                    attention_pair_ratio=pairs, fallbacks=0, distinct_cfg_slots=bool(nl),
                    # Include extra sparse evaluation at anchors and the second QK pass separately.
                    extra_sparse_calls=cal*int(self.policy.residual), extra_score_calls=cal,
                    step_ms=[a.elapsed_time(b) for a,b in self.events])


@contextmanager
def install(model, sampler, module, policy, n, backend='ada', options=None):
    assert len(model.blocks)==30
    ctrl = Controller(policy, backend, n, options)
    with ExitStack() as stack:
        if backend in ('ada','sm8x'):
            if __package__:
                from . import ada
            else:
                import ada
            ada.install(stack,ctrl.ctx)
        elif backend=='hopper':
            assert torch.cuda.get_device_capability()[0]==9
        else:
            raise ValueError(backend)
        for i,block in enumerate(model.blocks):
            stack.enter_context(patch.object(block.self_attn,'draft_attention2_options',
                                             dict(layer=i,backend='anemoi')))
        stack.enter_context(patch.object(module,'draft_attention2',ctrl.attention))
        orig = sampler.sample_once
        def take(*a,**kw):
            ctrl.begin()
            result=orig(*a,**kw)
            ctrl.end()
            return result
        stack.enter_context(patch.object(sampler,'sample_once',take))
        yield ctrl
