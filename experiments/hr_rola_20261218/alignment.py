"""Measurement on a frozen DA15 path. Outputs of the probes never feed the sampler."""
from unittest.mock import patch
import torch


class Alignment:
    """During a DA-only warmup, compare the real fusion increments to D-S per head."""
    fields = ('error2', 'sparse2', 'inc01_2', 'inc01_error', 'inc01_sparse',
              'after01_2', 'after09_2')

    def __init__(self, stack, model, attention, native_fusion):
        self.draft = attention.draft_attention2
        self.sdpa = attention.sparse_scaled_dot_product_attention
        self.fuse = native_fusion
        self.saved = None
        self.rows = []
        for b in model.blocks:
            hook = b.self_attn.rope.register_forward_pre_hook(self.pre)
            stack.callback(hook.remove)
        stack.enter_context(patch.object(attention, 'draft_attention2', self.observe))

    def pre(self, rope, args):
        assert self.saved is None
        q, k = args
        self.saved = (q.feats, k.feats, rope.phases_for(q))

    def observe(self, qkv, **kw):
        assert kw.get('linear_weight', 0.) == 0. and kw['layer'] == len(self.rows) % 30
        assert self.saved is not None
        qn, kn, phases = self.saved
        self.saved = None
        q, k, v = kw['operands']
        out = self.draft(qkv, **kw)
        sparse = out.feats
        assert q.shape == k.shape == v.shape == sparse.shape
        # Stack post-RoPE operands exactly as the unmodified SDPA arm does.
        dense = self.sdpa(qkv.replace(torch.stack((q, k, v), dim=1))).feats.float()
        s = sparse.float()
        e = dense - s
        def dot(a, b):
            return (a*b).sum(dim=(0, 2))
        e2, s2 = dot(e,e), dot(s,s)
        record = []
        for step in (1, 2):
            y = self.fuse(qn, kn, v, phases, sparse, .1, pair_step=step).float()
            z = self.fuse(qn, kn, v, phases, sparse, .9, pair_step=step).float()
            inc = y - s
            lo, hi = dense - y, dense - z
            record.append(torch.stack([e2, s2, dot(inc,inc), dot(inc,e), dot(inc,s),
                                       dot(lo,lo), dot(hi,hi)], -1))
        self.rows.append(torch.stack(record))
        return out

    def finish(self):
        assert self.saved is None and len(self.rows)==630
        rows = torch.stack(self.rows).cpu().numpy()
        assert rows.shape == (630, 2, 12, len(self.fields))
        return rows
