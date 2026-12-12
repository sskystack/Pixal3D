"""Control the final call of HR L0/H5 on a shared sparse Euler state."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from bench_fp32_draftmap import score_variants, probabilities, phase_route
from trace_bf16_dit import (ScoreOverride, SparseConfig, QuantConfig, attention,
    executor, models, samplers, build_layout, route_mask, masked_attention, stage_input)
from pixal3d.modules.sparse import SparseTensor

ROOT = Path('/data/zhouchongtian')
WORK = ROOT / 'pixal-neighbor-hr-1208'
MODEL = ROOT / 'pixal3d-4090/models/local-init-20261202/Pixal3D'
MODES = ('base', 'reverse', 'log', 'row', 'diag', 'fp32', 'oracle')
H = 5

def masks(plan):
    ids, lo, hi = plan
    return (route_mask(ids, lo + hi, ids.size(2)), route_mask(ids, lo, ids.size(2)))

def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n')

def errors(qkv, mixed, mask, blocks, subset):
    q, k, v = [x.transpose(0, 1).float().contiguous() for x in qkv]
    logits = (q[:, subset] @ k.transpose(1, 2)) * q.shape[-1]**-.5
    use = mask[:, blocks[subset]][:, :, blocks]
    dense = logits.softmax(-1) @ v
    sparse = masked_attention(logits, use, v)
    mixed = mixed[subset].transpose(0, 1).float()
    return torch.stack([x.square().sum((1,2)) for x in
        (dense, sparse-dense, mixed-sparse, mixed-dense)], dim=1).cpu().tolist()

def rank(score):
    return score.flatten().argsort(descending=True, stable=True).argsort().view_as(score)

def even_budget(score, k, n16):
    b = len(score)
    rows = torch.arange(b, device=score.device)
    idx = score.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    def quota(n):
        return (n // b + (rows < n % b).long())[:, None]
    return (idx < quota(k)).float() + (idx < quota(n16)).float()

class Audit:
    def __init__(self, layout, output):
        self.layout = layout
        self.blocks = layout.inverse.long() // 64
        self.b = len(layout.counts.flatten())
        self.output = output
        # Uniform across active token IDs. No ray or defect labels are used.
        self.subset = torch.randperm(len(self.blocks), generator=torch.Generator().manual_seed(1212))[:128].cuda()
        self.score = ScoreOverride("bf16")
        self.original = attention.draft_attention2
        self.pack = executor.sm89_h3_materialize_route
        self.step = 0
        self.layer = -1
        self.mode = 'base'
        self.record = dict(arms={}, samples=self.subset.cpu().tolist(), scan={})
        self.saved = {}

    def scoring(self, q, k, qm, km, *, maxpool_weight):
        scores = self.score.score(q, k, qm, km, maxpool_weight=maxpool_weight)
        if self.step == 12 and self.layer == 0:
            s = scores[0,H]
            if self.mode == 'base':
                w = float(maxpool_weight)
                mean, mx = [z[0,H].bfloat16().float() for z in score_variants(q,k,qm,km,w)]
                pf = probabilities(mean,mx,w,log=False)
                assert torch.equal(s, pf.bfloat16().float())
                self.log = probabilities(mean.double(),mx.double(),w,log=True)
                self.base_s = s.clone()
                self.saved.update(score=s, fp32=pf, log_score=self.log, mean=mean, maxpool=mx)
                self.record['weight_max'] = w
            else:
                assert torch.equal(s, self.base_s)
        return scores

    def route(self, scores, anchors, ids, **opts):
        plan = self.score.route(scores, anchors, ids, **opts)
        if self.step != 12 or self.layer != 0:
            return plan
        s = scores[0,H]
        keep, low = [a[H] for a in masks((plan.block_ids, plan.fp8_counts, plan.fp16_counts))]
        k = int(keep.sum())
        n16 = k-int(low.sum())
        r = rank(s)
        assert torch.equal(r < k, keep) and torch.equal(r < n16, keep & ~low)
        if self.mode == 'base':
            self.k, self.n16 = k, n16
            self.record.update(blocks=self.b, kept=k, fp16=n16, zero_total=int((s==0).sum()),
                zero_kept=int(((s==0)&keep).sum()), missed_self_zero=int((~keep.diag() & (s.diag()==0)).sum()))
        if self.mode in ('base','fp32','oracle'):
            return plan
        if self.mode == 'reverse':
            # Encode only the tie priority of zeros. Nonzero values are untouched.
            reverse = torch.arange(-s.numel(), 0, device=s.device, dtype=s.dtype).view_as(s)
            priority = rank(torch.where(s==0, reverse, s))
        elif self.mode == 'log':
            priority = rank(self.log)
        elif self.mode == 'diag':
            priority = r.clone()
            row = (~keep.diag()).nonzero().flatten()
            assert keep[row].any(-1).all()
            drop = r.masked_fill(~keep,-1)[row].argmax(-1)
            priority[row, row], priority[row, drop] = r[row, drop], r[row, row]
        if self.mode == 'row':
            labels = even_budget(s,k,n16)
        else:
            labels = (priority < k).float() + (priority < n16).float()
        if self.mode == 'reverse':
            assert torch.equal((labels>0)[s>0], keep[s>0])
        if self.mode == 'diag':
            assert torch.equal((labels>0).sum(-1),keep.sum(-1))
            assert torch.equal((labels==1).sum(-1),low.sum(-1))
        changed = scores.clone()
        changed[0,H] = labels
        return phase_route(changed, self.score.router, opts)

    def materialize(self,*args,**kw):
        out = self.pack(*args, **kw)
        if self.step == 12:
            self.physical = out
        return out

    def evaluate(self, parts, out, keep, low):
        actual = out.feats[:,H].float()
        q,k,v = [x[:,H].float().contiguous() for x in parts]
        m = keep[H]
        if self.mode == 'base':
            self.pre = tuple(t.clone() for t in parts)
            self.reference = (keep.clone(), low.clone())
            self.other = out.feats.clone()
            self.dense = torch.empty_like(q)
            self.self_weight = torch.empty(len(q), device=q.device)
            self.unique = torch.empty_like(self.self_weight,dtype=torch.bool)
        else:
            assert all(torch.equal(a,b) for a,b in zip(parts,self.pre))
            for a,b in zip((keep,low),self.reference):
                assert torch.equal(a[:H],b[:H]) and torch.equal(a[H+1:],b[H+1:])
            assert torch.equal(self.other[:,:H],out.feats[:,:H]) and torch.equal(self.other[:,H+1:],out.feats[:,H+1:])
        assert int(m.sum()) == self.k and int(low[H].sum()) == self.k-self.n16
        sparse = torch.empty_like(q)
        for start in range(0, len(q), 384):
            ix = torch.arange(start,min(start+384,len(q)),device=q.device)
            logits = (q[ix] @ k.T) * q.shape[-1]**-.5
            if self.mode == 'base':
                p = logits.softmax(-1)
                self.dense[ix] = p @ v
                self.self_weight[ix] = p.gather(1,ix[:,None]).flatten()
                self.unique[ix] = (logits >= logits.gather(1,ix[:,None])).sum(-1)==1
            sparse[ix] = masked_attention(logits,m[self.blocks[ix]][:,self.blocks],v)
        result = out
        used = actual
        if self.mode in ('fp32','oracle'):
            f = out.feats.clone()
            f[:,H] = (sparse if self.mode=='fp32' else self.dense).to(f.dtype)
            result = out.replace(f)
            used = f[:,H].float()
        def relative(delta):
            return float(delta.norm()/self.dense.norm())
        self.saved[self.mode+'_mask'] = m
        self.saved[self.mode+'_low'] = low[H]
        self.saved.update(blocks=self.blocks, self_weight=self.self_weight, unique=self.unique)
        self.record['arms'][self.mode] = dict(missed=int((~m.diag()).sum()),
            missed_tokens=int((~m.diag()[self.blocks]).sum()), zero_rows=int((~m.any(1)).sum()),
            mask_rel=relative(sparse-self.dense), execution_rel=relative(actual-sparse),
            used_rel=relative(used-self.dense), h5_equals_value=bool(torch.equal(self.dense,v)),
            all_unique_self=bool(self.unique.all()), min_self_weight=float(self.self_weight.min()))
        return result

    def routed(self, qkv, *, operands=None, **kw):
        self.layer = kw['layer']
        out = self.original(qkv,operands=operands,**kw)
        if self.step == 12 and (self.mode == 'base' or self.layer == 0):
            parts = operands if operands is not None else qkv.feats.unbind(1)
            keep,low = masks(self.physical)
            if self.mode == 'base':
                self.record['scan'][self.layer] = errors(parts,out.feats,keep,self.blocks,self.subset)
            if self.layer == 0:
                out = self.evaluate(parts,out,keep,low)
        return out

    def install(self, stack):
        for obj,key,fn in [(executor,'materialize_ragged_2d_layout',lambda *a,**kw:self.layout),
                           (executor,'sm89_h3_draft_probability',self.scoring),
                           (executor,'_route_sm89_probability',self.route),
                           (executor,'sm89_h3_materialize_route',self.materialize),
                           (attention,'draft_attention2',self.routed)]:
            stack.enter_context(patch.object(obj,key,fn))

def load_ref(sample, mode):
    if sample == '0_img':
        path = WORK/'block128-study'/('sdpa' if mode=='sdpa' else 'bf16/64_bf16')
    else:
        path = ROOT/'pixal-cross-holes-1210/latents'/sample/('sdpa' if mode=='sdpa' else 'dynamic_bare')
    return torch.load(path/'shape_hr.pt',map_location='cpu',weights_only=True)

@torch.inference_mode()
def sample_one(sample, dst, model, sc):
    dst.mkdir(exist_ok=True,parents=True)
    sampler = getattr(samplers,sc['name'])(**sc['args'])
    x,c,n = stage_input(model,'hr',WORK/'results'/sample/'sdpa',WORK/'sparse-fixed-fixtures'/sample)
    native = executor.materialize_ragged_2d_layout(x.coords.device,frames=1,height=1,width=len(x.coords),
                                                 logical_block=64,enable_anchors=False)
    layout,_ = build_layout(x.coords,native)
    audit = Audit(layout,dst)
    orig = sampler.sample_once
    def step(model, state, *a, **kw):
        audit.step += 1
        if audit.step == 12:
            audit.last = (state, a, kw)
        return orig(model,state,*a,**kw)
    coords,ref = load_ref(sample,'sdpa')
    bc,base = load_ref(sample,'base')
    assert torch.equal(x.coords.cpu(),coords) and torch.equal(coords,bc)
    torch.save((coords,ref),dst/'sdpa.pt')
    with ExitStack() as stack:
        audit.install(stack)
        for mode in MODES:
            audit.mode = mode
            if mode == 'base':
                with patch.object(sampler,'sample_once',step):
                    res = sampler.sample(model,x,cond=c,neg_cond=n,verbose=False,**sc['params'])
                assert audit.step==12 and audit.score.calls==630 and len(audit.record['scan'])==30
                feats = res.samples.feats.cpu()
                assert torch.equal(feats,base), 'sparse trajectory mismatch'
                audit.record['baseline_verified'] = True
            else:
                state, args, kwargs = audit.last
                feats = orig(model,state,*args,**kwargs).pred_x_prev.feats.cpu()
            assert torch.isfinite(feats).all()
            a = audit.record['arms'][mode]
            a['latent_rel'] = float((feats-ref).float().norm()/ref.float().norm())
            a['same_as_base'] = bool(torch.equal(feats,base))
            torch.save((coords,feats),dst/(mode+'.pt'))
            print(sample,mode,a,flush=True)
            write(dst/'audit.json',audit.record)
    np.savez_compressed(dst/'masks.npz', **{k:v.cpu().numpy() for k,v in audit.saved.items()})
    print('SAMPLE_DONE',sample,torch.cuda.max_memory_allocated()/2**30,flush=True)

@torch.inference_mode()
def run(args):
    cfg = json.loads((MODEL/'pipeline.json').read_text())['args']
    torch.set_float32_matmul_precision('highest')
    if not args.decode:
        model = models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
        for i,b in enumerate(model.blocks):
            b.self_attn.draft_attention2_options = dict(backend='anemoi',layer=i,
                sparse_config=SparseConfig(sparsity_ratio=.5),quant_config=QuantConfig(int8_ratio=.75,fp16_ratio=.25))
        for sample in args.samples:
            dst = args.dir/sample
            if not (dst/'masks.npz').exists():
                sample_one(sample,dst,model,cfg['shape_slat_sampler'])
                gc.collect()
                torch.cuda.empty_cache()
    else:
        decoder = models.from_pretrained(str(MODEL/cfg['models']['shape_slat_decoder'])).eval().cuda()
        decoder.low_vram = True
        decoder.set_resolution(1024)
        std,mean = [torch.tensor(cfg['shape_slat_normalization'][k],device='cuda') for k in ('std','mean')]
        for sample in args.samples:
            for mode in ('sdpa', *MODES):
                dst = args.dir/sample
                if (dst/(mode+'.npz')).exists():
                    continue
                coords,h = torch.load(dst/(mode+'.pt'),map_location='cpu',weights_only=True)
                mesh = decoder(SparseTensor(coords=coords.cuda(),feats=h.cuda()*std+mean))[0]
                v,f = mesh.vertices.float().cpu().numpy(),mesh.faces.int().cpu().numpy()
                assert np.isfinite(v).all() and len(f)
                np.savez(dst/(mode+'.npz'),vertices=v,faces=f)
                print('DECODED',sample,mode,len(v),len(f),torch.cuda.max_memory_allocated()/2**30,flush=True)
                del mesh

if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', type=Path)
    ap.add_argument('samples',nargs='+')
    ap.add_argument('--decode',action='store_true')
    run(ap.parse_args())
