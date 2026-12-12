"""Capture a few actual post-RoPE MC calls, never in a timed run.

Inputs stay in the private run directory. The end-of-trajectory comparison
protects against accidentally recording a different policy, CFG branch or seed.
"""
import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from factor import MODEL, WORK, models, samplers, stage_input, attention, dump
from pixal_mc import install, POLICIES


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for buf in iter(lambda: f.read(8 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def save(path, data):
    tmp = path.with_suffix('.part')
    torch.save(data, tmp)
    tmp.replace(path)
    return dict(name=path.name, sha256=digest(path), bytes=path.stat().st_size)


def capture(model, sc, root, sample, mode, plan):
    work = root / sample
    dest = root / 'replay'
    dest.mkdir(exist_ok=True)
    x,c,neg = stage_input(model,'hr',WORK/'results'/sample/'sdpa',WORK/'sparse-fixed-fixtures'/sample)
    n = len(x.coords)
    fixture = dest / f'{sample}-input.pt'
    inputs = dict(coords=x.coords.cpu(), noise=x.feats.cpu(), proj=c['proj'].feats.cpu(),
                  global_features=c['global'].cpu())
    info = save(fixture, inputs)
    rows = []
    sampler = getattr(samplers,sc['name'])(**sc['args'])
    with ExitStack() as st:
        ctrl = st.enter_context(install(model,sampler,attention,POLICIES[mode],n))
        def call(qkv, *, operands=None, layer, **kw):
            slot = 'cond' if ctrl.step_calls < 30 else 'uncond'
            key = ctrl.step, layer, slot
            y = ctrl.attention(qkv,operands=operands,layer=layer,**kw)
            if key not in plan:
                return y
            q,k,v = operands if operands is not None else qkv.feats.unbind(1)
            cache = ctrl.ctx._cache_slots[slot][layer]
            assert cache.residual_matches_perm() and cache._cached_lengths is None
            path = dest / f'{sample}-{mode}-s{ctrl.step:02d}-l{layer:02d}-{slot}.pt'
            meta = dict(sample=sample, mode=mode, step=ctrl.step, layer=layer, slot=slot,
                        phase=cache.mode, n=n, shape=list(q.shape),
                        strides=[list(t.stride()) for t in (q,k,v)], top=ctrl.top)
            def cpu(x):
                return x.detach().contiguous().cpu()
            d = dict(q=cpu(q), k=cpu(k), v=cpu(v), perm=cpu(cache._cached_perm),
                     indices=cpu(cache._cached_indices), residual=cpu(cache.get_residual(q.device)),
                     out=cpu(y.feats), **meta)
            rows.append(dict(**meta, **save(path,d)))
            print('CAPTURE', path.name, meta['strides'], d['perm'].dtype,
                  d['indices'].shape,d['residual'].shape,flush=True)
            return y
        st.enter_context(patch.object(attention,'draft_attention2',call))
        result = sampler.sample(model,x,cond=c,neg_cond=neg,verbose=False,**sc['params'])
        torch.cuda.synchronize()
        data = ctrl.finish()
    co,h = torch.load(work/f'{mode}.pt',map_location='cpu',weights_only=True)
    assert torch.equal(co,result.samples.coords.cpu())
    assert torch.equal(h.view(torch.int32),result.samples.feats.float().cpu().view(torch.int32))
    assert len(rows)==len(plan)
    dump(dest/f'{sample}-{mode}-manifest.json',
         dict(sample=sample,mode=mode,fixture=info,cases=rows,counts=data['counts'],
              reference_equal=True,device=torch.cuda.get_device_name(),torch=str(torch.__version__)))
    print('EXACT_TRAJECTORY',sample,mode,flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('samples',nargs='+')
    p.add_argument('--mode',default='mc15',choices=('mc15','mc42'))
    p.add_argument('--compact',action='store_true')
    a = p.parse_args()
    torch.set_float32_matmul_precision('highest')
    cfg = json.loads((MODEL/'pipeline.json').read_text())['args']
    model = models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
    for i,s in enumerate(a.samples):
        plan = {(2,1,'cond')}
        if not a.compact and i==0:
            plan.update(((1,1,'cond'),(7,15,'uncond'),(12,29,'cond')))
        capture(model,cfg['shape_slat_sampler'],a.root,s,a.mode,plan)
        gc.collect()


if __name__=='__main__':
    main()
