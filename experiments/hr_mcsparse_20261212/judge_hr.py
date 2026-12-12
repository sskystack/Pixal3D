"""Evaluate complete HR sampling on the images used in the single-call judge."""
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch
from pixal3d import models
from pixal3d.modules.sparse import SparseTensor
from pixal3d.modules.sparse.attention import modules as attention
from pixal3d.pipelines import samplers

from judge_sm8x import POLICIES, install, digest, load, save, check, sha, negative, same


def fixture(root, sample):
    folder = root/'replay'
    manifest = json.loads((folder/f'{sample}-mc15-manifest.json').read_text())
    info = manifest['fixture']
    d = load(folder/info['name'],info['sha256'])
    x = SparseTensor(coords=d['coords'].cuda(),feats=d['noise'].cuda())
    proj,g = d['proj'].cuda(),d['global_features'].cuda()
    c = {'global':g,'proj':x.replace(proj)}
    neg = {'global':torch.zeros_like(g),'proj':x.replace(torch.zeros_like(proj))}
    return x,c,neg,info['sha256']


def trial(model,sc,inputs,backend,args,dest,name,profile):
    sampler = getattr(samplers,sc['name'])(**sc['args'])
    x,c,neg = inputs
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with ExitStack() as st:
        if backend!='sdpa':
            options = args.options[0] if backend=='sm8x' else None
            ctrl = st.enter_context(install(model,sampler,attention,POLICIES[args.policy],
                                            len(x.coords),backend,options))
        else:
            assert all(b.self_attn.draft_attention2_options is None for b in model.blocks)
        original = sampler.sample_once
        times = []
        traces = []
        def step(*a,**kw):
            i = len(times)+1
            a0,b0 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a0.record()
            if profile and i in (1,2):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as prof:
                    out = original(*a,**kw)
                    torch.cuda.synchronize()
                trace = dest/f'{name}-step{i}.json.gz'
                prof.export_chrome_trace(str(trace))
                assert trace.stat().st_size>1024
                traces.append(trace.name)
            else:
                out = original(*a,**kw)
            b0.record()
            times.append((a0,b0))
            return out
        st.enter_context(patch.object(sampler,'sample_once',step))
        torch.cuda.synchronize()
        begin = time.perf_counter()
        result = sampler.sample(model,x,cond=c,neg_cond=neg,verbose=False,**sc['params'])
        torch.cuda.synchronize()
        stop = time.perf_counter()
        peak = torch.cuda.max_memory_allocated()
        assert len(result.pred_x_t)==len(result.pred_x_0)==len(times)==12
        checks = ctrl.finish() if backend!='sdpa' else None
    steps = [a.elapsed_time(b) for a,b in times]
    assert min(steps)>0
    assert all(b.self_attn.draft_attention2_options is None for b in model.blocks)
    check(result.samples.coords,x.coords,'coordinates')
    assert torch.isfinite(result.samples.feats).all()
    data = dict(backend=backend,hr_s=stop-begin,setup_s=begin-start,total_s=stop-start,
                first_s=steps[0]/1000,reuse_phase_s=sum(steps[1:])/1000,
                step_ms=steps,peak_bytes=peak,audit=checks,traces=traces)
    # The timed region ends before any hash, CPU comparison or serialization.
    y = result.samples.feats.cpu().clone()
    data['latent_sha256'] = digest(y)
    if args.with_steps:
        for key in ('pred_x_t','pred_x_0'):
            parts = getattr(result,key)
            assert all(torch.equal(x.coords,t.coords) for t in parts)
            data[key] = [digest(t.feats) for t in parts]
    return y,data


def run(args,dest,record):
    assert args.model and args.hr_cycles>=1
    cfg = json.loads((args.model/'pipeline.json').read_text())['args']
    sc = cfg['shape_slat_sampler']
    model = models.from_pretrained(str(args.model/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
    record.update(hr_judge=sha(Path(__file__)),sampler=sc,model_config=sha(args.model/'pipeline.json'),
                  options=args.options[0],policy=args.policy,summary={})
    with_candidate = args.options[0] is not None
    paths = ['ada']+(['sm8x'] if with_candidate else [])+(['sdpa'] if args.with_sdpa else [])
    if args.kind=='hr-profile':
        order = paths
    else:
        order = (paths+paths[::-1])*args.hr_cycles
    for sample in args.samples:
        x,c,neg,src = fixture(args.root,sample)
        n = len(x.coords)
        truth = {}
        steps = {}
        for i,path in enumerate(paths+order):
            warm = i<len(paths)
            trace = args.kind=='hr-profile' and not warm
            label = f'{sample}-{i}-{path}'
            y,data = trial(model,sc,(x,c,neg),path,args,dest,label,trace)
            key = 'sdpa' if path=='sdpa' else 'ada'
            if key not in truth:
                assert path==key
                truth[key] = y
                assert negative(y)
                if args.with_steps:
                    steps[key] = (data['pred_x_t'],data['pred_x_0'])
                legacy = args.root/sample/(('sdpa' if key=='sdpa' else args.policy)+'.pt')
                if legacy.exists():
                    coords,h = load(legacy)
                    check(coords,x.coords.cpu(),'input coordinates')
                    data['previous_device_exact'] = same(h,y.float())
                    if torch.cuda.get_device_capability()==(8,9):
                        assert data['previous_device_exact']
            check(y,truth[key],label)
            if args.with_steps:
                assert steps[key]==(data['pred_x_t'],data['pred_x_0']),label
            data.update(sample=sample,fixture=src,tokens=n,index=i,warmup=warm,profile=trace,exact=True)
            record['rows'].append(data)
            save(dest/'partial.json',record)
            print('HR',label,'warm' if warm else 'measure',round(data['hr_s'],4),
                  data['latent_sha256'][:16],flush=True)
        if args.kind!='hr-profile':
            summary = {}
            for path in paths:
                rows = [r for r in record['rows'] if r['sample']==sample and
                        r['backend']==path and not r['warmup']]
                assert len(rows)==2*args.hr_cycles
                fields = ('hr_s','first_s','reuse_phase_s','total_s','peak_bytes')
                stats = {k:statistics.median(r[k] for r in rows) for k in fields}
                t = [r['hr_s'] for r in rows]
                summary[path] = dict(**stats,spread=(max(t)-min(t))/stats['hr_s'],trials=len(rows))
            record['summary'][sample] = summary
        del x,c,neg
    record['ok'] = True
