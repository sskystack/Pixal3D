"""Fixed inference judge for the Pixal3D MC-Sparse SM8x port.

No training, graph replay, timing-time instrumentation or synthetic tensors.
Run with launch.sh or an explicitly assigned, single physical CUDA device.
"""
import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import traceback

import torch
import triton

import ada
from pixal_mc import POLICIES, install, mc, runner_for


HERE = Path(__file__).resolve().parent
WARMUP, REPS, WINDOWS = 20, 35, 3


def sha(p):
    d = hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda: f.read(8 << 20), b''):
            d.update(data)
    return d.hexdigest()


def save(p,d):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)


def load(path,sha256=None):
    if sha256 and sha(path)!=sha256:
        raise RuntimeError(f'Bad SHA256 for {path}')
    return torch.load(path,weights_only=True,map_location='cpu')


def bits(x):
    return x.contiguous().view(torch.uint8)


def same(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and torch.equal(bits(a),bits(b))


def check(a,b,what):
    if not same(a,b):
        if a.dtype==b.dtype and a.shape==b.shape:
            num_bytes = int((bits(a)!=bits(b)).sum())
            raise AssertionError(f'{what}: {num_bytes} differing bytes')
        raise AssertionError(f'{what}: {a.dtype} {a.shape} != {b.dtype} {b.shape}')


def digest(t):
    return hashlib.sha256(bits(t).cpu().numpy().tobytes()).hexdigest()


def negative(x):
    bad = x.clone().contiguous()
    bits(bad).view(-1)[-1].bitwise_xor_(1)
    try:
        check(bad,x,'one-bit negative control')
    except AssertionError:
        return True
    raise AssertionError('Gate failed to reject one changed bit')


def device_snapshot():
    device = os.environ['CUDA_VISIBLE_DEVICES']
    assert device and ',' not in device
    def query(q):
        return subprocess.check_output(['nvidia-smi','-i',device,q,'--format=csv,noheader,nounits'],
                                       text=True).strip()
    s = query('--query-gpu=index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw')
    index,uuid,name,driver,total,mb,util,sm,temp,power = [x.strip() for x in s.split(',')]
    # Report counts only. No identities, commands or PIDs leave the server.
    rows = query('--query-compute-apps=pid').splitlines()
    external = sum(p.strip()!=str(os.getpid()) for p in rows)
    return dict(at=time.time(),index=index,uuid=uuid,name=name,driver=driver,total_mib=int(total),
                used_mib=int(mb),util=int(util),sm_clock=sm,temp=temp,power=power,others=external,
                quiet=not external and int(util)<=5 and int(mb)<512)


def time_window(fn,reps):
    torch.cuda.synchronize()
    a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin = time.perf_counter()
    a.record()
    for _ in range(reps):
        out = fn()
    b.record()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-begin
    return dict(wall_ms=elapsed*1000/reps,event_ms=a.elapsed_time(b)/reps,reps=reps),out


def profile(fn,path,reps):
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            out = fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    if path.stat().st_size<1024:
        raise RuntimeError('Missing profile')
    return out


def stats(rows):
    def series(label,metric):
        return [r[metric] for r in rows if r['run']==label]
    runs = sorted({r['run'] for r in rows})
    out = {}
    for key in runs:
        vals = series(key,'wall_ms')
        med = statistics.median(vals)
        out[key] = dict(wall_ms=med,event_ms=statistics.median(series(key,'event_ms')),
                        spread=(max(vals)-min(vals))/med,windows=len(vals))
    if 'candidate' in out:
        out['speedup'] = out['reference']['wall_ms']/out['candidate']['wall_ms']
        spread = max(out[k]['spread'] for k in runs)
        out['range_ok'] = spread<=.10
        out['gain_over_noise'] = 1-1/out['speedup']>max(.01,2*spread)
    return out


def manifests(folder,selected):
    for m in sorted(folder.glob('*-manifest.json')):
        meta = json.loads(m.read_text())
        if not meta['reference_equal']:
            raise ValueError(m)
        for item in meta['cases']:
            if any(Path(item['name']).match(pat) for pat in selected):
                yield item


def micro_case(path,item,options,args,dest):
    data = load(path,item['sha256'])
    n,h,d = data['shape']
    assert data['n']==n and (h,d)==(12,128)
    refdata = {k:data[k].cuda() for k in ('out','perm','indices','residual')}
    qkv = []
    for k,stride in zip(('q','k','v'),data['strides']):
        src = data[k]
        x = torch.empty_strided(src.shape,stride,device='cuda',dtype=src.dtype)
        qkv.append(x.copy_(src))
    assert all(x.dtype==torch.bfloat16 for x in qkv)
    perm,idx = refdata['perm'],refdata['indices']
    assert torch.equal(perm.sort(-1).values,torch.arange(n,device='cuda').expand(h,n))
    assert idx.shape==(1,h,(n+127)//128,data['top']) and idx.dtype==torch.int32
    assert int(idx.min())>=0 and int(idx.max())<n and not bool((idx.sort(-1).values.diff(dim=-1)==0).any())
    backends = [('reference','ada',None)]
    if options is not None:
        backends.append(('candidate','sm8x',options))
    layer = data['layer']
    phase = data['phase']
    info = dict(case=path.stem,phase=phase,sha256=item['sha256'],top=data['top'],n=n,
                strides=data['strides'],options=options,windows=[],cold={},checks={})
    result = {}
    baseline = {}
    with ExitStack() as st:
        for label,backend,opts in backends:
            ctx = mc.TokenSparseContext(POLICIES[data['mode']].config())
            ada.install(st,ctx)
            st.enter_context(ctx.cache_context(data['slot']))
            ctx._sc = data['step']-1
            cache = ctx._gc(layer)
            if phase=='reuse':
                cache._cached_indices = idx.clone()
                cache._cached_lengths = None
                cache._cached_perm = perm.clone()
                cache._store_residual(refdata['residual'].clone())
            assert cache.mode==phase
            runner = runner_for(backend,opts)
            def fn(runner=runner,ctx=ctx):
                return runner(ctx,layer,*qkv)
            def state(y,cache=cache,ctx=ctx):
                assert ctx._forward_called_this_step and y.is_contiguous()
                assert cache._cached_lengths is None and cache.residual_matches_perm()
                assert torch.isfinite(y).all() and not mc._FALLBACK_WARNED
                fields = dict(out=y,indices=cache._cached_indices,perm=cache._cached_perm,
                              residual=cache.get_residual(y.device))
                if phase=='full_calibrate':
                    fields['lse'] = cache._cached_lse
                return fields
            result[label] = fn,state
            timing,y = time_window(fn,1)
            info['cold'][label] = timing
            actual = state(y)
            if label=='reference':
                baseline = {k:t.clone() for k,t in actual.items()}
                info['negative'] = {k:negative(v) for k,v in baseline.items()}
                info['capture_exact'] = {k:same(t,refdata[k]) for k,t in baseline.items() if k in refdata}
                # Calibration can depend on the platform's flash implementation.
                # Always compare against the local, unchanged BF16 port.
                if torch.cuda.get_device_capability()==(8,9) or phase=='reuse':
                    assert all(info['capture_exact'].values()),info['capture_exact']
                info['hashes'] = {k:digest(v) for k,v in baseline.items()}
            for k,t in actual.items():
                check(t,baseline[k],f'{label}.{k}')
            for k,t in state(fn()).items():
                check(t,baseline[k],f'{label}.repeat.{k}')
            info['checks'][label] = 'exact_twice'
        if args.kind!='check':
            for fn,state in result.values():
                for _ in range(WARMUP):
                    y=fn()
                for k,t in state(y).items():
                    check(t,baseline[k],f'warm.{k}')
        if args.kind=='profile':
            for label,(fn,state) in result.items():
                trace = dest/f'{path.stem}-{label}.json.gz'
                y = profile(fn,trace,3 if phase=='full_calibrate' else 8)
                for k,t in state(y).items():
                    check(t,baseline[k],f'profile.{k}')
        elif args.kind in ('time','screen'):
            order = ['reference','candidate','candidate','reference'] if options is not None else ['reference']
            for i in range(WINDOWS if args.kind=='time' else 1):
                for label in order:
                    fn,state = result[label]
                    timing,y = time_window(fn,REPS if args.kind=='time' else 12)
                    info['windows'].append(dict(run=label,cycle=i,**timing))
                    for k,t in state(y).items():
                        check(t,baseline[k],f'timed.{k}')
            info['summary'] = stats(info['windows'])
        for key,x in zip(('q','k','v'),qkv):
            check(x.cpu(),data[key],f'input.{key}')
        assert not mc._FALLBACK_WARNED
    return info


def micro(args,dest,record):
    folder = args.root/'replay'
    items = list(manifests(folder,args.cases))
    assert items,'No matching captured inputs'
    rows = record['rows']
    for opt in args.options:
        for item in items:
            try:
                data = micro_case(folder/item['name'],item,opt,args,dest)
                rows.append(data)
                print('PASS',data['case'],opt,data.get('summary',{}),flush=True)
            except Exception as exc:
                rows.append(dict(case=item['name'],options=opt,error=str(exc)))
                traceback.print_exc()
                if args.kind!='screen':
                    raise
                break
            finally:
                save(dest/'partial.json',record)
        gc.collect()
    record['ok'] = all('error' not in row for row in rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--id',required=True)
    p.add_argument('--kind',choices=('check','time','screen','profile','hr','hr-profile'),default='check')
    p.add_argument('--cases',nargs='+',default=['*-s02-*.pt'])
    p.add_argument('--options',type=json.loads,default=[None])
    p.add_argument('--samples',nargs='+',default=['0_img'])
    p.add_argument('--model',type=Path)
    p.add_argument('--policy',choices=('mc15','mc42'),default='mc15')
    p.add_argument('--hr-cycles',type=int,default=1)
    p.add_argument('--with-sdpa',action='store_true')
    p.add_argument('--with-steps',action='store_true')
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions are required')
    assert args.id==Path(args.id).name and args.options and isinstance(args.options,list)
    if args.kind!='screen':
        assert len(args.options)==1
    dest = args.root/'judge'/args.id
    dest.mkdir(exist_ok=False,parents=True)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(42)
    start = time.time()
    before = device_snapshot()
    record = dict(before=before,torch=str(torch.__version__),triton=triton.__version__,
                  capability=list(torch.cuda.get_device_capability()),kind=args.kind,
                  judge=sha(Path(__file__)),baseline=sha(HERE/'ada.py'),adapter=sha(HERE/'pixal_mc.py'),
                  candidate=sha(HERE/'sm8x.py') if (HERE/'sm8x.py').exists() else None,
                  upstream=sha(Path(mc.__file__)),rows=[],ok=False)
    assert record['capability'] in ([8,9],[8,0])
    try:
        with torch.inference_mode():
            if args.kind.startswith('hr'):
                from judge_hr import run
                run(args,dest,record)
            else:
                micro(args,dest,record)
    finally:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        after = device_snapshot()
        assert after['uuid']==before['uuid']
        record.update(after=after,cost=dict(gpu_hours=(time.time()-start)/3600))
        save(dest/'result.json',record)
    print('COMPLETE',args.id,record['ok'],flush=True)
    if not record['ok'] and args.kind!='screen':
        raise RuntimeError('Incomplete acceptance')


if __name__=='__main__':
    main()
