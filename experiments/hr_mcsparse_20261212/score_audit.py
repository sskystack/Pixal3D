"""Audit *all* pre-top-k scores on captured HR Q/K/V, including tail keys.

This untimed correctness check complements the frozen end-to-end judge. The
short timing interleaves alternatives for screening only. It never selects an
implementation or replaces the fixed timing criterion in judge_sm8x.py.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import statistics

import torch

from ada import flash_lse
from judge_sm8x import bits, check, digest, load, manifests, negative, save, sha, time_window
from pixal_mc import mc, POLICIES
from sm8x import _score


@torch.inference_mode()
def run(root,item,options,rounds):
    data = load(root/'replay'/item['name'],item['sha256'])
    n,h,d = data['shape']
    q,k,v = (t.transpose(0,1)[None] for t in [
        torch.empty_strided(data[key].shape,stride,dtype=data[key].dtype,device='cuda').copy_(data[key])
        for key,stride in zip(('q','k','v'),data['strides'])])
    ctx = mc.TokenSparseContext(POLICIES[data['mode']].config())
    cache = ctx._gc(data['layer'])
    q = q.contiguous()
    perm = cache.get_or_make_perm(q,recompute=True,k=k)
    qp = mc._apply_perm_bhld(q,perm).contiguous()
    _,lse = flash_lse(qp,k.contiguous(),v.contiguous())
    lp = lse.contiguous()
    def compute(option):
        if option is None:
            return mc._compute_token_probs(qp,k,lp,128,1./math.sqrt(d))
        return _score(qp,k,lp,**option)
    ref = compute(None)
    check(ref,compute(None),'reference repeat')
    assert negative(ref) and torch.isfinite(ref).all()
    assert ref.shape==(1,h,(n+127)//128,n)
    report = dict(case=item['name'],sha256=item['sha256'],reference=digest(ref),
                  count=ref.numel(),rows=[])
    timed = []
    for opt in [None,*options]:
        row = dict(params=opt,ms=[])
        report['rows'].append(row)
        try:
            val = compute(opt)
            bad = (bits(val)!=bits(ref)).reshape(*val.shape,2).any(-1)
            row['mismatches']=int(bad.sum())
            row['exact']=row['mismatches']==0
            if not row['exact']:
                row['tail_group']=int(bad[:,:,-1].sum())
                row['tail_keys']=int(bad[...,n//64*64:].sum())
                continue
            check(val,compute(opt),'candidate repeat')
            for _ in range(3):
                val=compute(opt)
            check(val,ref,'warmup')
            timed.append(row)
        except Exception as ex:
            row['error']=str(ex)
            row['exact']=False
    rng=random.Random(42)
    for r in range(rounds):
        order=timed[:]
        rng.shuffle(order)
        for row in order+order[::-1]:
            t,val=time_window(lambda:compute(row['params']),3)
            check(val,ref,'complete score buffer')
            row['ms'].append(t['event_ms'])
    for row in report['rows']:
        if row['ms']:
            row['median_ms']=statistics.median(row['ms'])
        print(item['name'],row['params'],row['exact'],row.get('mismatches'),row.get('median_ms'),
              row.get('error','')[:120],flush=True)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--name',required=True)
    p.add_argument('--cases',nargs='+',default=['0_img-mc15-s01-*.pt'])
    p.add_argument('--options',type=json.loads,required=True)
    p.add_argument('--rounds',type=int,default=2)
    a=p.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'].isdigit() and a.rounds>=0
    assert Path(a.name).name==a.name and a.options
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(42)
    folder=a.root/'score-audit'
    folder.mkdir(exist_ok=True)
    dest=folder/(a.name+'.json')
    assert not dest.exists()
    log=dict(gpu=torch.cuda.get_device_name(),source=sha(Path(__file__).with_name('sm8x.py')),
             options=a.options,tests=[])
    for item in manifests(a.root/'replay',a.cases):
        log['tests'].append(run(a.root,item,a.options,a.rounds))
        save(dest,log)
        gc.collect()
    assert log['tests']
    print('EXACT',sum(r['exact'] for t in log['tests'] for r in t['rows'][1:]),
          'of',len(log['tests'])*len(a.options),flush=True)


if __name__=='__main__':
    main()
