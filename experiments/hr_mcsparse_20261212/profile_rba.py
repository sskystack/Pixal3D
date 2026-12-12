"""Run the pinned ResearchBoost-Agent kernel utility on real judge traces.

The byte model counts logical, compulsory accesses from one kernel invocation.
Actual DRAM transactions depend on cache locality. It is not a hardware counter.
"""
import argparse
import collections
import gzip
import json
from pathlib import Path
import subprocess
import sys


def group(name):
    if name in ('_gather','_reuse','mc8x_128','_reuse_split','_selected_attention','_sparse_nhd','_attention','_fused'):
        return 'selected'
    for needle,k in [('flash_fwd_kernel','dense_flash'), ('_token_probs','token_probabilities'),
                     ('direct_copy_kernel','copies'), ('scatter_gather_elementwise','gather_scatter'),
                     ('CUDAFunctor_add<c10::BFloat16>','bf16_add'), ('RadixSort','sort')]:
        if needle in name:
            return k
    return 'other'


def run(root, script, filename, row):
    case = row['case']
    n,top,h,d = row['n'],row['top'],12,128
    full = n*h*d*2
    index = ((n+127)//128)*top*h*4
    # Per-head selected KV union is at least top. One read of each index
    # assumes perfect sharing across CTAs working on the same query group.
    minimum = 2*full + 2*top*h*d*2 + index
    m = [dict(match='^_gather$',bytes=minimum,flops=4*n*h*d*top,
              note='Lower bound. Q/O once, at least top distinct K/V and one index read per group.'),
         dict(match='^(_reuse|mc8x_128|_fused|_sparse_nhd|_selected_attention)$',
              bytes=minimum+full+n*h*8,flops=4*n*h*d*top+n*h*d,
              note='Additionally load int64 permutation and BF16 correction.'),
         dict(match='flash_fwd_kernel',bytes=4*full,flops=4*n*h*d*n),
         dict(match='_token_probs_(kernel|loop)',bytes=2*full+4*n*h+2*h*((n+127)//128)*n,
              flops=2*n*h*d*n,note='BF16 score size is a lower bound.')]
    stem = filename.name.removesuffix('.json.gz')
    base = root/stem
    model = base.with_suffix('.bytes.json')
    model.write_text(json.dumps(m, indent=2)+'\n')
    subprocess.run([sys.executable,str(script),str(filename),'--bytes-model',str(model),
                    '--json',str(base.with_suffix('.kernels.json')),
                    '--out',str(base.with_suffix('.md'))],check=True)
    with gzip.open(filename,'rt') as trace:
        entries = [r for r in json.load(trace)['traceEvents'] if r.get('cat')=='kernel']
    assert entries
    sums = collections.Counter()
    for e in entries:
        sums[group(e['name'])]+=e['dur']
    total = sum(sums.values())
    summary = dict(case=case,trace=filename.name,gpu_kernel_us=total,launches=len(entries),
                   kernel_time_shares={k:v/total for k,v in sums.most_common()})
    print(stem,len(entries),', '.join(f'{k} {100*v/total:.1f}%' for k,v in sums.most_common(7)))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--researchboost',type=Path,required=True)
    args = p.parse_args()
    tree = args.researchboost
    rev = subprocess.check_output(['git','-C',str(tree),'rev-parse','HEAD'],text=True).strip()
    if rev!='f55512babed53dbe80f81c76eebcbf94b439b44a':
        raise RuntimeError('Check out the pinned ResearchBoost-Agent revision')
    tool = tree/'skills/kernel-utilization-analysis/scripts/kernel_util.py'
    dest = args.folder/'utilization'
    dest.mkdir(exist_ok=True)
    r = json.loads((args.folder/'result.json').read_text())
    assert r['ok'] and r['kind']=='profile'
    results = []
    for row in r['rows']:
        for path in sorted(args.folder.glob(row['case']+'-*.json.gz')):
            results.append(run(dest,tool,path,row))
    assert len(results)>=len(r['rows'])
    (dest/'profile.json').write_text(json.dumps(dict(researchboost=rev,rows=results),indent=2)+'\n')


if __name__=='__main__':
    main()
