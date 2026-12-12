"""Independent CPU audit of the raw physical masks and historical trajectory swaps."""
from pathlib import Path
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import numpy as np

def interval_logits(mean, maximum, w, k):
    """Bound what dropping just the final BF16 logit cast could possibly fix.

    For normal BF16 values half a bin is at most abs(rounded)/256.
    Use a generous absolute slack around zero. Bounds on the softmax
    numerator and denominator are independent, hence conservative.
    """
    def logs(x):
        x = x.astype('float64')
        step = np.abs(x)/256 + 1e-30
        low, high = x-step, x+step
        return (low - np.logaddexp.reduce(high, axis=1, keepdims=True),
                np.minimum(0., high - np.logaddexp.reduce(low, axis=1, keepdims=True)))
    lo,hi = [np.logaddexp(m+np.log1p(-w),n+np.log(w))
             for m,n in zip(logs(mean),logs(maximum))]
    # Comparisons in natural log units, with rounding slack for FP64.
    always_lower = lo.max(1) > hi.diagonal()+1e-7
    always_out = np.sort(lo.ravel())[-k] > hi.diagonal()+1e-7
    return dict(certainly_not_row_top1=int(always_lower.sum()),
                certainly_not_in_global_budget=int(always_out.sum()))

def temporal(csv_file):
    counts = Counter()
    by_gate = Counter()
    by_sample = {}
    with gzip.open(csv_file, 'rt') as f:
        for r in csv.DictReader(f):
            by_gate[r['cause']] += 1
            if r['cause'] in ('reference_drift','bare_now_hit'):
                continue
            def hit(col, step):
                return str(step) in r[col].split(',')
            assert hit('prefix_dense_original_quad_near', 12)
            assert hit('prefix_dense_near_ends', 12)
            for label, suffix, prefix in [('near','single_dense_near_steps','prefix_dense_near_ends'),
                ('original','single_dense_original_quad_near','prefix_dense_original_quad_near')]:
                last, past = hit(suffix,12), hit(prefix,11)
                key = label + '_' + ('either' if last and past else 'last_only' if last else
                                     'history_only' if past else 'neither')
                counts[key] += 1
                by_sample.setdefault(r['sample'],Counter())[key] += 1
    return dict(counts=counts, by_sample=by_sample, gate=by_gate,
                sha256=hashlib.sha256(csv_file.read_bytes()).hexdigest())

def check(folder):
    report = json.loads((folder/'audit.json').read_text())
    assert report['baseline_verified']
    scan = np.array([report['scan'][str(i)] for i in range(30)])
    assert scan.ndim == 3 and scan.shape[-1] == 4
    # Raw sums over the same tokens in each layer, before the attention output projection.
    comp = {}
    for i,name in enumerate(['reference','mask','execution','total']):
        z = scan[:,:,i]
        order = np.argsort(-z.ravel())
        comp[name] = dict(sum_squares=float(z.sum()), l0h5_share=float(z[0,5]/z.sum()),
                          top5=[[int(j//z.shape[1]),int(j%z.shape[1]),float(z.flat[j]/z.sum())] for j in order[:5]])
    with np.load(folder/'masks.npz') as a:
        s = a['score']
        b = len(s)
        k = report['kept']
        def rank(scores):
            return np.argsort(np.argsort(-scores.ravel(),kind='stable')).reshape(b,b)
        assert np.isfinite(a['log_score']).all() and np.isfinite(s).all()
        assert a['unique'].all() and (a['self_weight']==1).all()
        # Reconstruct both branches from actual rounded dot products.
        def log_softmax(x):
            x = x.astype('float64')
            return x - np.logaddexp.reduce(x, axis=1, keepdims=True)
        w = report['weight_max']
        log = np.logaddexp(log_softmax(a['mean'])+np.log1p(-w),log_softmax(a['maxpool'])+np.log(w))
        assert np.allclose(log,a['log_score'],rtol=1e-11,atol=1e-11)
        rev = np.where(s>0,s,np.arange(-s.size,0).reshape(s.shape))
        for mode,score in [('base',s),('reverse',rev),('log',a['log_score'])]:
            r = rank(score)
            assert np.array_equal(r<k,a[mode+'_mask'])
            assert np.array_equal((r<k)&(r>=report['fp16']),a[mode+'_low'])
        base = a['base_mask']
        miss = ~base.diagonal()
        diag = a['diag_mask']
        assert np.all(s.diagonal()[miss]==0)
        assert np.all(diag.diagonal())
        for k0 in ['_mask','_low']:
            assert np.array_equal(a['base'+k0].sum(1), a['diag'+k0].sum(1))
            assert np.array_equal(a['base'+k0],a['fp32'+k0])
            assert np.array_equal(a['base'+k0],a['oracle'+k0])
        assert np.array_equal(a['reverse_mask'][s>0],base[s>0])
        assert np.ptp(a['row_mask'].sum(1))<=1
        recovered = miss & a['log_mask'].diagonal()
        def count(z):
            return int(np.count_nonzero(z))
        comp['selection'] = dict(n_queries=len(a['blocks']),blocks=b, missed=count(miss),
            full_rows=count(base.sum(1)==b), min_keys_if_missed=int(base.sum(1)[miss].min()),
            zero_in_fp32=count(miss & (a['fp32'].diagonal()==0)),
            zero_after_cast=count(miss & (a['fp32'].diagonal()>0)),
            original_misses_recovered_by_log=count(recovered),
            original_misses_still_out_in_log=count(miss & ~recovered),
            new_misses_from_log=count(~miss & ~a['log_mask'].diagonal()),
            self_top1_in_log_including_ties=count(a['log_score'].max(1)==a['log_score'].diagonal()),
            top1_definitely_wrong_after_log=count(log.max(1)>log.diagonal()+1e-7),
            original_misses_recovered_by_reverse=count(miss & a['reverse_mask'].diagonal()),
            new_misses_from_reverse=count(~miss & ~a['reverse_mask'].diagonal()))
        comp['logit_bounds'] = interval_logits(a['mean'],a['maxpool'],w,k)
    return comp

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--historical',type=Path)
    args=p.parse_args()
    if args.historical:
        (args.out/'timing_swap.json').write_text(json.dumps(temporal(args.historical),indent=2)+'\n')
    checks = {d.parent.name:check(d.parent) for d in sorted(args.out.glob('*_img/masks.npz'))}
    if checks:
        (args.out/'verified.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Verified samples',list(checks))
