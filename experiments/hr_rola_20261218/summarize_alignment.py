"""Read-only alignment diagnostic, separate from the decoded quality comparison."""
import argparse
from pathlib import Path
import numpy as np
from summarize import SAMPLES, check, read, sha, write

FIELDS = ['error2', 'sparse2', 'inc01_2', 'inc01_error', 'inc01_sparse', 'after01_2', 'after09_2']


def validate(z):
    check(z.shape==(630,2,12,len(FIELDS)) and np.isfinite(z).all(), 'invalid probe shape/values')
    check(np.array_equal(z[:,0,:,:2], z[:,1,:,:2]), 'projections use different inputs')
    e, s, inc, de, ds, low, high = np.moveaxis(z,-1,0)
    check(np.all(z[..., [0,1,2,5,6]]>=0), 'negative squared error')
    check((de**2 <= e*inc*1.00002+1e-15).all() and (ds**2 <= s*inc*1.00002+1e-15).all(),
          'dot-product bound')
    check(np.allclose(e+inc-2*de, low, atol=.0001, rtol=.00003), 'residual identity mismatch')


def record(sample, step, layer, z):
    e, s, inc, de, ds, low, high = z.reshape(-1, len(FIELDS)).sum(0)
    check(min(e,s,inc)>0, 'empty data')
    return dict(sample=sample, pair_step=step, layer=layer, head_calls=z.size//len(FIELDS),
                cos_to_error=de/np.sqrt(e*inc), cos_to_sparse=ds/np.sqrt(s*inc),
                inc_to_sparse_rms=np.sqrt(inc/s), error_to_sparse_rms=np.sqrt(e/s),
                error_ratio_01=low/e, error_ratio_09=high/e,
                improved_heads_01=int((z[...,5]<z[...,0]).sum()),
                improved_heads_09=int((z[...,6]<z[...,0]).sum()))


def summarize(root):
    blocks=[]
    for name in SAMPLES:
        d=read(root/'raw'/f'{name}.json')
        r=d['rows'][1]
        f=root/'raw'/f'{name}-alignment.npz'
        check(r['mode']=='da15' and r['warmup'] and r['probe_readout_only'] and
              r['latent_sha256']==d['previous_sha256']['da15'] and sha(f)==r['probe_sha256'],
              f'{name} unverified probe')
        with np.load(f,allow_pickle=False) as a:
            check(list(a['fields'])==FIELDS, 'probe fields')
            z=a['values'].astype(np.float64)
        validate(z)
        blocks.append(z.reshape(21,30,2,12,len(FIELDS)))
    rows=[]
    for step in (1,2):
        for sample, z in zip(SAMPLES,blocks):
            rows.append(record(sample,step,'all',z[:,:,step-1]))
        all_samples=np.stack(blocks)[:,:,:,step-1]
        rows.append(record('pooled',step,'all',all_samples))
        print(rows[-1])
        for layer in range(30):
            rows.append(record('pooled',step,layer,all_samples[:,:,layer]))
    write(root,'alignment.csv',rows)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    summarize(p.parse_args().root)
