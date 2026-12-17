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
    norm_ratio = np.sqrt(inc/e)
    cos = de/np.sqrt(e*inc)
    check(np.isclose(low/e, 1+norm_ratio**2-2*norm_ratio*cos, rtol=.00003, atol=1e-6),
          'inconsistent error decomposition')
    return dict(sample=sample, pair_step=step, layer=layer, head_calls=z.size//len(FIELDS),
                cos_to_error=cos, cos_to_sparse=ds/np.sqrt(s*inc),
                cos_needed_01=norm_ratio/2, inc_to_error_rms=norm_ratio,
                inc_to_sparse_rms=np.sqrt(inc/s), error_to_sparse_rms=np.sqrt(e/s),
                error_ratio_01=low/e, error_ratio_09=high/e,
                improved_heads_01=int((z[...,5]<z[...,0]).sum()),
                improved_heads_09=int((z[...,6]<z[...,0]).sum()))


def by_head(z, step):
    """Aggregate every call of one (layer, head) on each image before comparing errors."""
    check(z.shape==(4,21,30,12,len(FIELDS)), 'expected all images, calls, layers and heads')
    stats = z.sum(axis=1)
    rows = []
    for layer in range(30):
        for head in range(12):
            t = stats[:,layer,head]
            check((t[:,0]>0).all(), 'cannot compare a head with zero reference error')
            single = t[:,5]/t[:,0]
            rows.append(dict(pair_step=step, layer=layer, head=head,
                             pooled_ratio_01=t[:,5].sum()/t[:,0].sum(),
                             improved_images_01=int((single<1).sum()),
                             **{name+'_ratio_01':v for name,v in zip(SAMPLES,single)}))
    return rows


def concentration(z, sample, step):
    """Check the effect of the high-energy first-layer head on the pooled statistic."""
    # Keep one sum per (image, forward, layer, head), with all tokens of a head together.
    x=z.reshape(-1,30,12,len(FIELDS))
    focus=x[:,0,5]
    other=np.delete(x.reshape(-1,360,len(FIELDS)),5,axis=1)
    e=x[...,0].sum()
    check(np.isclose(focus[...,0].sum()+other[...,0].sum(),e), 'energy partition')
    result=[]
    for scope,values in (('all',x),('L0_H5',focus),('without_L0_H5',other),('L1_29',x[:,1:])):
        row=record(sample,step,scope,values)
        row['error2_share']=values[...,0].sum()/e
        # This bound uses the reference to choose the lower error per invocation.
        # It is not a learned gate, a modified trajectory or an estimate of geometry quality.
        row['oracle_saved_frac_0_or_01']=(np.maximum(values[...,0]-values[...,5],0).sum()/
                                         values[...,0].sum())
        result.append(row)
    return result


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
    rows, heads, breakdown=[], [], []
    for step in (1,2):
        for sample, z in zip(SAMPLES,blocks):
            rows.append(record(sample,step,'all',z[:,:,step-1]))
            breakdown.extend(concentration(z[:,:,step-1],sample,step))
        all_samples=np.stack(blocks)[:,:,:,step-1]
        heads.extend(by_head(all_samples,step))
        breakdown.extend(concentration(all_samples,'pooled',step))
        rows.append(record('pooled',step,'all',all_samples))
        print(rows[-1])
        for layer in range(30):
            rows.append(record('pooled',step,layer,all_samples[:,:,layer]))
    write(root,'alignment.csv',rows)
    write(root,'alignment_heads.csv',heads)
    write(root,'alignment_breakdown.csv',breakdown)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    summarize(p.parse_args().root)
