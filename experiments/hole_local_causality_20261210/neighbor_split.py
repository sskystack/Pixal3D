"""Remove the central latent or exchange individual neighboring Q-block memberships before decoding."""
import json
from pathlib import Path
import torch
from causal_geometry import Geometry,dump

@torch.inference_mode()
def main():
 g=Geometry()
 meta=json.loads(Path('sampler_meta.json').read_text())
 jobs=[]; membership={}
 for site in ['head','shell']:
    row=meta['swap_12_0_5_2_'+site]['route_audit']
    m=g.mask(1,(site+'_1',)); center=g.mask(0,(site+'_1',))
    tagged=torch.full((len(g.coords),),-1,dtype=torch.long)
    for b in row:tagged[b['query_tokens']]=b['qblock']
    assert (tagged[m]>=0).all()
    blocks=tagged[m].unique().tolist()
    local=site+'_1'
    membership[site]=[dict(token=int(i),xyz=g.coords[i,1:].tolist(),qblock=int(tagged[i])) for i in m.nonzero().flatten()]
    jobs.append((site+'_neighbors_without_center',m&~center))
    jobs.append((site+'_bf_into_sd_r1',m))
    for b in blocks:
        jobs.append((site+'_q'+str(b),m&(tagged==b)))
        if len(blocks)>2:jobs.append((site+'_without_q'+str(b),m&(tagged!=b)))
 results={}
 for name,m in jobs:
    if 'bf_into_sd' in name:
        a=g.sd.clone();a[m]=g.bf[m]
    else:
        a=g.bf.clone();a[m]=g.sd[m]
    results[name]=dict(n=int(m.sum()),results=g.test(a))
    print('SPATIAL',name,[(k,results[name]['results'][k]['final_cells'],results[name]['results'][k]['quad_covers'],results[name]['results'][k]['delta_depth_voxels']) for k in g.centers],flush=True)
    dump('neighbor_split.json',dict(membership=membership,patches=results));torch.cuda.empty_cache()
if __name__=='__main__':main()
