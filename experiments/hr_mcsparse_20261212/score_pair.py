"""Compare two GLB or raw Pixal NPZ surfaces without changing evaluate_mesh.py.

Example: python score_pair.py dense.glb sparse.glb --surface --output pair.json
"""
import argparse
from pathlib import Path
import json
import numpy as np
from cd_audit import area_weights, sample, point_cd, surface_cd, digest, write, load


def compare(reference, prediction, n=100000, seed=42, surface=True):
    ref, pred=load(reference), load(prediction)
    extent=float(ref.extents.max())
    if not extent>0 or not np.isfinite(extent):
        raise ValueError('Invalid reference extent')
    area_ref, area_pred = area_weights(ref),area_weights(pred)
    if not all(np.isfinite(x).all() and x.sum()>0 for x in (area_ref,area_pred)):
        raise ValueError('Invalid mesh areas')
    r=sample(ref,area_ref,n,seed)
    p=sample(pred,area_pred,n,seed)
    r2=sample(ref,area_ref,n,seed+1)
    data=dict(reference=reference.name, prediction=prediction.name, sha256=[digest(reference),digest(prediction)],
              n=n,seed=seed,reference_extent=extent,reference_area=float(area_ref.sum()),
              prediction_area=float(area_pred.sum()), units='original model frame',
              point_to_point=point_cd(r,p,extent),
              same_reference_independent_seed=point_cd(r,r2,extent),
              prediction_independent_seed=point_cd(r,sample(pred,area_pred,n,seed+1),extent))
    if surface:
        data['point_to_triangles']=surface_cd(ref,pred,r,p,extent)
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('prediction',type=Path)
    parser.add_argument('--samples',type=int,default=100000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--surface',action='store_true',
                        help='Also compute two directed point-to-triangle distances with point-cloud-utils')
    parser.add_argument('--output',type=Path)
    a=parser.parse_args()
    if a.samples<1 or a.seed<0:
        parser.error('Need a positive sample count and nonnegative seed')
    data=compare(a.reference,a.prediction,a.samples,a.seed,a.surface)
    if a.output:
        write(a.output,data)
    print(json.dumps(data,indent=2,allow_nan=False))
