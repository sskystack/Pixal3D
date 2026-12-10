"""Join the controlled route edits to the six original camera rays and SDPA faces."""
import json
from pathlib import Path
from argparse import ArgumentParser

def compare(individual, prior, members):
    assert {r['step'] for r in members}=={11,12}
    assert set(individual)=={'control','173','138','91','173,138,91'}
    keys=list(individual['control']['decoder'])
    assert len(keys)==6
    combined=individual['173,138,91']
    for k in keys:
        for field in ['ray_covered','final_cells','sdpa_quad_covers_pixel']:
            assert combined['decoder'][k][field]==prior['decoder'][k][field]
        assert not individual['control']['decoder'][k]['ray_covered']
    rows=[]
    for k in keys:
        outcomes={}
        for arm,rec in individual.items():
            ray=rec['decoder'][k]; delta=None if ray['hit_depth'] is None else ray['hit_depth']-ray['sdpa_depth']
            # Orthographic camera with unit direction; voxel pitch is 1/1024 in world space.
            outcomes[arm]=dict(covered=ray['ray_covered'],depth_difference_voxel_widths=None if delta is None else delta*1024,
                               original_cells=ray['final_cells'],original_quad_covers=ray['sdpa_quad_covers_pixel'])
        rows.append(dict(hole=k,arms=outcomes))
    return rows
if __name__=='__main__':
    ap=ArgumentParser()
    for k in ('individual','prior','members','output'):
        ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args()
    result=compare(*(json.loads(getattr(a,k).read_text()) for k in ('individual','prior','members')))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
