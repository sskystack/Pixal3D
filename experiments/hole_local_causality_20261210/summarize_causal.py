"""Summarize signed gate, original emitted face and camera depth independently."""
from pathlib import Path
import json,csv
def main():
    here=Path(__file__).resolve().parent
    fetch=lambda n:json.loads((here/n).read_text())
    latent=fetch('latent_patch.json'); sampler=fetch('sampler_geometry.json'); meta=fetch('sampler_meta.json')
    merged={k:v['results'] for k,v in latent.items()}; merged.update(sampler)
    for k in sampler: assert k in meta
    if (here/'neighbor_split.json').exists():merged.update({k:v['results'] for k,v in fetch('neighbor_split.json')['patches'].items()})
    with (here/'interventions.csv').open('w') as fp:
        writer=csv.writer(fp);writer.writerow(['arm','target','parent_resolution','parent_gate_logit_first_corner','baseline_gate_logit','first_corner_local_latent_rmse','original_final_cell_count','anchor_intersected_logit','original_quad_emitted','original_quad_covers','first_hit_world_depth','signed_depth_difference_in_voxel_pitches','hit_class'])
        baselines=latent['bf']['results']
        for arm,rr in merged.items():
            for key,r in rr.items():
                b=baselines[key]
                g=next(str(i) for i in (64,128,256,512) if not all(s is not None and s>0 for s in b['gates'][str(i)]))
                d=r['delta_depth_voxels']
                typ='no_hit' if d is None else ('original_quad_hits_pixel' if r['quad_covers'] else ('near_alternate_surface' if abs(d)<=4 else 'distant_surface'))
                writer.writerow([arm,key,g,r['gates'][g][0],b['gates'][g][0],r['local_latent_rmse'][0],r['final_cells'],r['intersected_logit'],r['emitted'],r['quad_covers'],r['depth'],d,typ])
if __name__=='__main__':main()
