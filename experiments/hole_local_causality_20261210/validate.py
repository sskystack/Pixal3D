"""Consistency checks over all saved gate/occupancy and ray records."""
import json
from pathlib import Path
p=Path(__file__).parent
def read(n):return json.loads((p/n).read_text())
L=read('latent_patch.json'); M=read('sampler_meta.json'); G=read('sampler_geometry.json'); H=read('latent_hashes.json')
assert H['arms']['att_1_0_5_2_both']['equals_bf16']
assert H['arms']['can_1_0_all_2_both']['sha256']==H['arms']['can_1_0_x5_2_both']['sha256']==H['arms']['att_1_0_all_2_both']['sha256']
assert len(G)==len(M)==len(H['arms'])
Z={k:v['results'] for k,v in L.items()}; Z.update(G)
if (p/'neighbor_split.json').exists():Z.update({k:v['results'] for k,v in read('neighbor_split.json')['patches'].items()})
for arm,points in Z.items():
 assert len(points)==6
 for point,r in points.items():
  parent=[True]*4
  for level in ['64','128','256','512']:
   logits=r['gates'][level]
   assert all(a==(s is not None) for a,s in zip(parent,logits)),(arm,point,level)
   parent=[s is not None and s>0 for s in logits]
  assert sum(parent)==r['final_cells']
  assert (r['depth'] is None)==(r['delta_depth_voxels'] is None)
  assert not r['emitted'] or (r['final_cells']==4 and r['intersected_logit']>0)
  assert not r['quad_covers'] or (r['emitted'] and r['depth'] is not None)
  assert not (arm=='sd') or r['quad_covers']
print('VALIDATED',len(Z),'arms;',len(Z)*6,'ray records')
