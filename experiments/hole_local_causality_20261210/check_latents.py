"""CPU-only hashes and equivalence of checkpointed trajectories."""
import json, hashlib
from pathlib import Path
import torch

def sha(x):
 return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def main():
 cfg=Path('/data/zhouchongtian/pixal-neighbor-hr-1208/block128-study')
 c,b=torch.load(cfg/'bf16/64_bf16/shape_hr.pt',weights_only=True,map_location='cpu')
 c2,s=torch.load(cfg/'sdpa/shape_hr.pt',weights_only=True,map_location='cpu')
 pp=torch.load('prefixes.pt',weights_only=True,map_location='cpu')
 assert torch.equal(c,c2) and torch.equal(pp['sd'][0],pp['bf'][0]) and torch.equal(pp['bf'][-1],b) and torch.equal(pp['sd'][-1],s)
 rec=dict(coords_sha256=sha(c),starting_noise_sha256=sha(pp['bf'][0]),bf_sha256=sha(b),sdpa_sha256=sha(s),arms={})
 d=torch.stack([(c[:,1:]-c.new_tensor(x)).abs().amax(1) for x in ([48,31,51],[29,43,45])]).amin(0)
 ids=torch.argsort(d,descending=True,stable=True)[:107]; rec['far_sites']=dict(n=107,minimum_chebyshev_to_target=int(d[ids].min()),maximum_chebyshev_to_target=int(d[ids].max()),token_ids=ids.tolist())
 for name in json.loads(Path('sampler_meta.json').read_text()):
  x=torch.load(name+'.pt',weights_only=True,map_location='cpu'); delta=x.float()-b.float()
  rec['arms'][name]=dict(sha256=sha(x),equals_bf16=torch.equal(x,b),max_abs_delta_from_bf16=float(delta.abs().max()),rms_delta_from_bf16=float(delta.square().mean().sqrt()))
 Path('latent_hashes.json').write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':main()
