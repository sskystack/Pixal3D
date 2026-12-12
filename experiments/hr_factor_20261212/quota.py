"""Check row starvation on the original trajectory, including the terminal self-attention head."""
import sys
import json
from pathlib import Path
import numpy as np
import torch

root=Path(sys.argv[1])
prev=Path('/tmp/zhouchongtian-hr-x0-split-1212/results/capture.json')
data={}
for folder in sorted(root.glob('*_img')):
    if not (folder/'quota.pt').exists():continue
    q=torch.load(folder/'quota.pt',map_location='cpu',weights_only=True).numpy()
    c=q[600,0,5].astype(int)
    assert q.shape[:3]==(630,1,12)
    base=json.loads((folder/'bg.json').read_text())
    assert np.all(q.sum(-1)==base['k'])
    def describe(c):
        return dict(n=int(c.size),min=int(c.min()),median=float(np.median(c)),max=int(c.max()),
                    zeros=int((c==0).sum()),one=int((c==1).sum()),full=int((c==base['b']).sum()))
    d=dict(total=describe(q),terminal=describe(c),last_counts=c.tolist())
    if folder.name=='0_img':
        missed=next(r for r in json.loads(prev.read_text())['diags'] if
                    r['mode']=='ss' and r['step']==12 and r['branch']=='pos')['missing_before']
        assert len(missed)==base['last_h5']
        d['missed_self_rows']=describe(c[missed])
    data[folder.name]=d
    print(folder.name,d['total'],d['terminal'],d.get('missed_self_rows'))
(root/'quotas.json').write_text(json.dumps(data,indent=2)+'\n')
