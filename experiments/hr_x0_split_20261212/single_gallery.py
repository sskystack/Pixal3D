"""Show the final mesh for each single-step rescue at the same three angles."""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image
import export_mesh_channels as render

def gallery(root):
    results = root/'results'
    rows = json.loads((results/'single_metrics.json').read_text())['rows']
    for k,items in enumerate([rows[1:6], rows[6:]],1):
        frames,labels = [],[]
        for name,title in [('dd','SDPA reference'),('sh','Sparse with self block at step 12')]+[
                (r['name'],f"SDPA at step {r['sdpa_step']:02} only + self block at 12   |   Near reference {r['residual']['near']['4']} / 611") for r in items]:
            with np.load(root/'cache'/f'{name}-12.npz') as cache:
                frames.append([Image.fromarray(x) for x in cache['shape']])
            labels.append(title)
        render.gallery(frames,labels,results/f'single-{k}.png',('25 deg','115 deg','215 deg'))

if __name__=='__main__':
    gallery(Path(sys.argv[1]))
