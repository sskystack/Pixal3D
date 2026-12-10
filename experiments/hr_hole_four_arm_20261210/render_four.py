"""Render the same raw decoder views and measure interior coverage for each input."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import trimesh
from export_mesh_channels import ANGLES, SIZE, camera, framed, gallery, rasterizer, render

LABELS = {
    'sdpa': 'SDPA',
    'dynamic': 'BF16, reselect every step',
    'fixed': 'BF16, reuse first-step route',
    'dynamic_res': 'Reselect + first-step residual',
    'fixed_res': 'Reuse route + first-step residual',
}


def compare(paths, rays, output):
    labels = {**LABELS, 'dynamic_dense_first':'Dense first step, then reselect without residual'}
    assert list(paths)[0] == 'sdpa' and set(paths) <= set(labels)
    rows, overlays, result = [], [], {}
    with TemporaryDirectory() as temp:
        engine = rasterizer(temp)
        for mode, path in paths.items():
            with np.load(path) as data:
                mesh = trimesh.Trimesh(vertices=data['vertices']*[-1,1,-1], faces=data['faces'], process=False)
            if mode == 'sdpa':
                center, extent = framed([mesh])
                np.testing.assert_allclose(center, rays['center'])
                np.testing.assert_allclose(extent, rays['extent'])
            views = [render(mesh,engine,camera(angle),center,extent) for angle in ANGLES]
            if mode == 'sdpa':
                interior = [distance_transform_edt(view['visible']) > 5 for view in views]
            gaps = [mask & ~view['visible'] for mask,view in zip(interior,views)]
            row = [view['shape'] for view in views]
            marked = []
            for shape,gap in zip(row,gaps):
                layer = shape.copy()
                layer.paste((220,30,70), mask=Image.fromarray(gap.astype('uint8')*255).resize((SIZE,SIZE),Image.Resampling.BOX))
                marked.append(layer)
            rows.append(row)
            overlays.append(marked)
            result[mode] = dict(
                reference_pixels=[int(mask.sum()) for mask in interior],
                missing_pixels=[int(gap.sum()) for gap in gaps],
                mean_missing_ratio=float(np.mean([g.sum()/m.sum() for g,m in zip(gaps,interior)])),
                six_rays={k: bool(views[1]['visible'][v['pixel'][1],v['pixel'][0]]) for k,v in rays['targets'].items()})
            del mesh
    titles = tuple(labels[m] for m in paths)
    gallery(rows, titles, output/'shape-three-view.png')
    gallery(overlays, titles, output/'coverage-three-view.png')
    (output/'coverage.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    ap=ArgumentParser()
    ap.add_argument('rays',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('meshes',nargs='+')
    a=ap.parse_args()
    compare(dict(x.split('=',1) for x in a.meshes),json.loads(a.rays.read_text()),a.out)
