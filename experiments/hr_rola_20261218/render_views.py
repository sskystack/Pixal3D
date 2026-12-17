"""CPU rasterization of unmodified raw decoder faces in a common SDPA camera."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh
import export_mesh_channels as render

SAMPLES = ('0_img', '1_img', '4_img', '10_img')
HISTORIC_FRAME = Path('/data/zhouchongtian/pixal-three-diagonal-1210/holes.json')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def mesh_at(src, info=None):
    with np.load(src, allow_pickle=False) as data:
        v, f = data['vertices'], data['faces']
    if info is not None:
        assert (len(v), len(f)) == (info['vertices'], info['faces'])
        assert info['repaired'] is False and info['resolution'] == 1024
        assert sha(src) == info['sha256']
    assert v.ndim == f.ndim == 2 and v.shape[1] == f.shape[1] == 3
    assert np.issubdtype(f.dtype, np.integer) and np.isfinite(v).all()
    if not len(f):
        return None
    assert f.min() >= 0 and f.max() < len(v)
    return trimesh.Trimesh(vertices=v * [-1., 1., -1.], faces=f, process=False)


def frame(mesh, name):
    if name == '0_img':
        old = json.loads(HISTORIC_FRAME.read_text())
        return np.array(old['center']), old['extent']
    return render.framed([mesh])


def views(mesh, center, extent, engine):
    images = []
    for angle in render.ANGLES:
        if mesh is None:
            img = Image.new('RGB', (render.SIZE, render.SIZE), render.BACKGROUND)
        else:
            data = render.render(mesh, engine, render.camera(angle), center, extent)
            img = data['shape']
            hit = data['visible']
            assert not hit[[0,-1],:].any() and not hit[:,[0,-1]].any(), 'Clipped mesh'
        images.append(np.asarray(img))
    return Image.fromarray(np.concatenate(images, axis=1))


def run(root, sample, output, engine, side):
    manifest = json.loads((root / f'{sample}-meshes.json').read_text())
    timing = json.loads((root / f'{sample}.json').read_text())
    modes = timing['modes']
    assert list(manifest) == modes and modes[:2] == ['sdpa','da15']
    render.SIZE = side
    folder = root / sample
    model = mesh_at(folder / 'sdpa.npz', manifest['sdpa'])
    center, extent = frame(model, sample)
    del model
    # Never auto-fit individual variants. Enlarge all cameras together only if
    # necessary to show displaced fragments or silhouettes beyond SDPA's frame.
    requested_extent = float(extent)
    for mode in modes:
        with np.load(folder / f'{mode}.npz', allow_pickle=False) as d:
            v = d['vertices']
        if not len(v):
            continue
        for i in range(0, len(v), 300000):
            xyz = v[i:i+300000] * [-1.,1.,-1.] - center
            for angle in render.ANGLES:
                needed = np.abs(xyz @ render.camera(angle)[:, :2]).max() * 2.02
                extent = max(extent, float(needed))
        del v
    record = dict(sample=sample, center=center.tolist(), base_extent=requested_extent,
                  extent=extent, angles=list(render.ANGLES), elevation=13, side=side,
                  transform=[-1,1,-1], background=list(render.BACKGROUND), renders={})
    for mode in modes:
        meta = manifest[mode]
        mesh = mesh_at(folder / f'{mode}.npz', meta)
        img = views(mesh, center, extent, engine)
        del mesh
        path = output / 'views' / f'{sample}-{mode}.png'
        img.save(path)
        with Image.open(path) as readback:
            readback.load()
            assert readback.size == (3*side, side) and readback.mode == 'RGB'
        record['renders'][mode] = dict(mesh_sha256=meta['sha256'], png_sha256=sha(path),
                                       empty=meta['faces']==0)
        print('RENDERED', sample, mode, path.name, flush=True)
    (output / 'views' / f'{sample}.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--samples', nargs='+', choices=SAMPLES, default=SAMPLES)
    p.add_argument('--side', type=int, default=720)
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    assert __debug__ and render.ANGLES == (25,115,215)
    output = args.output
    output.mkdir(exist_ok=False)
    (output/'views').mkdir()
    engine = render.rasterizer(output)
    if args.preflight:
        mesh = mesh_at(args.root / '0_img' / 'sdpa.npz')
        render.SIZE = 420
        views(mesh, *frame(mesh,'0_img'), engine).save(output/'historical.png')
    else:
        for name in args.samples:
            run(args.root, name, output, engine, args.side)
    print('FINISHED', flush=True)


if __name__ == '__main__':
    main()
