"""CPU rasterization of unmodified raw decoder faces in a common SDPA camera."""
import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
from PIL import Image
import trimesh
import export_mesh_channels as render

SAMPLES = ('0_img', '1_img', '4_img', '10_img')
ORBIT = tuple(range(5,360,10))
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


class SubpixelFrame(Exception):
    """No sample was hit and the entire projection is smaller than one raster sample."""


def checked_engine(engine):
    def raster(xyz, faces, n, side, depth, face_id, bary):
        engine(xyz, faces, n, side, depth, face_id, bary)
        if face_id.max() >= 0:
            return
        # The common rasterizer assumes every nonempty mesh hits at least one sample.
        # Permit an empty image only after the real raster pass and an independent
        # bound on the sum of the projected triangle areas (in supersampled pixels).
        if not n or n != len(faces) or not np.all(face_id == -1):
            raise ValueError('Unexpected raster output')
        area = 0.
        for start in range(0,n,65536):
            tri = xyz[faces[start:start+65536],:2].astype(np.float64)
            a, b = tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
            area += float(.5*np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum())
            if not 0. <= area < 1.:
                raise ValueError(f'Unexplained empty projection of {area} pixels')
        raise SubpixelFrame(area)
    return raster


def rendered_angle(mesh, engine, angle, center, extent, misses):
    try:
        data = render.render(mesh, checked_engine(engine), render.camera(angle), center, extent)
    except SubpixelFrame as exc:
        misses[str(angle)] = exc.args[0]
        return Image.new('RGB', (render.SIZE, render.SIZE), render.BACKGROUND)
    hit = data['visible']
    assert not hit[[0,-1],:].any() and not hit[:,[0,-1]].any(), ('clipped',angle)
    return data['shape']


def views(mesh, center, extent, engine, misses=None):
    if misses is None:
        misses = {}
    images = []
    for angle in render.ANGLES:
        if mesh is None:
            img = Image.new('RGB', (render.SIZE, render.SIZE), render.BACKGROUND)
        else:
            img = rendered_angle(mesh,engine,angle,center,extent,misses)
        images.append(np.asarray(img))
    return Image.fromarray(np.concatenate(images, axis=1))


def run(root, sample, output, engine, side, frame_from=None, include_run=None):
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
    if frame_from is not None:
        matched = json.loads((frame_from / 'views' / f'{sample}.json').read_text())
        assert matched['sample']==sample and matched['side']==side
        center, extent = np.asarray(matched['center']), matched['extent']
    folders = [folder] if include_run is None else [folder, include_run / sample]
    needed = 0.
    for source in (f / f'{mode}.npz' for f in folders for mode in modes):
        with np.load(source, allow_pickle=False) as d:
            v = d['vertices']
        if not len(v):
            continue
        for i in range(0, len(v), 300000):
            xyz = v[i:i+300000] * [-1.,1.,-1.] - center
            # Across all azimuths |u| <= radius and
            # |v| <= |y| cos(elevation) + radius sin(elevation).
            radius = np.hypot(xyz[:,0], xyz[:,2])
            elevation = np.deg2rad(13)
            vertical = np.abs(xyz[:,1])*np.cos(elevation) + radius*np.sin(elevation)
            needed = max(needed, float(2.*max(radius.max(),vertical.max())))
        del v
    if frame_from is None:
        extent = max(extent, 1.03*needed)
    elif needed*1.005 > extent:
        raise ValueError(f'{sample} requires a wider common frame. Rerender primary with --include-run.')
    record = dict(sample=sample, center=center.tolist(), base_extent=requested_extent,
                  extent=extent, exact_envelope=needed, angles=list(render.ANGLES), elevation=13, side=side,
                  transform=[-1,1,-1], background=list(render.BACKGROUND), renders={})
    for mode in modes:
        meta = manifest[mode]
        mesh = mesh_at(folder / f'{mode}.npz', meta)
        misses = {}
        img = views(mesh, center, extent, engine, misses)
        del mesh
        path = output / 'views' / f'{sample}-{mode}.png'
        img.save(path)
        with Image.open(path) as readback:
            readback.load()
            assert readback.size == (3*side, side) and readback.mode == 'RGB'
        record['renders'][mode] = dict(mesh_sha256=meta['sha256'], png_sha256=sha(path),
                                       empty=meta['faces']==0, subpixel_misses=misses)
        print('RENDERED', sample, mode, path.name, flush=True)
    (output / 'views' / f'{sample}.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')


def orbit_sheet(mesh, center, extent, engine, path, misses=None):
    """6 by 6 lossless atlas, cameras increasing left to right then top to bottom."""
    side=render.SIZE
    if misses is None:
        misses={}
    sheet=Image.new('RGB',(6*side,6*side))
    for i, angle in enumerate(ORBIT):
        frame = rendered_angle(mesh,engine,angle,center,extent,misses)
        sheet.paste(frame, ((i%6)*side,(i//6)*side))
    sheet.save(path,lossless=True,method=2)
    with Image.open(path) as check:
        assert np.array_equal(np.asarray(check),np.asarray(sheet))


def orbit(root,sample,output,engine,source):
    frames=json.loads((source/'views'/f'{sample}.json').read_text())
    manifest=json.loads((root/f'{sample}-meshes.json').read_text())
    assert frames['sample']==sample and list(frames['renders'])==list(manifest)
    center,extent=np.asarray(frames['center']),frames['extent']
    render.SIZE=420
    record=dict(sample=sample, angles=ORBIT, elevation=13, center=center.tolist(),
                extent=extent, side=render.SIZE, sheets={})
    for mode, meta in manifest.items():
        assert meta['sha256']==frames['renders'][mode]['mesh_sha256']
        path=output/'orbit'/f'{sample}-{mode}.webp'
        mesh=mesh_at(root/sample/f'{mode}.npz',meta)
        misses={}
        orbit_sheet(mesh,center,extent,engine,path,misses)
        del mesh
        record['sheets'][mode]=dict(mesh_sha256=meta['sha256'], webp_sha256=sha(path),
                                    subpixel_misses=misses)
        print('ORBIT',sample,mode,path.stat().st_size,flush=True)
    (output/'orbit'/f'{sample}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


def render_one(params):
    args,name=params
    work=args.output/name
    work.mkdir()
    engine=render.rasterizer(work)
    if args.orbit_from is not None:
        orbit(args.root,name,args.output,engine,args.orbit_from)
    else:
        run(args.root,name,args.output,engine,args.side,args.frame_from,args.include_run)
    return name


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--samples', nargs='+', choices=SAMPLES, default=SAMPLES)
    p.add_argument('--side', type=int, default=720)
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--workers',type=int,choices=(1,2,3,4),default=1)
    p.add_argument('--orbit-from',type=Path,help='Read the frame from a completed three-view run')
    p.add_argument('--frame-from',type=Path,help='Reuse the primary three-view camera exactly')
    p.add_argument('--include-run',type=Path,help='Include another mesh run in the common frame')
    p.add_argument('--probe-orbit',action='store_true')
    args = p.parse_args()
    if not __debug__ or render.ANGLES != (25,115,215):
        p.error('Use assertions and the frozen three-view camera')
    output = args.output
    output.mkdir(exist_ok=False)
    (output/('orbit' if args.orbit_from else 'views')).mkdir()
    if args.preflight:
        engine = render.rasterizer(output)
        mesh = mesh_at(args.root / '0_img' / 'sdpa.npz')
        render.SIZE = 420
        views(mesh, *frame(mesh,'0_img'), engine).save(output/'historical.png')
        if args.probe_orbit:
            start=time.perf_counter()
            orbit_sheet(mesh,*frame(mesh,'0_img'),engine,output/'historical.webp')
            print('ORBIT_SECONDS',time.perf_counter()-start)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            completed = list(workers.map(render_one,[(args,s) for s in args.samples]))
            assert completed==list(args.samples)
    print('FINISHED', flush=True)


if __name__ == '__main__':
    main()
