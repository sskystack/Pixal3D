"""Score paired gallery GLBs and Pixal3D raw meshes in their original frames.

No registration, no centering, no unit conversion, no postprocessing. The default
point CD is the number stored in tools/evaluate_mesh.py. Additional columns
deliberately test other conventions and must not be called the paper metric.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import scipy
from scipy.spatial import cKDTree
import trimesh

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
sys.path.insert(0, str(TOOLS))
import evaluate_mesh as original

GALLERY = '8369e375fd94dd76901fb96fc6496d244dc6a17c'
CASES = ('1', '2', '3', '5')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load(p):
    if p.suffix == '.glb':
        return original.load_mesh(p)
    with np.load(p) as mesh:
        return trimesh.Trimesh(vertices=mesh['vertices'], faces=mesh['faces'], process=False)


def area_weights(m):
    # Equivalent to trimesh, with less peak RAM on 8M-triangle surfaces.
    return np.concatenate([trimesh.triangles.area(m.vertices[m.faces[i:i+100000]])
                           for i in range(0, len(m.faces), 100000)])


def sample(m, area, n, seed):
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(area, dtype=np.float64)
    f = np.searchsorted(cdf, rng.random(n) * cdf[-1])
    a = m.vertices[m.faces[f]]
    coeff = rng.random((n, 2, 1))
    coeff[coeff.sum(axis=1).ravel() > 1.] -= 1.
    return a[:, 0] + (np.abs(coeff) * (a[:, 1:] - a[:, :1])).sum(axis=1)


def scores(a, b, extent):
    x = float((a.mean() + b.mean()) / 2)
    y = float(((a ** 2).mean() + (b ** 2).mean()) / 2)
    def f1(t):
        p, r = float((a <= t).mean()), float((b <= t).mean())
        return 2*p*r/(p+r) if p+r else 0.
    return dict(cd_mean_unsquared=x, cd_sum_unsquared=2*x, cd_mean_squared=y,
                cd_sum_squared=2*y, cd_rms=y**.5, cd_over_extent=x/extent,
                prediction_to_reference=float(a.mean()), reference_to_prediction=float(b.mean()),
                ref_to_pred_p99=float(np.quantile(b, .99)), ref_to_pred_p999=float(np.quantile(b, .999)),
                ref_to_pred_max=float(b.max()), ref_to_pred_gt_1pct=float((b > .01*extent).mean()),
                f1_at_1pct_extent=f1(.01*extent), f1_at_absolute_001=f1(.001),
                f1_if_squared_threshold_001=f1(.001**.5))


def point_cd(ref, pred, extent):
    return scores(cKDTree(ref).query(pred)[0], cKDTree(pred).query(ref)[0], extent)


def surface_cd(ref, pred, r, p, extent):
    # Supplementary independent diagnostic, sampled points to exact triangle soup.
    import point_cloud_utils as pcu
    def dist(points, mesh):
        return pcu.closest_points_on_mesh(np.ascontiguousarray(points, dtype=np.float64),
            np.ascontiguousarray(mesh.vertices, dtype=np.float64),
            np.ascontiguousarray(mesh.faces, dtype=np.int32))[0]
    return scores(dist(p, ref), dist(r, pred), extent)


def paths(args, s):
    if args.gallery:
        hashes = json.loads((args.root / 'asset-checksums.json').read_text())
        files = {}
        for m in ('dense', 'ours', 'pisa', 'sol' if s == '2' else 'solattn'):
            name = f'assets/meshes/{m}_case{s}.glb'
            fp = args.root / name
            assert digest(fp) == hashes[name], fp
            files['solattn' if m == 'sol' else m] = fp
        return files
    return {m: args.root/s/(m+'.npz') for m in ['sdpa'] + args.modes}


def run_case(args, s):
    files = paths(args, s)
    ref_name = next(iter(files))
    ref = load(files[ref_name])
    rw = area_weights(ref)
    extent = float(ref.extents.max())
    counts = sorted(set(args.counts + [100000]))
    ref_points = {n:sample(ref, rw, n, 42) for n in counts}
    if args.gallery:
        np.testing.assert_array_equal(ref_points[100000], trimesh.sample.sample_surface(ref, 100000, seed=42)[0])
    data = dict(case=s, reference=ref_name, extent=extent, reference_area=float(rw.sum()),
                reference_bounds=ref.bounds.tolist(), reference_faces=len(ref.faces), seed=42,
                files={m:dict(name=v.name, sha256=digest(v)) for m,v in files.items()},
                scorer_sha256=digest(Path(original.__file__)), numpy=np.__version__,
                scipy=scipy.__version__, trimesh=trimesh.__version__, methods={})
    if args.gallery:
        data.update(project_page_commit=GALLERY)
    checks = [] if args.skip_self else ['same_mesh_seed43']
    for method in checks + list(files)[1:]:
        same = method=='same_mesh_seed43'
        pred = ref if same else load(files[method])
        pw = rw if same else area_weights(pred)
        values = dict(faces=len(pred.faces), area=float(pw.sum()), bounds=pred.bounds.tolist(),
                      seed=43 if same else 42, point_to_point={})
        for n in counts:
            r = ref_points[n]
            p = sample(pred,pw,n,values['seed'])
            d = point_cd(r, p, extent)
            values['point_to_point'][str(n)] = d
            if n == 100000:
                if args.gallery and not same:
                    np.testing.assert_array_equal(p, trimesh.sample.sample_surface(pred, n, seed=42)[0])
                if args.surface:
                    values['point_to_triangles'] = surface_cd(ref, pred, r, p, extent)
                print('SCORE', s, method, 'point', round(d['cd_mean_unsquared'], 8),
                      'tri', values.get('point_to_triangles',{}).get('cd_mean_unsquared'), flush=True)
        if args.check_original and not same:
            z = original.evaluate(ref, pred, 100000, 128, .01, 42)
            assert z['cd_mean_unsquared']==values['point_to_point']['100000']['cd_mean_unsquared']
            assert z['surface_f1']==values['point_to_point']['100000']['f1_at_1pct_extent']
            values['tools_evaluate_mesh'] = z
        data['methods'][method] = values
        del pred, pw
    write(args.out / f'{s}.json', data)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--gallery', action='store_true')
    p.add_argument('--check-original', action='store_true')
    p.add_argument('--surface', action='store_true')
    p.add_argument('--samples', nargs='+')
    p.add_argument('--counts', nargs='+', type=int, default=[10000, 100000, 400000])
    p.add_argument('--modes', nargs='+', default=['bg', 'mc15'])
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--skip-self', action='store_true', help='Skip previously measured Dense resampling control')
    a = p.parse_args()
    cases=a.samples or (CASES if a.gallery else ['0_img','1_img','4_img','10_img'])
    if a.jobs==1:
        for case in cases:
            run_case(a, case)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(a.jobs,len(cases))) as pool:
            futures=[pool.submit(run_case,a,s) for s in cases]
            for f in futures:
                f.result()
