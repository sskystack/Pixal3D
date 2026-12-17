"""Paired, fresh HR trajectories and raw 1024 meshes. Run through launch.sh."""
import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from unittest.mock import patch

import numpy as np
import torch
import triton

import benchmark as bench
from factor import MODEL, WORK, SparseTensor, attention, dump, executor, models, samplers, stage_input
from runner import SAMPLES, digest, inputs, save_latent
from pixal3d.modules.sparse.attention import rola_triton
from test_kernels import guarded, reference, relative

MODES = ('sdpa', 'da15', *(f'w{i}' for i in range(1, 10)))
ROOT = Path(os.environ['STUDY_ROOT'])


def alpha(mode):
    return int(mode[1:]) / 10 if mode.startswith('w') else 0.


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def config_draft(stack, model, x, mode, step):
    # Keep the historical neighbor64 layout, BF16-rounded logits/probability
    # and all-FP16 retained tiles, including in the pure sparse control.
    cfg = bench.SparseConfig(sparsity_ratio=.85)
    with patch.object(bench, 'SparseConfig', lambda **kw: cfg):
        counts = bench.draft(stack, model, x)
    for layer, block in enumerate(model.blocks):
        opts = block.self_attn.draft_attention2_options
        assert opts['layer'] == layer and opts['sparse_config'].sparsity_ratio == .85
        if alpha(mode):
            opts.update(linear_weight=alpha(mode), linear_pair_step=step)
    return counts


def trial(model, sc, x, c, n, mode, r, step, alignment_path=None):
    sampler = getattr(samplers, sc['name'])(**sc['args'])
    assert all(b.self_attn.draft_attention2_options is None for b in model.blocks)
    times, routes, checks = [], [], []
    a = alpha(mode)
    linear_calls = 0
    fwd = 0
    warmup = (r < 0)
    info = {}
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with ExitStack() as stack:
        if mode != 'sdpa':
            counts = config_draft(stack, model, x, mode, step)
        if warmup:
            def forward(_, args):
                nonlocal fwd
                assert args[2] is (c if fwd >= 18 or fwd % 2 == 0 else n)
                fwd += 1
            stack.callback(model.register_forward_pre_hook(forward).remove)
            if mode != 'sdpa':
                route = executor._route_sm89_probability
                def audit_route(scores, left, right, **kw):
                    assert kw['sparsity_ratio'] == .85
                    plan = route(scores, left, right, **kw)
                    routes.append(((plan.fp8_counts + plan.fp16_counts).sum(-1),
                                   scores.size(-2) * scores.size(-1)))
                    return plan
                stack.enter_context(patch.object(executor, '_route_sm89_probability', audit_route))
            native = rola_triton.linear_fusion
            if alignment_path is not None:
                assert mode == 'da15'
                from alignment import Alignment
                probe = Alignment(stack, model, attention, native)
            def checked(q, k, v, phases, sparse, weight, *, pair_step):
                nonlocal linear_calls
                assert weight == a and pair_step == step and a > 0.
                assert q.shape == (len(x.coords), 12, 128)
                result = native(q, k, v, phases, sparse, a, pair_step=step)
                if mode == 'w1' and linear_calls in (0, 314, 629):
                    ref = reference(q, k, v, phases, sparse, a, step)
                    cast = reference(q, k, v, phases, sparse, a, step, match_casts=True).to(sparse.dtype)
                    err = relative(result, ref)
                    cast_err = relative(result, cast)
                    assert err < .01 and cast_err < .004, (err, cast_err)
                    checks.append(dict(call=linear_calls, rel_fp32=err, rel_cast=cast_err,
                                       dtype=str(result.dtype), v_stride=list(v.stride())))
                linear_calls += 1
                return result
            stack.enter_context(patch.object(rola_triton, 'linear_fusion', checked))
        original = sampler.sample_once
        def once(*args, **kw):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            out = original(*args, **kw)
            end.record()
            times.append((start, end))
            return out
        stack.enter_context(patch.object(sampler, 'sample_once', once))
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = sampler.sample(model, x, cond=c, neg_cond=n, verbose=False, **sc['params'])
        torch.cuda.synchronize()
        end = time.perf_counter()
        peak = torch.cuda.max_memory_allocated()
        if mode != 'sdpa':
            assert counts == [630, 630], counts
            info.update(fp16_tile_calls=counts[0], layout_calls=counts[1])
        if warmup:
            assert fwd == 21 and linear_calls == (630 if a else 0)
            assert len(routes) == (0 if mode == 'sdpa' else 630)
            info.update(forwards=fwd, linear_calls=linear_calls, kernel_checks=checks)
            if alignment_path is not None:
                values = probe.finish()
                assert np.isfinite(values).all()
                np.savez_compressed(alignment_path, values=values, fields=np.array(probe.fields))
                info.update(probe_sha256=file_hash(alignment_path), probe_readout_only=True)
            if routes:
                kept = torch.stack([z[0] for z in routes])
                k, total = int(kept.min()), routes[0][1]
                assert len({z[1] for z in routes}) == 1 and int(kept.max()) == k
                assert abs(k / total - .15) <= 2 / total
                info.update(kept_per_head=k, available_per_head=total, selected_fraction=k/total)
    assert all(b.self_attn.draft_attention2_options is None for b in model.blocks)
    per_step = [s.elapsed_time(e) for s, e in times]
    assert len(per_step) == 12 and min(per_step) > 0
    y = result.samples.feats.float().cpu()
    assert torch.equal(result.samples.coords, x.coords) and torch.isfinite(y).all()
    row = dict(mode=mode, alpha=a, trial=r, warmup=warmup, setup_s=start-t0, hr_s=end-start,
               total_s=end-t0, step_ms=per_step, peak_bytes=peak, latent_sha256=digest(y), **info)
    return y, row


def sample(model, sc, root, name, step, modes, alignment=False):
    work = root / name
    work.mkdir(exist_ok=False)
    previous = json.loads((ROOT.parent / 'hrspd15' / 'run39' / f'{name}.json').read_text())
    ref = ROOT.parent / 'mcscore14' / 'out' / name
    sdpa_sha = json.loads((ref / 'mc15_bf16.json').read_text())['sdpa_sha256']
    draft = {row['latent_sha256'] for row in previous['rows'] if row['mode'] == 'da15'}
    assert len(draft) == 1 and previous['sampler'] == sc and previous['seed'] == 42
    x, c, n = stage_input(model, 'hr', WORK/'results'/name/'sdpa', WORK/'sparse-fixed-fixtures'/name)
    hashes = inputs(x, c, n)
    assert hashes == previous['input_sha256'] and previous['n'] == len(x.coords)
    data = dict(sample=name, n=len(x.coords), device=torch.cuda.get_device_name(),
                seed=42, input_sha256=hashes, sampler=sc, uuid=os.environ['MC_GPU_UUID'],
                source=Path(os.environ['STUDY_SOURCE']).name, torch_version=torch.__version__,
                triton=triton.__version__, pair_step=step, modes=modes, rows=[],
                previous_sha256=dict(sdpa=sdpa_sha, da15=next(iter(draft))))
    # Each mode is measured twice, mirrored about the middle to balance drift.
    order = list(modes)
    random.Random(1218 + SAMPLES.index(name)).shuffle(order)
    targets = {}
    for r, seq in ((-1, modes), (0, order), (1, order[::-1])):
        for mode in seq:
            print('BEGIN', name, r, mode, flush=True)
            probe = root / f'{name}-alignment.npz' if alignment and r == -1 and mode == 'da15' else None
            y, record = trial(model, sc, x, c, n, mode, r, step, probe)
            assert hashes == inputs(x, c, n)
            if r == -1:
                if mode in data['previous_sha256']:
                    assert record['latent_sha256'] == data['previous_sha256'][mode], (name, mode, record)
                targets[mode] = record['latent_sha256']
                save_latent(work / f'{mode}.pt', x.coords.cpu(), y)
            assert targets[mode] == record['latent_sha256'], (name, mode, r, targets[mode], record)
            data['rows'].append(record)
            dump(root / f'{name}.json', data)
            print('END', name, r, mode, *(round(record[key], 5) for key in ('total_s', 'hr_s')),
                  record['latent_sha256'][:10], flush=True)
    assert len(set(targets.values())) == len(modes)
    print('TIMED', name, len(data['rows']), flush=True)


def decode(cfg, root, names, modes, step):
    decoder = models.from_pretrained(str(MODEL/cfg['models']['shape_slat_decoder'])).eval().cuda()
    decoder.set_resolution(1024)
    decoder.low_vram = True
    std, mean = [torch.tensor(cfg['shape_slat_normalization'][k], device='cuda') for k in ('std','mean')]
    for name in names:
        records = json.loads((root / f'{name}.json').read_text())
        assert records['pair_step'] == step
        assert records['modes'] == list(modes) and len(records['rows']) == 3 * len(modes)
        work = root / name
        manifest = root / f'{name}-meshes.json'
        meshes = json.loads(manifest.read_text()) if manifest.is_file() else {}
        if list(meshes) != list(modes[:len(meshes)]):
            raise RuntimeError(f'Unexpected partial mesh order in {manifest}')
        for mode in modes:
            dest = work / f'{mode}.npz'
            co, h = torch.load(work / f'{mode}.pt', map_location='cpu', weights_only=True)
            assert digest(co) == records['input_sha256']['coords']
            assert {digest(h)} == {r['latent_sha256'] for r in records['rows'] if r['mode'] == mode}
            if mode in meshes:
                m = meshes[mode]
                assert (m['latent_sha256']==digest(h) and m['resolution']==1024 and
                        m['repaired'] is False and file_hash(dest)==m['sha256'])
                print('VERIFIED_MESH', name, mode, flush=True)
                continue
            if dest.exists():
                raise RuntimeError(f'Refusing to overwrite untracked mesh {dest}')
            z = SparseTensor(coords=co.cuda(), feats=h.cuda()*std + mean)
            torch.cuda.synchronize()
            start = time.perf_counter()
            mesh = decoder(z)[0]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            v = mesh.vertices.float().cpu().numpy()
            f = mesh.faces.int().cpu().numpy()
            assert np.isfinite(v).all() and (not len(f) or (f.min() >= 0 and f.max() < len(v)))
            tmp = dest.with_suffix('.part.npz')
            np.savez(tmp, vertices=v, faces=f)
            tmp.replace(dest)
            meshes[mode] = dict(vertices=len(v), faces=len(f), latent_sha256=digest(h),
                                sha256=file_hash(dest), decoder_s_uncontrolled=elapsed,
                                repaired=False, resolution=1024)
            dump(manifest, meshes)
            print('MESH', name, mode, len(v), len(f), round(elapsed, 4), flush=True)
            del v, f, z, mesh
        print('DECODED', name, flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--samples', nargs='+', choices=SAMPLES, default=SAMPLES)
    p.add_argument('--pair-step', type=int, choices=(1, 2), default=1)
    p.add_argument('--alignment', action='store_true', help='Observe dense residuals only during DA warmup')
    p.add_argument('--weights', nargs='+', type=int, choices=range(1, 10), default=range(1, 10))
    p.add_argument('--only', choices=('flow', 'decode', 'both'), default='both')
    args = p.parse_args()
    assert re.fullmatch(r'[a-z][a-z0-9_-]*', args.run) and len(set(args.samples)) == len(args.samples)
    assert len(set(args.weights)) == len(args.weights)
    modes = ('sdpa', 'da15', *(f'w{i}' for i in args.weights))
    root = ROOT / args.run
    assert root.resolve() == root
    if args.only != 'decode':
        root.mkdir(exist_ok=False)
    guarded()
    assert Path(attention.__file__).resolve().is_relative_to(os.environ['STUDY_SOURCE'])
    assert Path(rola_triton.__file__).resolve().is_relative_to(os.environ['STUDY_SOURCE'])
    assert os.environ['ATTN_BACKEND'] == os.environ['SPARSE_ATTN_BACKEND'] == 'sdpa'
    cfg = json.loads((MODEL / 'pipeline.json').read_text())['args']
    print('PLAN', args, 'SOURCE', attention.__file__, 'SHA', file_hash(Path(rola_triton.__file__)))
    if args.only != 'decode':
        model = models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
        assert model.dtype == torch.bfloat16 and len(model.blocks) == 30
        assert all(b.self_attn.use_rope and b.self_attn.qk_rms_norm for b in model.blocks)
        for name in args.samples:
            sample(model, cfg['shape_slat_sampler'], root, name, args.pair_step, modes, args.alignment)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if args.only != 'flow':
        decode(cfg, root, args.samples, modes, args.pair_step)
    print('FINISHED', flush=True)


if __name__ == '__main__':
    main()
