"""Decode the existing FlowEuler sampler's x0 estimate at every HR step."""
import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from pixal3d.modules.sparse import SparseTensor

from trace_dit import QuantConfig, ScoreOverride, SparseConfig, build_layout, executor
from trace_dit import models, samplers, stage_input


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def cpu_feats(latent, coords):
    assert torch.equal(coords, latent.coords)
    feats = latent.feats.float().cpu()
    assert torch.isfinite(feats).all()
    return feats


@torch.inference_mode()
def capture(work, model_path, out):
    args = json.loads((model_path / "pipeline.json").read_text())["args"]
    config = args["shape_slat_sampler"]
    model = models.from_pretrained(str(model_path / args["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    torch.manual_seed(42)
    noise, cond, neg = stage_input(
        model, "hr", work / "results/0_img/sdpa", work / "sparse-fixed-fixtures/0_img")
    sampler = getattr(samplers, config["name"])(**config["args"])
    native = executor.materialize_ragged_2d_layout(
        noise.coords.device, frames=1, height=1, width=len(noise.coords),
        logical_block=64, enable_anchors=False)
    layout, _ = build_layout(noise.coords, native)
    assert config["params"]["steps"] == 12 and len(model.blocks) == 30
    step_params = []
    call_counts = {}
    solver_step = sampler.sample_once

    def record_step(model, x, t, t_prev, *a, **kw):
        step_params.append([float(t), float(t_prev)])
        return solver_step(model, x, t, t_prev, *a, **kw)

    for mode, reference in (
        ("sdpa", "block128-study/sdpa/shape_hr.pt"),
        ("bf16", "block128-study/bf16/64_bf16/shape_hr.pt"),
    ):
        step_params.clear()
        for index, block in enumerate(model.blocks):
            block.self_attn.draft_attention2_options = (
                dict(backend="anemoi", layer=index, sparse_config=SparseConfig(sparsity_ratio=.5),
                     quant_config=QuantConfig(int8_ratio=.75, fp16_ratio=.25)) if mode == "bf16" else None)
        score = ScoreOverride("bf16")
        call_counts[mode] = 0

        def observe_route(*a, **kw):
            call_counts[mode] += 1
            return score.route(*a, **kw)

        with (patch.object(sampler, "sample_once", record_step),
              patch.object(executor, "materialize_ragged_2d_layout", return_value=layout),
              patch.object(executor, "sm89_h3_draft_probability", score.score),
              patch.object(executor, "_route_sm89_probability", observe_route)):
            result = sampler.sample(model, noise, cond=cond, neg_cond=neg, verbose=False, **config["params"])
        assert len(step_params) == len(result.pred_x_0) == len(result.pred_x_t) == 12
        coords, expected = torch.load(work / reference, map_location="cpu", weights_only=True)
        observed = cpu_feats(result.samples, noise.coords)
        assert torch.equal(coords, noise.coords.cpu()) and torch.equal(expected.float(), observed), mode
        torch.save(dict(coords=coords, time=list(step_params),
                        x0=torch.stack([cpu_feats(state, noise.coords) for state in result.pred_x_0]),
                        euler_final=observed), out / f"{mode}.pt")
        print("VERIFIED_TRAJECTORY", mode, call_counts[mode], flush=True)
        del result
    assert call_counts == {"sdpa": 0, "bf16": 630}
    save_json(out / "capture.json", dict(sample="0_img", seed=42, step_times=step_params,
              routes=call_counts, fixed_hr_tokens=len(noise.coords), sigma_min=sampler.sigma_min,
              verified_final_latents=True, sparsity=0.5, block_size=64, score_dtype="bf16"))
    return args


@torch.inference_mode()
def decode(model_path, args, out):
    decoder = models.from_pretrained(str(model_path / args["models"]["shape_slat_decoder"])).eval().cuda()
    decoder.low_vram = True
    decoder.set_resolution(1024)
    std, mean = (torch.tensor(args["shape_slat_normalization"][key], device="cuda") for key in ("std", "mean"))
    for mode in ("sdpa", "bf16"):
        snapshots = torch.load(out / f"{mode}.pt", map_location="cpu", weights_only=True)
        coords = snapshots["coords"].cuda()
        for i, latent in enumerate(snapshots["x0"], 1):
            dest = out / f"{mode}-{i:02}.npz"
            if dest.exists():
                with np.load(dest) as saved:
                    assert saved["faces"].ndim == 2 and saved["vertices"].ndim == 2
                continue
            mesh = decoder(SparseTensor(coords=coords, feats=latent.cuda() * std + mean))[0]
            vertices = mesh.vertices.float().cpu().numpy()
            faces = mesh.faces.int().cpu().numpy()
            assert np.isfinite(vertices).all() and vertices.ndim == faces.ndim == 2
            temp = dest.with_suffix(".part.npz")
            np.savez_compressed(temp, vertices=vertices, faces=faces)
            temp.replace(dest)
            print("DECODED", mode, i, len(vertices), len(faces),
                  "peak_GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
            del mesh


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    opts.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    args = (json.loads((opts.model / "pipeline.json").read_text())["args"]
            if (opts.out / "capture.json").exists() else capture(opts.work, opts.model, opts.out))
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    decode(opts.model, args, opts.out)
    print("ALL_24_DECODED", flush=True)
