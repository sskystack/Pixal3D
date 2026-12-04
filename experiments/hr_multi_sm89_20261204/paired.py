"""Run both Pixal3D GLB exports, measuring both HR orders on identical inputs."""
import sys
from pathlib import Path

from tools import profile_baseline as profiler

torch = profiler.torch
inference = profiler.inference
baseline = profiler.Baseline()
original_init = inference.init_pipeline
pipeline = None
image_name, order = None, None


def init(*args, **kwargs):
    global pipeline
    if pipeline is not None:
        return pipeline
    pipeline = baseline.measure('init_pipeline', original_init, *args, **kwargs)
    baseline.attach(pipeline)
    sampler = pipeline.shape_slat_sampler
    sample = sampler.sample

    def paired(model, noise, *args, **kwargs):
        if baseline.stages[id(model)] != 'shape_hr':
            return sample(model, noise, *args, **kwargs)
        blocks = [block.self_attn for block in model.blocks]
        options = [block.draft_attention2_options for block in blocks]
        assert all(opt is not None for opt in options)
        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
        features = {}
        for mode in order:
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(gpu)
            for block, opt in zip(blocks, options):
                block.draft_attention2_options = opt if mode == 'hr' else None
            baseline.emit({'kind': 'pair', 'image': image_name, 'mode': mode})
            result = sample(model, noise, *args, **kwargs)
            latent = result.samples
            if not torch.equal(latent.coords, noise.coords):
                raise RuntimeError(f"HR latent coordinates changed: {image_name} {mode}")
            features[mode] = latent.feats.detach().float().cpu()
            if mode == order[0]:
                del result
        delta = features['hr'] - features['sdpa']
        if not torch.isfinite(delta).all():
            raise RuntimeError(f"Nonfinite HR latent: {image_name}")
        baseline.emit({'kind': 'latent', 'image': image_name, 'order': list(order),
                       'shape': list(delta.shape), 'mse': delta.square().mean().item()})
        torch.save({'coords': noise.coords.cpu(), **features},
                   root / image_name / f'latent_{order[-1]}.pt')
        return result

    sampler.sample = paired
    return pipeline


inference.init_pipeline = init
for owner, attr in (
    (profiler.dense_attention, 'scaled_dot_product_attention'),
    (profiler.sparse_attention, 'sparse_scaled_dot_product_attention'),
    (profiler.sparse_attention, 'draft_attention2'),
):
    baseline.instrument_attention(owner, attr)

root = Path(sys.argv[1])
for i, filename in enumerate(sys.argv[2:]):
    image_name = Path(filename).stem
    out = root / image_name
    out.mkdir(exist_ok=True)
    for modes in ([('hr','sdpa'), ('sdpa','hr')] if i % 2 == 0 else [('sdpa','hr'), ('hr','sdpa')]):
        order = modes
        output = out / f'{order[-1]}.glb'
        inference.run_inference(
            image_path=f'assets/images/{filename}', output_path=str(output),
            seed=42, model_path='/data/zhouchongtian/pixal3d-4090/models/local-init-20261202/Pixal3D', resolution=1024, low_vram=False,
            draftattention2_hr=True, draftattention2_sparsity=.5,
            draftattention2_fp16_ratio=.25,
        )
        baseline.emit({'kind': 'export', 'image': image_name, 'mode': order[-1], 'output': str(output)})
