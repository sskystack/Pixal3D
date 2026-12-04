"""Paired same-seed Pixal3D SDPA, HR-only, LR-only and LR+HR inference."""
import json
import os
from pathlib import Path
from tools import profile_baseline as prof

torch = prof.torch
base = prof.Baseline()
inference = prof.inference
original_init = inference.init_pipeline
pipeline = None
root = Path(__file__).resolve().parent

def cached_init(*args, **kwargs):
    global pipeline
    if pipeline is None:
        pipeline = original_init(*args, **kwargs)
        base.attach(pipeline)
        sampler = pipeline.shape_slat_sampler
        sample = sampler.sample
        def observed(model, noise, *a, **kw):
            stage = base.stages[id(model)]
            flags = [block.self_attn.draft_attention2_options for block in model.blocks]
            enabled = stage.removeprefix('shape_') in enabled_stages
            assert all((opt is not None) == enabled for opt in flags)
            if enabled:
                assert all(opt['sparse_config'].sparsity_ratio == .8 and opt['quant_config'].int8_ratio == 1 for opt in flags)
            print('SAMPLER_ENTER', image, mode, stage, enabled, flush=True)
            res = sample(model, noise, *a, **kw)
            x = res.samples
            assert torch.isfinite(x.feats).all()
            torch.save((x.coords.cpu(),x.feats.float().cpu()), folder / (stage+'.pt'))
            return res
        sampler.sample = observed
    for size in [512,1024]:
        for block in pipeline.models[f'shape_slat_flow_model_{size}'].blocks:
            block.self_attn.draft_attention2_options = None
    return pipeline

inference.init_pipeline = cached_init
for owner, attr in ((prof.dense_attention,'scaled_dot_product_attention'),(prof.sparse_attention,'sparse_scaled_dot_product_attention'),(prof.sparse_attention,'draft_attention2')):
    base.instrument_attention(owner,attr)
images = ['0_img.png','1_img.png','4_img.png','10_img.webp']
modes = ['lrhr','sdpa','hr','lr']
for index,image in enumerate(images):
    for mode in modes[index:]+modes[:index]:
        enabled_stages={'lrhr':{'lr','hr'},'sdpa':set(),'lr':{'lr'},'hr':{'hr'}}[mode]
        folder=root/Path(image).stem/mode
        folder.mkdir(exist_ok=True,parents=True)
        if (folder/'complete').exists(): continue
        with (folder/'profile.jsonl').open('w') as stream:
            def emit(record):
                stream.write(json.dumps(record)+'\n')
                stream.flush()
                print('PIXPROFILE',json.dumps(record),flush=True)
            base.emit = emit
            inference.run_inference(image_path='assets/images/'+image,output_path=str(folder/'mesh.glb'),seed=42,model_path=os.environ['BENCH_MODEL'],resolution=1024,low_vram=os.environ['BENCH_LOW']=='1',draftattention2_lr='lr' in enabled_stages,draftattention2_hr='hr' in enabled_stages,draftattention2_sparsity=.8,draftattention2_fp16_ratio=0.)
        assert (folder/'mesh.glb').stat().st_size>100
        (folder/'complete').touch()
print('ALL_EXPORTED',flush=True)
