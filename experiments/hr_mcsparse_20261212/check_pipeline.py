"""Exercise the normal pipeline's sampler dispatch with two real fixed HR inputs."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch

from factor import MODEL, WORK, attention, dump, models, samplers, stage_input
from pixal3d.pipelines.pixal3d_image_to_3d import Pixal3DImageTo3DPipeline
from pipeline_mc import use_hr_mc


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("samples", nargs="+")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((MODEL / "pipeline.json").read_text())["args"]
    key = "shape_slat_flow_model_1024"
    model = models.from_pretrained(str(MODEL / cfg["models"][key])).eval().cuda()
    sc = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sc["name"])(**sc["args"])
    pipe = Pixal3DImageTo3DPipeline(models={key:model}, shape_slat_sampler=sampler,
                                    shape_slat_sampler_params=sc["params"])
    original = (sampler.sample, sampler.sample_once, attention.draft_attention2)
    sentinel = object()
    # Only the 1024 HR object should be intercepted on this shared sampler.
    with patch.object(sampler, "sample", return_value=sentinel) as mock:
        with use_hr_mc(pipe) as empty:
            assert sampler.sample("lr", "noise") is sentinel and empty == []
            mock.assert_called_once_with("lr", "noise")
    assert sampler.sample == original[0]
    with use_hr_mc(pipe) as audit:
        for i, sample in enumerate(args.samples):
            noise, cond, neg = stage_input(model, "hr", WORK/"results"/sample/"sdpa",
                                           WORK/"sparse-fixed-fixtures"/sample)
            params = dict(cond=cond, neg_cond=neg, verbose=False, **sc["params"])
            if i == 0:
                try:
                    sampler.sample(model, noise, **{**params, "steps": 8})
                except ValueError as exc:
                    assert "12 Euler" in str(exc)
                else:
                    raise AssertionError("Unvalidated schedule")
                assert not audit
            res = pipe.shape_slat_sampler.sample(pipe.models[key], noise, **params)
            coords, y = torch.load(args.root/sample/"mc15.pt", map_location="cpu", weights_only=True)
            assert torch.equal(res.samples.coords.cpu(), coords)
            assert torch.equal(res.samples.feats.float().cpu(), y)
            assert len(audit) == i+1 and audit[-1]["fallbacks"] == 0
            assert all(b.self_attn.draft_attention2_options is None for b in model.blocks)
            assert (sampler.sample_once, attention.draft_attention2) == original[1:]
            audit[-1].update(sample=sample, equal_to_mc15=True)
            print("PIPELINE", sample, audit[-1]["counts"], flush=True)
            del res
    assert (sampler.sample, sampler.sample_once, attention.draft_attention2) == original
    dump(args.root/"pipeline-check.json", dict(hr=audit, lr_dispatch_untouched=True,
                                                restored=True, invalid_schedule_rejected=True))
    print("PIPELINE_OK")


if __name__ == "__main__":
    main()
