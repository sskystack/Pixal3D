"""Scoped adapter for a normal, single-image Pixal3D pipeline.run() invocation.

Each HR call creates its own calibration context. No caches survive a change
of image or seed. Do not run concurrent pipelines during the monkey patches.
"""
from contextlib import contextmanager
from functools import wraps
from inspect import signature
from unittest.mock import patch
import numpy as np

if __package__:
    from .pixal_mc import Policy, install
else:
    from pixal_mc import Policy, install


def validate_schedule(call, *args, **kwargs):
    bound = signature(call).bind(*args, **kwargs)
    bound.apply_defaults()
    values = bound.arguments
    steps = values["steps"]
    if steps != 12 or values["guidance_strength"] in (0, 1):
        raise ValueError("HR MC-Sparse currently expects 12 Euler steps with CFG enabled")
    scale = values["rescale_t"]
    lo, hi = values["guidance_interval"]
    t = np.linspace(1, 0, steps + 1)[:-1]
    t = scale * t / (1 + (scale - 1) * t)
    if ((lo <= t) & (t <= hi)).tolist() != [True] * 9 + [False] * 3:
        raise ValueError("Expected both CFG branches on HR steps 1 to 9 only")


@contextmanager
def use_hr_mc(pipeline, *, density=.15, backend="ada"):
    """Yield a list of completed HR diagnostics, leaving all other stages alone.

    >>> with use_hr_mc(pipe) as audit:
    ...     meshes = pipe.run(image, camera_params=camera, pipeline_type="1024_cascade")
    >>> print(audit[0]["counts"])
    """
    from pixal3d.modules.sparse.attention import modules as attention

    if not 0 < density < 1:
        raise ValueError("density is the retained fraction in (0, 1)")
    hr = pipeline.models["shape_slat_flow_model_1024"]
    sampler = pipeline.shape_slat_sampler
    original = sampler.sample
    if getattr(original, "_uses_mc", False):
        raise RuntimeError("Already inside use_hr_mc")
    audit = []

    @wraps(original)
    def dispatch(model, noise, *args, **kwargs):
        if model is not hr:
            return original(model, noise, *args, **kwargs)
        validate_schedule(original, model, noise, *args, **kwargs)
        if len(noise.layout) != 1:
            raise ValueError("This HR adapter is for a single sample")
        n = len(noise.coords)
        top = ((max(1, int(n * density)) + 127) // 128) * 128
        if top > n:
            raise ValueError("Aligned KV count exceeds the available tokens. Reduce density.")
        if any(b.self_attn.draft_attention2_options is not None for b in model.blocks):
            raise RuntimeError("Disable the other HR self-attention override before using MC-Sparse")
        with install(model, sampler, attention, Policy(density=density), n, backend) as ctrl:
            result = original(model, noise, *args, **kwargs)
            audit.append(dict(n=n, **ctrl.finish()))
        return result

    dispatch._uses_mc = True
    with patch.object(sampler, "sample", dispatch):
        yield audit
