"""Guarded native GPU checks. Reference uses PyTorch interleaved complex rotations."""
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
from pixal3d.modules.sparse.attention.rola_triton import linear_fusion


def reference(q, k, v, phases, s, a, step, *, match_casts=False):
    def feature(x):
        x = x.float().reshape(*x.shape[:2], 64, 2)[:, :, :32*step:step]
        rot = torch.view_as_complex(F.silu(x)) * phases[:, None, :32*step:step]
        z = torch.view_as_real(rot).flatten(-2)
        return z.bfloat16().float() if match_casts else z

    qe, ke = feature(q), feature(k)
    c = torch.einsum('nhr,nhd->hrd', ke, v.float())
    if match_casts:
        c = c.bfloat16().float()
    z = torch.einsum('nhr,hrd->nhd', qe, c)
    r = (s.float().square().mean(-1, keepdim=True) + 1.e-6).sqrt()
    return s.float() + a * r * F.rms_norm(z, (128,), eps=1.e-6)


def relative(y, base):
    return float((y.float() - base.float()).norm() / base.float().norm().clamp_min(1.e-9))


def guarded():
    if not __debug__ or os.environ.get('MC_REQUIRE_IDLE') != '1':
        raise RuntimeError("Run via launch.sh with assertions")
    uuid = os.environ['MC_GPU_UUID']
    assert os.environ['CUDA_VISIBLE_DEVICES'] == uuid and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    if hasattr(props, 'uuid'):
        assert str(props.uuid).removeprefix('GPU-').lower() == uuid[4:].lower(), (props, uuid)
    assert torch.cuda.get_device_capability(0) == (8, 9)
    print('DEVICE', uuid, 'PID', os.getpid(), torch.__version__, triton.__version__, flush=True)
    torch.set_float32_matmul_precision('highest')


@torch.inference_mode()
def main():
    guarded()
    torch.manual_seed(42)
    report = []
    for n, heads in ((1, 2), (63, 3), (64, 2), (129, 2), (1031, 3), (13731, 12)):
        # V has the same non-contiguous sequence stride as unbound QKV.
        q, k, v = torch.randn(n, 3, heads, 128, device='cuda', dtype=torch.bfloat16).unbind(1)
        q, k = q.contiguous(), k.contiguous()
        s = torch.randn_like(q)
        angles = torch.randn(n, 64, device='cuda') * 10.
        phase = torch.polar(torch.ones_like(angles), angles)
        assert linear_fusion(q, k, v, phase, s, 0.) is s
        for step in (1, 2):
            for a in (.1, .9):
                y = linear_fusion(q, k, v, phase, s, a, pair_step=step)
                ref = reference(q, k, v, phase, s, a, step)
                rounded = reference(q, k, v, phase, s, a, step, match_casts=True).to(s.dtype)
                row = dict(n=n, heads=heads, alpha=a, step=step, rel_fp32=relative(y, ref),
                           rel_cast=relative(y, rounded))
                assert torch.equal(y, linear_fusion(q, k, v, phase, s, a, pair_step=step))
                assert torch.isfinite(y).all() and y.dtype == s.dtype
                assert row['rel_fp32'] < .01 and row['rel_cast'] < .004, row
                report.append(row)
                print('CHECK', row)
        assert torch.equal(s, linear_fusion(q, k, torch.zeros_like(v), phase, s, .9))
        assert torch.equal(s, linear_fusion(torch.zeros_like(q), k, v, phase, s, .1))
        assert torch.isfinite(linear_fusion(q, k, v, phase, s * 0, .9)).all()
    for a in (float('nan'), -0.1, 1.1):
        try:
            linear_fusion(q, k, v, phase, s, a)
        except ValueError:
            continue
        raise AssertionError(a)
    # Check that real ragged slicing never mixes objects, including an empty one.
    from pixal3d.modules.sparse.attention.draft_attention2 import draft_attention2
    from types import SimpleNamespace
    q, k, v, phase = (x[:129] for x in (q, k, v, phase))
    holder = SimpleNamespace(layout=[slice(0, 0), slice(0, 37), slice(37, 129)], replace=lambda z:z)
    def echo(query, key, value, **kwargs):
        return query.contiguous()
    fused = draft_attention2(holder, layer=0, sparse_config=None, quant_config=None,
                             operands=(q,k,v), anemoi_runner=echo, linear_weight=.5,
                             linear_inputs=(q,k,phase))
    parts = [linear_fusion(q[b], k[b], v[b], phase[b], q[b], .5) for b in holder.layout[1:]]
    assert torch.equal(fused, torch.cat(parts))
    assert not torch.equal(fused, linear_fusion(q, k, v, phase, q, .5))
    root = Path(os.environ['STUDY_ROOT'])
    data = dict(tests=report, torch=torch.__version__, triton=triton.__version__,
                uuid=os.environ['MC_GPU_UUID'], ragged=True, zero_bypass=True)
    (root / ('kernels-' + Path(os.environ['STUDY_SOURCE']).name + '.json')).write_text(
        json.dumps(data, indent=2, allow_nan=False) + '\n')
    print('FINISHED')


if __name__ == '__main__':
    main()
