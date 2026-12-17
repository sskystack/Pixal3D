"""Apply DraftAttention2 to each sample's active voxels in their existing order."""

import math
import torch
from torch.nn import functional as F


def _pool_blocks(x, block_size):
    length = x.shape[-2]
    padding = -length % block_size
    positions = torch.arange(length + padding, device=x.device).reshape(-1, block_size)
    valid = positions < length
    blocks = F.pad(x, (0, 0, 0, padding)).unflatten(-2, (-1, block_size))
    mean = blocks.sum(dim=-2) / valid.sum(dim=-1, keepdim=True)
    maximum = blocks.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(dim=-2)
    return mean, maximum


def _draft_block_mask(q, k, sparsity, maxpool_weight):
    q_mean, q_max = _pool_blocks(q.float(), 128)
    k_mean, k_max = _pool_blocks(k.float(), 64)
    scale = q.shape[-1] ** -0.5
    mean_prob = ((q_mean @ k_mean.transpose(-2, -1)) * scale).softmax(dim=-1)
    max_prob = ((q_max @ k_max.transpose(-2, -1)) * scale).softmax(dim=-1)
    scores = mean_prob.lerp(max_prob, maxpool_weight)
    rows, cols = scores.shape[-2:]
    retained = min(rows * cols, max(rows, math.floor((1.0 - sparsity) * rows * cols + 0.5)))
    best = scores.argmax(dim=-1, keepdim=True)
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, best, True)
    if retained > rows:
        ranked = scores.masked_fill(mask, -torch.inf).flatten(-2)
        indices = ranked.topk(retained - rows, dim=-1, sorted=False).indices
        mask.flatten(-2).scatter_(-1, indices, True)
    return mask


def _sparge_attention(q, k, v, sparse_config):
    q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
    if q.size(-2) < 128:
        return F.scaled_dot_product_attention(q, k, v).squeeze(0).transpose(0, 1)

    from spas_sage_attn.core import block_sparse_sage2_attn_cuda

    mask = _draft_block_mask(q, k, sparse_config.sparsity_ratio, sparse_config.maxpool_weight)
    out = block_sparse_sage2_attn_cuda(q, k, v, mask_id=mask, pvthreshd=math.inf)
    return out.squeeze(0).transpose(0, 1).to(q.dtype)


def draft_attention2(qkv, *, layer, sparse_config, quant_config, backend="anemoi", operands=None,
                     anemoi_runner=None, linear_weight=0., linear_inputs=None, linear_pair_step=1):
    if linear_weight:
        if linear_inputs is None:
            raise ValueError("Missing pre-RoPE Q/K and phases for Draft linear compensation")
        from .rola_triton import linear_fusion
        q_norm, k_norm, phases = linear_inputs
    if backend == "anemoi":
        from anemoi.layers.attention import VisualLayout, anemoi_attention

    q, k, v = qkv.feats.unbind(dim=1) if operands is None else operands
    outputs = []
    for sample in qkv.layout:
        length = sample.stop - sample.start
        if length == 0:
            continue
        if backend == "sparge-sm80":
            out = _sparge_attention(q[sample], k[sample], v[sample], sparse_config)
        else:
            query, key, value = (t[sample].unsqueeze(0) for t in (q, k, v))
            if anemoi_runner is None and torch.cuda.get_device_capability(q.device) == (8, 9):
                # SM89's native packer expects contiguous BSHD inputs.
                query, key, value = (t.contiguous() for t in (query, key, value))
            runner = anemoi_attention if anemoi_runner is None else anemoi_runner
            out = runner(
                query, key, value,
                layout=VisualLayout(video_shape=(1, 1, length)),
                layer=layer,
                sparse_config=sparse_config,
                quant_config=quant_config,
            ).squeeze(0)
        if linear_weight:
            # The sparse output has already been restored to the input token order.
            # Never pool context across objects in a ragged batch.
            out = linear_fusion(q_norm[sample], k_norm[sample], v[sample], phases[sample],
                                out, linear_weight, pair_step=linear_pair_step)
        outputs.append(out)

    if operands is not None and len(outputs) == 1:
        return qkv.replace(outputs[0])
    return qkv.replace(torch.cat(outputs, dim=0) if outputs else q)
