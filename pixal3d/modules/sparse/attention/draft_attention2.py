"""Run Anemoi on each sample's active voxels in their existing order."""

import torch


def draft_attention2(qkv, *, layer, sparse_config, quant_config):
    from anemoi.layers.attention import VisualLayout, anemoi_attention

    q, k, v = qkv.feats.unbind(dim=1)
    outputs = []
    for sample in qkv.layout:
        length = sample.stop - sample.start
        if length == 0:
            continue
        outputs.append(anemoi_attention(
            q[sample].unsqueeze(0),
            k[sample].unsqueeze(0),
            v[sample].unsqueeze(0),
            layout=VisualLayout(video_shape=(1, 1, length)),
            layer=layer,
            sparse_config=sparse_config,
            quant_config=quant_config,
        ).squeeze(0))

    return qkv.replace(torch.cat(outputs, dim=0) if outputs else q)
