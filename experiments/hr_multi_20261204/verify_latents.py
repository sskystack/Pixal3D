"""Verify stored HR latents and their logged MSE without GPU work."""
import json
import math
from pathlib import Path
import torch

torch.set_num_threads(4)
root = Path(__file__).resolve().parent
records = {}
for line in (root / 'run.log').read_text().splitlines():
    if not line.startswith('PIXPROFILE '):
        continue
    record = json.loads(line.removeprefix('PIXPROFILE '))
    if record['kind'] == 'latent':
        records[record['image'], record['order'][-1]] = record

for image in ('0_img', '1_img', '4_img', '10_img'):
    data = {k: torch.load(root / image / f'latent_{k}.pt',
                          weights_only=True, map_location='cpu') for k in ('sdpa','hr')}
    assert torch.equal(data['sdpa']['coords'], data['hr']['coords']), image
    values = []
    reproducible = {k: torch.equal(data['sdpa'][k], data['hr'][k]) for k in ('sdpa', 'hr')}
    for order, tensors in data.items():
        actual = (tensors['sdpa'] - tensors['hr']).square().mean().item()
        assert math.isclose(actual, records[image, order]['mse'], rel_tol=1e-6), image
        values.append(actual)
    print(json.dumps({'image': image, 'mse_by_order': values, 'bitwise_repeat': reproducible}))
