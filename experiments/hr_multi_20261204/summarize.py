"""Summarize matched HR timings and mesh/latent metrics from the stored run."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
samples = ('0_img', '1_img', '4_img', '10_img')
timings = defaultdict(list)
mse = defaultdict(list)
exports = set()
for line in (root / 'run.log').read_text().splitlines():
    if not line.startswith('PIXPROFILE '):
        continue
    record = json.loads(line.removeprefix('PIXPROFILE '))
    kind = record['kind']
    if kind == 'pair':
        key = (record['image'], record['mode'])
    elif kind == 'phase' and record['name'] == 'shape_hr_sampler':
        wall_s = record['wall_s']
    elif kind == 'flow' and record['stage'] == 'shape_hr':
        backend = record['timings']['self_attention_backend']
        assert record['steps'] == 12
        timings[key].append((record['tokens'], backend['calls'], backend['stream_ms']/1000, wall_s))
    elif kind == 'latent':
        mse[record['image']].append(record)
    elif kind == 'export':
        exports.add((record['image'], record['mode']))

rows = []
for image in samples:
    s, h = timings[image, 'sdpa'], timings[image, 'hr']
    assert len(s) == len(h) == len(mse[image]) == 2
    assert {(image,'hr'), (image,'sdpa')} <= exports
    assert all(x[:2] == s[0][:2] for x in s+h)
    assert {tuple(x['order']) for x in mse[image]} == {('sdpa','hr'), ('hr','sdpa')}
    assert all(x['shape'][0] == s[0][0] and math.isfinite(x['mse']) for x in mse[image])
    q = json.loads((root / image / 'metrics.json').read_text())
    assert q['samples_per_mesh'] == 100000 and q['voxel_resolution'] == 128
    row = {
        'image': image, 'tokens': s[0][0], 'backend_calls': s[0][1],
        'cd': q['cd_mean_unsquared'], 'iou': q['voxel_iou'], 'f1': q['surface_f1'],
        'latent_mse': mean(x['mse'] for x in mse[image]),
        **{f'{mode}_{name}_s': mean(x[col] for x in vals)
           for mode, vals in [('sdpa',s), ('hr',h)]
           for name, col in [('attention',2), ('sampler',3)]},
    }
    rows.append(row)

average = {k: mean(r[k] for r in rows) for k in rows[0] if k != 'image'}
with (root / 'summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows([*rows, {'image': 'mean', **average}])
summary = {'samples': rows, 'mean': average,
           'orders': {name: {'sdpa': timings[name,'sdpa'], 'hr': timings[name,'hr'],
                             'latent': mse[name]} for name in samples}}
(root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print((root / 'summary.csv').read_text())
