"""Combine per-image data, preserving the two distinct denominators."""
from pathlib import Path
import argparse
import json
from statistics import mean

def aggregate(root):
    audited = json.loads((root/'verified.json').read_text())
    samples = ('0_img', '1_img', '4_img', '10_img')
    stats = {}
    for n in samples:
        metrics = json.loads((root/'figures'/f'{n}.json').read_text())['methods']
        audit = json.loads((root/n/'audit.json').read_text())
        assert len(audit['scan'])==30 and all(len(row)==12 for row in audit['scan'].values())
        base_gaps = sum(v['newly_uncovered_pixels'] for v in metrics['base']['views'])
        for mode, obj in metrics.items():
            now = sum(v['newly_uncovered_pixels'] for v in obj['views'])
            same = obj['pooled_on_base_gaps']
            assert sum(same.values())==base_gaps and same['no_hit']<=now
            m = audit['arms'].get(mode,{})
            row = dict(interior_gap_fraction=obj['mean_newly_uncovered'],
                       near=same['within_4_vox'], far=same['other_depth'], open=same['no_hit'],
                       appeared=now-same['no_hit'], total_open=now)
            if mode!='sdpa':
                row.update(missed_blocks=m['missed'] if mode!='oracle' else 0,
                           missed_queries=m['missed_tokens'] if mode!='oracle' else 0,
                           head_relative_l2=m['used_rel'], latent_relative_l2=m['latent_rel'])
            stats.setdefault(mode,{})[n]=row
    result = {}
    for mode,rows in stats.items():
        result[mode] = {k:(mean if k.endswith(('_fraction','_l2')) else sum)(v[k] for v in rows.values())
                        for k in rows[samples[0]]}
    return dict(images=samples,
             denominators='Gap fraction and relative L2 are equally weighted by image. Pixel, block and query counts are sums. Near, far, open partition base gaps. Appeared counts gaps outside the base gap rays.',
             reference_queries=sum(audited[n]['selection']['n_queries'] for n in samples),
             reference_blocks=sum(audited[n]['selection']['blocks'] for n in samples),
             aggregate=result,by_method=stats)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    data=aggregate(root)
    (root/'summary.json').write_text(json.dumps(data,indent=2)+'\n')
    for mode,row in data['aggregate'].items():
        print(mode,' '.join(f'{key}={val:.6g}' for key,val in row.items()))
