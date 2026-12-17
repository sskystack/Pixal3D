"""Bind the local figures to their original sample, latent and NAS files.

Run after summarize.py, for the primary study alone or with the XYZ arm.
No mesh score is computed here.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from gallery import read_results
from summarize import MODES, SAMPLES, audit_pictures, check, read, valid_hash, write


def read_storage_receipt(folder, run, mesh_rows):
    path = folder/'storage.log'
    if not path.is_file():
        return {}
    entries = path.read_text().strip().splitlines()
    check(entries[-3:]==[f'FILES {run} 88 CPU_ONLY','FINISHED','EXIT=0'], 'incomplete CPU verification')
    rows = {}
    for line in entries:
        if line.startswith('CHECKED '):
            _, name, s, mode, latent, mesh, pt = line.split()
            check(name==run and all(valid_hash(x) for x in (latent,mesh,pt)), 'invalid digest record')
            check((s,mode) not in rows, 'duplicate readback')
            rows[s,mode] = latent, mesh, pt
    check(set(rows)==set(mesh_rows), 'incomplete readback')
    return rows


def catalog(root, run_names):
    data, rows, guard, paired, spans, costs = {}, [], [], [], [], []
    for step, run in enumerate(run_names, 1):
        folder = root if step == 1 else root / 'xyz'
        validation = read(folder / 'validation.json')
        lines = (folder/'run.log').read_text().splitlines()
        plans = [line for line in lines if line.startswith('PLAN ')]
        check(len(plans)==1 and f"run='{run}'" in plans[0] and f'pair_step={step},' in plans[0],
              'run or projection does not match launcher log')
        mesh_lines = [line.split() for line in lines if line.startswith('MESH ')]
        check([(fields[1],fields[2]) for fields in mesh_lines] ==
              [(s,m) for s in SAMPLES for m in MODES], 'log mesh modes')
        mesh_rows = {(f[1],f[2]):(int(f[3]),int(f[4])) for f in mesh_lines}
        receipt = read_storage_receipt(folder,run,mesh_rows)
        for kind, tag in [('views','RENDERED'), ('orbit','ORBIT')]:
            if not (folder/kind).exists():
                continue
            entries = (folder/f'{kind}.log').read_text().strip().splitlines()
            check(entries[-2:]==['FINISHED','EXIT=0'], 'failed CPU render')
            objects = sorted(tuple(line.split()[1:3]) for line in entries if line.startswith(tag+' '))
            check(objects==sorted(mesh_rows), 'log render modes')
        check(validation['pair_step'] == step and validation['formal_trials'] == 88,
              'incomplete validation')
        guard.append(validation)
        read_results(folder, step)
        with (folder/'summary.csv').open(newline='', encoding='utf-8') as f:
            summary = {(r['sample'],r['mode']):r for r in csv.DictReader(f)}
        for sample in SAMPLES:
            trial = read(folder/'raw'/f'{sample}.json')
            cam = audit_pictures(folder, sample, trial)
            check(cam['exact_envelope'] < cam['extent'], 'camera bound')
            meshes = read(folder/'raw'/f'{sample}-meshes.json')
            orbit = folder/'orbit'/f'{sample}.json'
            sheets = read(orbit)['sheets'] if orbit.is_file() else {}
            if step == 1:
                data[sample] = trial, cam, meshes, sheets
            else:
                rt, rc, rm, rs = data[sample]
                check(all(rt[k]==trial[k] for k in ('input_sha256','seed','sampler','n',
                                                     'torch_version','triton','device')), 'input mismatch')
                check(all(rc[k]==cam[k] for k in ('center','extent','elevation','angles','transform',
                                                   'background','side')), 'inconsistent framing')
                for mode in ('sdpa','da15'):
                    check(meshes[mode]['latent_sha256']==rm[mode]['latent_sha256'], 'baseline changed')
                    paired.append(dict(sample=sample, mode=mode, latent_match=True,
                        mesh_bytes_match=meshes[mode]['sha256']==rm[mode]['sha256'],
                        views_bytes_match=cam['renders'][mode]['png_sha256']==rc['renders'][mode]['png_sha256'],
                        orbit_bytes_match=(sheets[mode]['webp_sha256']==rs[mode]['webp_sha256']
                                           if sheets and rs else None)))
            for mode in MODES:
                m = meshes[mode]
                check((m['vertices'],m['faces'])==mesh_rows[sample,mode], 'mesh counts')
                pt = ''
                if receipt:
                    latent, mesh, pt = receipt[sample,mode]
                    check(latent==m['latent_sha256'] and mesh==m['sha256'], 'NAS digest mismatch')
                rows.append(dict(run=run, pair_step=step, sample=sample, mode=mode,
                    alpha=summary[sample,mode]['alpha'], latent_sha256=m['latent_sha256'],
                    latent_path=f'{run}/{sample}/{mode}.pt', pt_sha256=pt,
                    mesh_path=f'{run}/{sample}/{mode}.npz',
                    mesh_sha256=m['sha256'], repaired=m['repaired'],
                    views=str((folder/'views'/f'{sample}-{mode}.png').relative_to(root)),
                    png_sha256=cam['renders'][mode]['png_sha256'],
                    orbit=str((folder/'orbit'/f'{sample}-{mode}.webp').relative_to(root)) if sheets else '',
                    webp_sha256=sheets[mode]['webp_sha256'] if sheets else ''))
        for mode in MODES:
            trials = [[float(summary[s,mode][f'trial{r}_s']) for s in SAMPLES] for r in (0,1)]
            rounds = list(map(mean,trials))
            check(abs(mean(rounds)-float(summary['mean',mode]['total_s'])) < 1e-9, 'mean mismatch')
            spans.append(dict(run=run, pair_step=step, mode=mode, first_round_s=rounds[0],
                              reversed_round_s=rounds[1], two_round_s=mean(rounds),
                              gap_s=abs(rounds[0]-rounds[1]),
                              max_within_sample_gap_s=max(abs(a-b) for a,b in zip(*trials))))
        delta = [float(summary[s,m][f'trial{i}_s'])-float(summary[s,'da15'][f'trial{i}_s'])
                 for s in SAMPLES for m in MODES[2:] for i in (0,1)]
        costs.append(dict(run=run, n_pairs=len(delta), slower_than_da15=sum(t>0 for t in delta),
                          min_diff_s=min(delta), max_diff_s=max(delta)))
    write(root,'mesh_index.csv',rows)
    write(root,'repeatability.csv',spans)
    summary = dict(runs=run_names, records=len(rows), raw_views=3*len(rows),
                   orbit_frames=36*sum(bool(row['orbit']) for row in rows),
                   storage_files_verified=2*sum(bool(row['pt_sha256']) for row in rows),
                   same_gpu=len({r['uuid'] for r in guard})==1, paired_baselines=paired,
                   matched_trial_costs=costs)
    (root/'archive_check.json').write_text(json.dumps(summary,indent=2)+'\n', encoding='utf-8')
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('primary_run')
    p.add_argument('xyz_run', nargs='?')
    args = p.parse_args()
    runs = [args.primary_run] + ([args.xyz_run] if args.xyz_run else [])
    print(catalog(args.root, runs))
