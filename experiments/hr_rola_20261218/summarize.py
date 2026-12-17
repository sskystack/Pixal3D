"""Audit paired HR trial JSONs, execution log and unmodified mesh-to-image links."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean

from PIL import Image

SAMPLES = ('0_img', '1_img', '4_img', '10_img')
MODES = ('sdpa', 'da15', *(f'w{i}' for i in range(1,10)))
STATS = ('total_s','hr_s','setup_s','first_s','later_s','trial0_s','trial1_s')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_hash(x):
    return isinstance(x, str) and bool(re.fullmatch('[a-f0-9]{64}', x))


def collect_reference(outputs):
    refs = {}
    for s in SAMPLES:
        last = read(outputs / 'HR_SPEED15_20261215' / f'{s}.json')
        sdpa = read(outputs / 'HR_SDPA_20261216' / f'{s}.json')
        draft = [r for r in last['rows'] if r['mode']=='da15']
        check(len({r['latent_sha256'] for r in draft})==1, f'{s} historical DA hash')
        check(all(last[k]==sdpa[k] for k in ('n','seed','input_sha256','sampler','device','torch_version')),
              f'{s} historical setups')
        refs[s] = {k:last[k] for k in ('n','seed','input_sha256','sampler','device','torch_version')}
        refs[s].update(previous_sha256={'sdpa':sdpa['reference_sha256'],'da15':draft[0]['latent_sha256']},
                       kept_per_head=draft[0]['kept_per_head'],available_per_head=draft[0]['available_per_head'])
    return refs


def audit_sample(d, name, ref, step, modes=MODES):
    check(d['sample']==name and d['seed']==42 and d['pair_step']==step, f'{name} wrong protocol')
    for key in ('n','seed','input_sha256','sampler','previous_sha256','device','torch_version'):
        check(ref[key]==d[key], f'{name} changed {key}')
    check(list(modes)==d['modes'] and len(d['rows'])==3*len(modes), f'{name} incomplete grid')
    check(d['sampler']['params']['steps']==12, 'wrong number of sampler steps')
    check(set(d['input_sha256'])=={'coords','proj','noise','global','neg_proj','neg_global'} and
          all(valid_hash(v) for v in d['input_sha256'].values()), f'{name} invalid input hashes')
    order = list(modes)
    random.Random(1218 + SAMPLES.index(name)).shuffle(order)
    expected = [(m, r) for r, seq in ((-1, modes),(0,order),(1,order[::-1])) for m in seq]
    by_mode = {m:[] for m in modes}
    for (mode, r), row in zip(expected, d['rows']):
        key = f'{name}/{mode}/{r}'
        check(row['mode']==mode and row['trial']==r and row['warmup'] is (r<0), key+' order')
        a = int(mode[1:])/10 if mode.startswith('w') else 0.
        check(row['alpha']==a, key+' alpha')
        check(all(math.isfinite(row[m]) and row[m]>0 for m in ('total_s','hr_s','setup_s','peak_bytes')),
              key+' invalid time or peak')
        check(math.isclose(row['total_s'], row['setup_s']+row['hr_s'], abs_tol=1.e-7),
              key+' total not setup + sampler')
        steps = row['step_ms']
        check(len(steps)==12 and all(math.isfinite(v) and v>0 for v in steps) and
              sum(steps) / 1000 <= row['hr_s'] * 1.003, key+' invalid step times')
        check(valid_hash(row['latent_sha256']), key+' invalid hash')
        if mode in ('sdpa','da15'):
            check(d['previous_sha256'][mode]==row['latent_sha256'], key+' baseline mismatch')
        if mode != 'sdpa':
            check(row['fp16_tile_calls']==row['layout_calls']==630, key+' sparse call count')
        if r<0:
            check(row['forwards']==21 and row['linear_calls']==(630 if a else 0), key+' linear route')
            if mode != 'sdpa':
                total, kept = row['available_per_head'], row['kept_per_head']
                check(kept==ref['kept_per_head'] and total==ref['available_per_head']==((d['n']+63)//64)**2
                      and math.isclose(kept/total,row['selected_fraction']) and abs(kept-.15*total)<=2,
                      key+' wrong block budget')
            if mode=='w1':
                tests = row['kernel_checks']
                check([t['call'] for t in tests]==[0,314,629] and all(
                    t['dtype']=='torch.bfloat16' and 0<=t['rel_fp32']<.01 and 0<=t['rel_cast']<.004
                    for t in tests), key+' actual kernel validation')
        else:
            check(by_mode[mode][0]['latent_sha256']==row['latent_sha256'], key+' nondeterministic')
        by_mode[mode].append(row)
    check(len({v[0]['latent_sha256'] for v in by_mode.values()})==len(modes),
          f'{name} duplicate output')
    out = {}
    for mode, (warm,r0,r1) in by_mode.items():
        times = {m:mean([r0[m],r1[m]]) for m in ('total_s','hr_s','setup_s')}
        times.update(first_s=mean(r['step_ms'][0] for r in (r0,r1))/1000,
                     later_s=mean(sum(r['step_ms'][1:]) for r in (r0,r1))/1000,
                     trial0_s=r0['total_s'], trial1_s=r1['total_s'])
        out[mode] = dict(sample=name, mode=mode, pair_step=step, alpha=warm['alpha'], **times)
    return out


def audit_pictures(root, name, d):
    m = read(root/'raw'/f'{name}-meshes.json')
    cam = read(root/'views'/f'{name}.json')
    check(list(m)==list(cam['renders'])==list(MODES), name+' incomplete mesh/render list')
    check(cam['sample']==name and cam['angles']==[25,115,215] and cam['elevation']==13 and
          cam['transform']==[-1,1,-1] and cam['extent']>=cam['base_extent']>0 and
          len(cam['center'])==3 and all(math.isfinite(v) for v in (*cam['center'], cam['extent'])),
          name+' invalid camera')
    for row in d['rows'][:len(MODES)]:
        mode = row['mode']
        key = f'{name}/{mode}'
        mesh, image = m[mode], cam['renders'][mode]
        check(mesh['latent_sha256']==row['latent_sha256'] and mesh['resolution']==1024 and
              mesh['repaired'] is False and mesh['vertices']>0 and mesh['faces']>0 and
              image['empty'] is False, key+' invalid or empty decoder output')
        check(valid_hash(mesh['sha256']) and mesh['sha256']==image['mesh_sha256'], key+' mesh hash')
        path = root/'views'/f'{name}-{mode}.png'
        check(sha(path)==image['png_sha256'], key+' render hash')
        with Image.open(path) as pic:
            pic.load()
            w = cam['side']
            check(pic.size==(3*w,w) and pic.mode=='RGB' and pic.format=='PNG', key+' render dimensions')
            missed = image.get('subpixel_misses',{})
            check(isinstance(missed,dict) and set(missed)<=set(map(str,cam['angles'])) and
                  all(0<=v<1 for v in missed.values()),key+' invalid subpixel record')
            views=set()
            for i in range(3):
                single=pic.crop((i*w,0,(i+1)*w,w))
                if str(cam['angles'][i]) in missed:
                    check(single.getextrema()==tuple((c,c) for c in cam['background']),
                          key+' unexpected pixels on registered subpixel miss')
                    continue
                check(single.getextrema()[0][1]-single.getextrema()[0][0]>5, key+' blank frame')
                views.add(hashlib.sha256(single.tobytes()).digest())
            check(len(views)==3-len(missed), key+' repeated angle')
    return cam


def audit_log(log, datasets):
    lines = log.strip().splitlines()
    idle = [line.split() for line in lines if ' IDLE_CONFIRMED ' in line]
    devices = {d['uuid'] for d in datasets}
    check(len(idle)==1 and {idle[0][3]}==devices, 'no matching idle confirmation')
    check('FINISHED'==lines[-3] and lines[-2].endswith(' RELEASED '+idle[0][2]) and
          lines[-1]=='EXIT=0' and not any('STOP_' in z or 'NOT_IDLE_ON_RETURN' in z for z in lines),
          'incomplete or contaminated GPU run')
    tags = [line.split() for line in lines if line.startswith('DEVICE ')]
    check(len(tags)==1 and tags[0][1]==idle[0][3] and tags[0][2]=='PID', 'GPU PID / UUID')
    ends = [line.split() for line in lines if line.startswith('END ')]
    flat = [(d['sample'],r) for d in datasets for r in d['rows']]
    check(len(ends)==len(flat), 'log length')
    for fields, (name,r) in zip(ends,flat):
        check(fields[1:4]==[name,str(r['trial']),r['mode']] and fields[6]==r['latent_sha256'][:10]
              and all(abs(float(fields[i])-r[k])<=5.01e-6 for i,k in ((4,'total_s'),(5,'hr_s'))),
              'log and trial mismatch')
    return dict(physical_gpu=int(idle[0][2]), uuid=idle[0][3], pid=int(tags[0][3]),
                guard_start=idle[0][0], guard_release=lines[-2].split()[0])


def aggregate(table, step):
    rows = []
    avg = {m:dict(sample='mean', mode=m, pair_step=step, alpha=table[SAMPLES[0]][m]['alpha'],
                  **{k:mean(table[s][m][k] for s in SAMPLES) for k in STATS}) for m in MODES}
    for sample in (*SAMPLES, 'mean'):
        block = avg if sample=='mean' else table[sample]
        for mode in MODES:
            row = dict(block[mode])
            row.update(speedup=block['sdpa']['total_s']/row['total_s'],
                       saved_pct=100*(1-row['total_s']/block['sdpa']['total_s']),
                       delta_vs_draft_s=row['total_s']-block['da15']['total_s'],
                       hr_speedup=block['sdpa']['hr_s']/row['hr_s'])
            rows.append(row)
    return rows


def write(root, path, rows):
    with (root/path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(root, step):
    refs = read(root/'references.json')
    datasets = [read(root/'raw'/f'{s}.json') for s in SAMPLES]
    check(len({d['source'] for d in datasets})==1, 'mixed source')
    report = audit_log((root/'run.log').read_text(), datasets)
    table, paired, tests = {}, [], []
    for name, d in zip(SAMPLES,datasets):
        table[name] = audit_sample(d, name, refs[name], step)
        audit_pictures(root, name, d)
        tests.extend(d['rows'][2]['kernel_checks'])
        for row in d['rows']:
            if not row['warmup']:
                paired.append(dict(sample=name, mode=row['mode'], pair_step=step, trial=row['trial'],
                                   **{k:row[k] for k in ('alpha','setup_s','hr_s','total_s','peak_bytes','latent_sha256')}))
    rows = aggregate(table, step)
    for r in rows[-len(MODES):]:
        print(r['mode'], *(round(r[k],6) for k in ('total_s','speedup','delta_vs_draft_s')))
    report.update(pair_step=step, formal_trials=len(paired), warmups=len(SAMPLES)*len(MODES),
                  decoded_meshes=len(SAMPLES)*len(MODES), views=3*len(SAMPLES)*len(MODES),
                  baseline_matches=2*len(SAMPLES), relative_error_max_fp32=max(t['rel_fp32'] for t in tests),
                  relative_error_max_cast=max(t['rel_cast'] for t in tests))
    write(root,'summary.csv',rows)
    write(root,'trials.csv',paired)
    (root/'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--step',type=int,choices=(1,2),default=1)
    p.add_argument('--reference-outputs',type=Path, help='Rebuild the input-only historical reference manifest')
    args=p.parse_args()
    if args.reference_outputs:
        (args.root/'references.json').write_text(json.dumps(collect_reference(args.reference_outputs),indent=2)+'\n')
    print(summarize(args.root, args.step))
