"""Keep the targeted timing replication separate from the full, prespecified grid."""
from pathlib import Path
import argparse
import json
from summarize import audit_log, audit_sample, read, write, check


def verify(root):
    sample = '1_img'
    modes = ('sdpa','da15','w7')
    folder=root/'xyz'/'recheck'
    original=read(root/'xyz'/'raw'/(sample+'.json'))
    followup=read(folder/'raw'/(sample+'.json'))
    ref=read(root/'references.json')[sample]
    report=audit_log((folder/'run.log').read_text(),[followup])
    before=audit_sample(original,sample,ref,2)
    after=audit_sample(followup,sample,ref,2,modes)
    check(all(original[k]==followup[k] for k in ('uuid','source','triton','device','sampler','seed',
          'input_sha256','torch_version','n')), 'replication hardware, version or setup mismatch')
    for m in modes:
        digest = {r['latent_sha256'] for d in (original,followup) for r in d['rows'] if r['mode']==m}
        check(len(digest)==1, f'{m} replication failed')
    rows=[]
    for name, table, raw in [('full',before,original),('recheck',after,followup)]:
        for m in modes:
            t=table[m]
            trials=[r for r in raw['rows'] if r['mode']==m and not r['warmup']]
            rows.append(dict(measurement=name, mode=m, trial0_s=t['trial0_s'],trial1_s=t['trial1_s'],
                             total_s=t['total_s'], speedup=table['sdpa']['total_s']/t['total_s'],
                             step4_trial0_ms=trials[0]['step_ms'][3], step5_trial0_ms=trials[0]['step_ms'][4],
                             step4_trial1_ms=trials[1]['step_ms'][3], step5_trial1_ms=trials[1]['step_ms'][4]))
    write(folder,'timing.csv',rows)
    report.update(sample=sample,modes=modes,matched_trajectory_hashes=True,original_timing_preserved=True)
    (folder/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return rows


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    for r in verify(p.parse_args().root):
        print(r['measurement'],r['mode'],r['trial0_s'],r['trial1_s'],r['speedup'])
