"""Reopen the saved HR latent and raw mesh on CPU and verify all local identifiers.

Run from the directory containing main01/ and xyz01/, with CUDA_VISIBLE_DEVICES=''
and the same PyTorch version used by sweep.py. This script writes only to stdout.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np


def require(test, context):
    if not test:
        raise ValueError(context)


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**22), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def raw_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view('uint8')).hexdigest()


def verify_run(root):
    import torch
    torch.set_num_threads(1)
    samples = ['0_img', '1_img', '4_img', '10_img']
    modes = ['sdpa','da15'] + [f'w{i}' for i in range(1,10)]
    require(root.resolve()==Path.cwd()/root and root.is_dir(), 'bad input directory')
    require(root.with_suffix('.log').read_text().strip().endswith('EXIT=0'), 'unfinished run')
    files = 0
    for s in samples:
        trial = json.loads((root/(s+'.json')).read_text())
        manifest = json.loads((root/(s+'-meshes.json')).read_text())
        require(modes==list(manifest)==trial['modes'] and trial['sample']==s, s)
        for m in modes:
            seq = [r for r in trial['rows'] if r['mode']==m]
            base = root/s/m
            source = base.with_suffix('.pt')
            z = base.with_suffix('.npz')
            coords, values = torch.load(source, map_location='cpu', weights_only=True)
            require([r['trial'] for r in seq]==[-1,0,1], base)
            require(values.dtype==torch.float32 and len(values)==len(coords)==trial['n'], base)
            require(np.isfinite(values.numpy()).all(), base)
            require(raw_digest(coords.numpy())==trial['input_sha256']['coords'], base)
            latent = raw_digest(values.numpy())
            meta = manifest[m]
            require({latent}=={r['latent_sha256'] for r in seq}=={meta['latent_sha256']}, base)
            require(meta['resolution']==1024 and meta['repaired'] is False, base)
            checksum = file_digest(z)
            require(checksum==meta['sha256'], base)
            with np.load(z,allow_pickle=False) as data:
                require(set(data.files)=={'vertices','faces'}, base)
                v, f = data['vertices'], data['faces']
            require(v.shape==(meta['vertices'],3) and f.shape==(meta['faces'],3), base)
            require(v.dtype==np.float32 and f.dtype==np.int32, base)
            require(np.isfinite(v).all() and len(f)>0 and f.min()>=0 and f.max()<len(v), base)
            print('CHECKED', root.name, s, m, latent, checksum, file_digest(source), flush=True)
            files += 2
            del v, f, coords, values
    require(not torch.cuda.is_initialized(), 'CUDA initialization is forbidden for the archive audit')
    print('FILES',root.name,files,'CPU_ONLY',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'set CUDA_VISIBLE_DEVICES to the empty string')
    for run in args.runs:
        require(re.fullmatch(r'[a-z][a-z0-9_-]+', run), 'expected a run name')
        verify_run(Path(run))
    print('FINISHED')
