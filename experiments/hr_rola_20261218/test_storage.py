"""Small, CPU-only corruption test for the independent file reader."""
import contextlib
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from verify_storage import file_digest, raw_digest, verify_run


class StorageTest(unittest.TestCase):
    def test_readback_and_rejection(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(work.name)
        base = Path('sample')
        base.mkdir()
        base.with_suffix('.log').write_text('EXIT=0\n')
        v = np.eye(3, dtype='float32')
        f = np.array([[0,1,2]],dtype='int32')
        coords = torch.arange(12,dtype=torch.int32).reshape(3,4)
        modes = ['sdpa','da15']+[f'w{i}' for i in range(1,10)]
        for s in ['0_img','1_img','4_img','10_img']:
            (base/s).mkdir()
            manifest, rows = {}, []
            for i,m in enumerate(modes):
                src = base/s/m
                values = torch.ones((3,4),dtype=torch.float32)*(i+1)
                torch.save((coords, values), src.with_suffix('.pt'))
                latent = raw_digest(values.numpy())
                np.savez(src.with_suffix('.npz'), vertices=v, faces=f)
                manifest[m]=dict(vertices=3, faces=1, resolution=1024, repaired=False,
                    sha256=file_digest(src.with_suffix('.npz')), latent_sha256=latent)
                rows.extend(dict(mode=m,trial=j,latent_sha256=latent) for j in (-1,0,1))
            obj = dict(sample=s, n=3, modes=modes, rows=rows,
                       input_sha256=dict(coords=raw_digest(coords.numpy())))
            (base/(s+'.json')).write_text(json.dumps(obj))
            (base/(s+'-meshes.json')).write_text(json.dumps(manifest))
        out = StringIO()
        with contextlib.redirect_stdout(out):
            verify_run(base)
            file = base/'0_img'/'sdpa.npz'
            previous = file.read_bytes()
            file.write_bytes(previous+b'X')
            with self.assertRaises(ValueError):
                verify_run(base)
            file.write_bytes(previous)
            torch.save((coords,torch.zeros((3,4))),base/'0_img'/'sdpa.pt')
            with self.assertRaises(ValueError):
                verify_run(base)
        self.assertIn('FILES sample 88 CPU_ONLY',out.getvalue())


if __name__=='__main__':
    unittest.main()
