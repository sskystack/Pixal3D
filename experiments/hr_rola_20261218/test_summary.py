"""Offline adversarial checks of timing, method and render provenance."""
from copy import deepcopy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
from summarize import MODES, SAMPLES, aggregate, audit_log, audit_pictures, audit_sample, sha


def fixture(name, index):
    rows = []
    ids = {mode:f'{i:064x}' for i,mode in enumerate(MODES, 1)}
    ref = dict(seed=42, n=13731, device='RTX 4090', torch_version='2.6.0', sampler={'params':{'steps':12}},
               input_sha256={k:'a'*64 for k in ('noise','coords','proj','neg_proj','global','neg_global')},
               previous_sha256={k:ids[k] for k in ('sdpa','da15')})
    obj = dict(**deepcopy(ref), sample=name, pair_step=1, modes=list(MODES), rows=rows, uuid='GPU-test')
    ref.update(kept_per_head=6934, available_per_head=46225)
    order = list(MODES)
    random.Random(1218 + index).shuffle(order)
    for r, seq in ((-1,MODES),(0,order),(1,order[::-1])):
        for mode in seq:
            a = int(mode[-1])/10 if mode.startswith('w') else 0.
            total = (1000. if r==-1 else ((15. if mode=='sdpa' else 10.+a) + 2*r + index))
            row = dict(mode=mode, trial=r, warmup=r<0, alpha=a, setup_s=.1, total_s=total,
                       hr_s=total-.1, peak_bytes=3000, step_ms=[200.]*12, latent_sha256=ids[mode])
            if mode!='sdpa':
                row.update(fp16_tile_calls=630, layout_calls=630, kept_per_head=6934,
                           available_per_head=46225, selected_fraction=6934/46225)
            if r==-1:
                row.update(forwards=21, linear_calls=630 if a else 0)
                if mode=='w1':
                    row['kernel_checks'] = [dict(call=i, dtype='torch.bfloat16', rel_fp32=.002, rel_cast=.0001)
                                            for i in (0,314,629)]
            rows.append(row)
    return obj, ref


def log_for(obj):
    return '\n'.join(['t0 IDLE_CONFIRMED 7 GPU-test RTX 4090','DEVICE GPU-test PID 123 torch triton',
             *(f"END {obj['sample']} {r['trial']} {r['mode']} {r['total_s']} {r['hr_s']} {r['latent_sha256'][:10]}"
               for r in obj['rows']), 'FINISHED','t1 RELEASED 7','EXIT=0'])


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.name = SAMPLES[0]
        self.data, self.ref = fixture(self.name, 0)

    def test_averages_and_denominator(self):
        table = {}
        for idx, s in enumerate(SAMPLES):
            d, ref = fixture(s,idx)
            table[s] = audit_sample(d,s,ref,1)
        rows = {(r['sample'],r['mode']):r for r in aggregate(table,1)}
        self.assertEqual(rows['0_img','sdpa']['total_s'],16)
        self.assertEqual(rows['mean','sdpa']['total_s'],17.5)
        self.assertEqual(rows['mean','da15']['total_s'],12.5)
        self.assertAlmostEqual(rows['mean','w1']['speedup'],17.5/12.6)
        self.assertAlmostEqual(rows['mean','w1']['delta_vs_draft_s'],.1)

    def test_invalid_rows(self):
        for idx, change in [(0,{'alpha':.3}), (1,{'linear_calls':630}), (2,{'linear_calls':0}),
                            (1,{'kept_per_head':200}), (0,{'latent_sha256':'a'*64}),
                            (4,{'forwards':20}), (3,{'layout_calls':0}), (16,{'latent_sha256':'0'*64}),
                            (19,{'hr_s':float('nan')}),(21,{'total_s':2000.}),
                            (11,{'warmup':True}),(16,{'step_ms':[1]*11}),(23,{'trial':0})]:
            with self.subTest(row=idx,change=change), self.assertRaises(ValueError):
                d=deepcopy(self.data)
                d['rows'][idx].update(change)
                audit_sample(d,self.name,self.ref,1)

    def test_incomplete_or_mixed(self):
        for change in ({'rows':self.data['rows'][:-1]}, {'pair_step':2}, {'seed':88}, {'n':128}):
            with self.assertRaises(ValueError):
                audit_sample(dict(self.data, **change),self.name,self.ref,1)
        self.data['rows'][-2:]=self.data['rows'][-2:][::-1]
        with self.assertRaises(ValueError):
            audit_sample(self.data,self.name,self.ref,1)

    def test_detect_guard_or_timing_mismatch(self):
        log=log_for(self.data)
        self.assertEqual(audit_log(log,[self.data])['physical_gpu'],7)
        for invalid in (log.replace('RELEASED 7','RELEASED 0'),log.replace('EXIT=0','EXIT=75'),
                        log.replace('GPU-test','GPU-other'),log.replace('FINISHED','STOP_NEW_OCCUPANT\nFINISHED'),
                        log.replace('END 0_img','END 1_img'),log.replace('1000.0','30.0')):
            with self.assertRaises(ValueError):
                audit_log(invalid,[self.data])

    def test_targeted_replication_does_not_replace_full_grid(self):
        from audit_recheck import verify
        name=SAMPLES[1]
        data, ref=fixture(name,1)
        data.update(pair_step=2,source='checked-source',triton='3.2')
        modes=['sdpa','da15','w7']
        order=modes.copy()
        random.Random(1219).shuffle(order)
        copy=deepcopy(data)
        sub={ (r['trial'],r['mode']):r for r in copy['rows'] }
        copy.update(modes=modes,rows=[sub[t,m] for t,seq in [(-1,modes),(0,order),(1,order[::-1])]
                                     for m in seq])
        with self.assertRaises(ValueError):
            audit_sample(copy,name,ref,2)
        with TemporaryDirectory() as dst:
            root=Path(dst)
            (root/'xyz/raw').mkdir(parents=True)
            replica=root/'xyz/recheck'
            (replica/'raw').mkdir(parents=True)
            (root/'references.json').write_text(json.dumps({name:ref}))
            source=root/'xyz/raw/1_img.json'
            source.write_text(json.dumps(data))
            def save():
                (replica/'raw/1_img.json').write_text(json.dumps(copy))
                (replica/'run.log').write_text(log_for(copy))
            save()
            self.assertEqual(len(verify(root)),6)
            self.assertEqual(json.loads(source.read_text()),data)
            for row in copy['rows']:
                if row['mode']=='w7':
                    row['latent_sha256']='c'*64
            save()
            with self.assertRaisesRegex(ValueError,'w7 replication failed'):
                verify(root)

    def test_storage_receipt_integrity(self):
        from archive_index import read_storage_receipt
        with TemporaryDirectory() as dst:
            root=Path(dst)
            ids={(s,m):None for s in SAMPLES for m in MODES}
            lines=[f"CHECKED lab {s} {m} {'a'*64} {'b'*64} {'c'*64}" for s,m in ids]
            body='\n'.join(lines+['FILES lab 88 CPU_ONLY','FINISHED','EXIT=0'])
            receipt=root/'storage.log'
            receipt.write_text(body)
            self.assertEqual(len(read_storage_receipt(root,'lab',ids)),44)
            for bad in (body.replace('lab','other'), body.replace('EXIT=0','EXIT=1'),
                        body.replace(lines[1],lines[0]),body.replace(lines[0]+'\n',''),
                        body.replace('b'*64,'hello')):
                receipt.write_text(bad)
                with self.assertRaises(ValueError):
                    read_storage_receipt(root,'lab',ids)

    def test_tampered_image_and_mesh(self):
        with TemporaryDirectory() as dst:
            root=Path(dst)
            (root/'views').mkdir()
            (root/'raw').mkdir()
            cam=dict(sample=self.name, angles=[25,115,215], elevation=13, transform=[-1,1,-1],
                     extent=1.1, base_extent=1., center=[0,0,0],side=12, renders={})
            meshes = {}
            for row in self.data['rows'][:len(MODES)]:
                m=row['mode']
                path=root/'views'/f'{self.name}-{m}.png'
                img=Image.new('RGB',(36,12))
                for i in range(3):
                    img.putpixel((12*i+1,5),(70+i,100,100))
                img.save(path)
                meshes[m]=dict(sha256='b'*64, latent_sha256=row['latent_sha256'], vertices=8,
                               faces=12, repaired=False, resolution=1024)
                cam['renders'][m]=dict(png_sha256=sha(path),mesh_sha256='b'*64,empty=False)
            mpath=root/'raw'/f'{self.name}-meshes.json'
            mpath.write_text(json.dumps(meshes))
            cpath=root/'views'/f'{self.name}.json'
            cpath.write_text(json.dumps(cam))
            audit_pictures(root,self.name,self.data)
            for key, val in (('sha256','d'*64),('latent_sha256','e'*64),('faces',0),('repaired',True)):
                copy=deepcopy(meshes)
                copy['w1'][key]=val
                mpath.write_text(json.dumps(copy))
                with self.assertRaises(ValueError):
                    audit_pictures(root,self.name,self.data)
            mpath.write_text(json.dumps(meshes))
            path.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'render hash'):
                audit_pictures(root,self.name,self.data)
            cam['background']=[243,246,249]
            Image.new('RGB',(36,12),tuple(cam['background'])).save(path)
            last=cam['renders']['w9']
            last['png_sha256']=sha(path)
            cpath.write_text(json.dumps(cam))
            with self.assertRaisesRegex(ValueError,'blank frame'):
                audit_pictures(root,self.name,self.data)
            last['subpixel_misses']={str(a):.03 for a in cam['angles']}
            cpath.write_text(json.dumps(cam))
            audit_pictures(root,self.name,self.data)
            last['subpixel_misses']['25']=2.
            cpath.write_text(json.dumps(cam))
            with self.assertRaisesRegex(ValueError,'invalid subpixel'):
                audit_pictures(root,self.name,self.data)


if __name__=='__main__':
    unittest.main()
