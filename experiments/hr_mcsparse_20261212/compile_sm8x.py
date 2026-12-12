"""Offline SM80/89 code generation and resource inspection with Triton 3.2.

Use CUDA_VISIBLE_DEVICES="" and an explicit target. This does not execute
kernels, predict time from registers or assert hardware compatibility.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import triton
from triton.compiler import ASTSource
from triton.backends.compiler import AttrsDescriptor, GPUTarget
from sm8x import _reuse


def compile_one(sm,bq,warps,stages):
    sig = dict(Q='*bf16',K='*bf16',V='*bf16',Perm='*i64',Ind='*i32',R='*bf16',Y='*bf16',
               n='i32',top='i32',scale='fp32')
    constants = dict(SQ=1536,SK=1536,SV=4608,SRH=-1,SRN=128,
                     H=12,D=128,BQ=bq,BK=64,HEAD_MAJOR=True,ORDERED=(bq==128),CALIBRATE=False)
    attrs = AttrsDescriptor.from_hints({i:16 for i in (0,1,2,3,4,5,6,8)})
    source = ASTSource(_reuse,signature=sig,constants=constants,attrs=attrs)
    c = triton.compile(source,target=GPUTarget('cuda',sm,32),
                       options=dict(num_warps=warps,num_stages=stages))
    ptx = c.asm['ptx']
    cubin = c.asm['cubin']
    assert f'.target sm_{sm}' in ptx
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/'attention.cubin'
        file.write_bytes(cubin)
        stats = subprocess.check_output(['cuobjdump','--dump-resource-usage',str(file)],text=True)
    resources = {k:int(v) for k,v in re.findall(r'(REG|LOCAL|STACK|SHARED):\s*(\d+)',stats)}
    return dict(sm=sm,bq=bq,warps=warps,stages=stages,shared=c.metadata.shared,
                mma_ptx=ptx.count('mma.sync'),async_ptx=ptx.count('cp.async.'),
                resources=resources,bytes=len(cubin),sha256=hashlib.sha256(cubin).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--sm',nargs='+',type=int,default=[80,89])
    a = p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    rows = []
    for sm,bq,warps,stages in itertools.product(a.sm,(64,128,32),(4,8,2),(1,2,3,4)):
        if (bq==128 and warps==2) or (bq==32 and warps==8):
            continue
        data = compile_one(sm,bq,warps,stages)
        rows.append(data)
        print('CUBIN',sm,bq,warps,stages,data['shared'],data['resources'],flush=True)
        a.dest.write_text(json.dumps(dict(triton=triton.__version__,rows=rows),indent=2)+'\n')
    assert all(r['mma_ptx']>0 and r['bytes']>0 for r in rows)
    print('OFFLINE_OK',len(rows),flush=True)


if __name__=='__main__':
    main()
