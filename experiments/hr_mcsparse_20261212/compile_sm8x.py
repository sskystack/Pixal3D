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
from sm8x import _reuse, _token_probs_loop


def compile_one(sm,bq,warps,stages):
    sig = dict(Q='*bf16',K='*bf16',V='*bf16',Perm='*i64',Ind='*i32',R='*bf16',Y='*bf16',
               n='i32',top='i32',scale='fp32')
    constants = dict(SQ=1536,SK=1536,SV=4608,SRH=-1,SRN=128,
                     H=12,D=128,BQ=bq,BK=64,HEAD_MAJOR=True,ORDERED=(bq==128),CALIBRATE=False)
    attrs = AttrsDescriptor.from_hints({i:16 for i in (0,1,2,3,4,5,6,8)})
    source = ASTSource(_reuse,signature=sig,constants=constants,attrs=attrs)
    c = triton.compile(source,target=GPUTarget('cuda',sm,32),
                       options=dict(num_warps=warps,num_stages=stages))
    return inspect(sm,c,bq=bq,warps=warps,stages=stages)


def compile_score(sm,bk,stages,pack):
    sig=dict(Q='*bf16',K='*bf16',LSE='*fp32',Out='*bf16',n='i32',scale='fp32')
    constants=dict(SKH=-1 if pack else 128,SKN=128 if pack else 1536,D=128,
                   BQ=128,BK=bk,SPLITS=4)
    attrs=AttrsDescriptor.from_hints({i:16 for i in (0,1,2,3)})
    source=ASTSource(_token_probs_loop,signature=sig,constants=constants,attrs=attrs)
    c=triton.compile(source,target=GPUTarget('cuda',sm,32),
                     options=dict(num_warps=4,num_stages=stages))
    return inspect(sm,c,bk=bk,pack=pack,warps=4,stages=stages)


def inspect(sm,c,**launch):
    ptx = c.asm['ptx']
    cubin = c.asm['cubin']
    assert f'.target sm_{sm}' in ptx
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/'attention.cubin'
        file.write_bytes(cubin)
        stats = subprocess.check_output(['cuobjdump','--dump-resource-usage',str(file)],text=True)
    resources = {k:int(v) for k,v in re.findall(r'(REG|LOCAL|STACK|SHARED):\s*(\d+)',stats)}
    return dict(sm=sm,**launch,shared=c.metadata.shared,
                mma_ptx=ptx.count('mma.sync'),async_ptx=ptx.count('cp.async.'),
                resources=resources,bytes=len(cubin),sha256=hashlib.sha256(cubin).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--sm',nargs='+',type=int,default=[80,89])
    p.add_argument('--scores',action='store_true')
    a = p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    rows = []
    if a.scores:
        fn,configs=compile_score,itertools.product(a.sm,(64,32),(1,2,3,4),(False,True))
    else:
        fn=compile_one
        configs=(opt for opt in itertools.product(a.sm,(64,128,32),(4,8,2),(1,2,3,4))
                 if opt[1:3] not in ((128,2),(32,8)))
    for config in configs:
        data = fn(*config)
        rows.append(data)
        print('CUBIN',*config,data['shared'],data['resources'],flush=True)
        a.dest.write_text(json.dumps(dict(triton=triton.__version__,rows=rows),indent=2)+'\n')
    assert all(r['mma_ptx']>0 and r['bytes']>0 for r in rows)
    print('OFFLINE_OK',len(rows),flush=True)


if __name__=='__main__':
    main()
