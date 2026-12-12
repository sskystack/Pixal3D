"""Compile the optional native attention kernel and launch on the PyTorch stream.

Only nvcc and the CUDA driver are required. No PyTorch C++ ABI dependence.
Compilation happens once per process and architecture, outside steady state.
"""
import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

SOURCE = Path(__file__).with_name('mc8x.cu')
U, I, P, F = ct.c_uint, ct.c_int, ct.c_void_p, ct.c_float
DYNAMIC_SHARED = 65536


def build(sm):
    if sm not in (80,89):
        raise ValueError(sm)
    nvcc = shutil.which('nvcc')
    if not nvcc:
        raise RuntimeError('The optional CUDA backend requires nvcc on PATH')
    with tempfile.TemporaryDirectory(prefix='mc8x-') as tmp:
        out = Path(tmp)/'attention.cubin'
        args = [nvcc,'--cubin','-O3','-std=c++17',f'-arch=sm_{sm}',
                '--ptxas-options=-v','-o',str(out),str(SOURCE)]
        status = subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if status.returncode:
            raise RuntimeError(status.stdout)
        return out.read_bytes(),status.stdout


def checked(rc):
    if rc!=0:
        raise RuntimeError(f'CUDA Driver API returned {rc}')


class Kernel:
    def __init__(self,device):
        major,minor = torch.cuda.get_device_capability(device)
        cubin,self.report = build(10*major+minor)
        self.digest = hashlib.sha256(cubin).hexdigest()
        driver = ct.CDLL('libcuda.so.1')
        driver.cuModuleLoadData.argtypes = [ct.POINTER(P),P]
        driver.cuModuleGetFunction.argtypes = [ct.POINTER(P),P,ct.c_char_p]
        driver.cuFuncSetAttribute.argtypes = [P,I,I]
        driver.cuLaunchKernel.argtypes = [P,U,U,U,U,U,U,U,P,ct.POINTER(P),P]
        self.module,self.function = P(),P()
        self.launch = driver.cuLaunchKernel
        with torch.cuda.device(device):
            # cuModuleLoadData needs the same current primary context as the tensors.
            torch.cuda.current_stream(device)
            checked(driver.cuModuleLoadData(ct.byref(self.module),cubin))
            checked(driver.cuModuleGetFunction(ct.byref(self.function),self.module,b'mc8x_128'))
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES.
            checked(driver.cuFuncSetAttribute(self.function,8,DYNAMIC_SHARED))

    def __call__(self,q,k,v,perm,idx,res,out):
        n,h,d = q.shape
        if perm.dtype!=torch.int64 or d!=128 or idx.shape[-1]%64:
            raise ValueError('CUDA path expects int64 permutation, D128, whole KV tiles')
        if any(t.data_ptr()%16 for t in (q,k,v,res,out)):
            raise ValueError('Unaligned vector access')
        if any(t.stride(0)%8 for t in (q,k,v)) or res.stride(1)%2 or res.stride(2)%2:
            raise ValueError('Unsupported vector stride')
        stream = torch.cuda.current_stream(q.device)
        args = [P(x.data_ptr()) for x in (q,k,v,perm,idx,res,out)]
        args += [I(x) for x in (n,idx.shape[-1],h,q.stride(0),k.stride(0),v.stride(0),
                                res.stride(1),res.stride(2))]
        args.append(F(d**-.5))
        argv = (P*len(args))(*(ct.addressof(x) for x in args))
        checked(self.launch(self.function,(n+127)//128,h,1,256,1,1,DYNAMIC_SHARED,
                            stream.cuda_stream,argv,None))


@lru_cache(maxsize=None)
def get_kernel(device):
    return Kernel(device)


if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]:
        code,report = build(int(arg))
        print(arg,hashlib.sha256(code).hexdigest(),len(code))
        print(report)
