#include <cstdint>
#include <cstdio>
#include "mma.cuh"
__global__ void probe(int kind,float *out){
    uint32_t a[4],b[2];
    unsigned word=kind==1 ? 0x01010101u : 0x38383838u;
    for(auto &x:a)x=word;
    for(auto &x:b)x=word;
    float f[4]={}; int i[4]={};
    if(kind==1) mma::mma_sync_m16n8k32_row_col_s8s8s32(i,a,b);
    else mma::mma_sync_m16n8k32_row_col_f8f8f32(f,a,b);
    out[threadIdx.x]=kind==1?i[0]:f[0];
}
int main(int argc,char**argv){
    int kind=atoi(argv[1]); float *p,host[32];
    auto err=cudaMalloc(&p,sizeof(host));
    if(err==cudaSuccess){probe<<<1,32>>>(kind,p);err=cudaDeviceSynchronize();}
    if(err==cudaSuccess)err=cudaMemcpy(host,p,sizeof(host),cudaMemcpyDeviceToHost);
    if(err!=cudaSuccess){printf("CUDA %d %s\n",(int)err,cudaGetErrorString(err));return 1;}
    printf("value %g expected 32\n",host[0]);
    for(float x:host)if(x!=32)return 2;
    return 0;
}
