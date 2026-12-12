// One CTA per PDDP group and head. Target sm_80 and sm_89.
// Each warp owns sixteen full query rows. Each row stays in four lanes.
// Compile with nvcc -cubin -O3 -std=c++17 -arch=sm_80 mc8x.cu
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <stdint.h>

using u32 = unsigned;
using b16 = __nv_bfloat16;
constexpr int T = 64, D = 128, GROUP = 128;
constexpr int TILE = T*D;

__device__ __forceinline__ u32 load2(const b16* p) {
    return *reinterpret_cast<const u32*>(p);
}
__device__ __forceinline__ u32 pack(float a, float b) {
    u32 v;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(v) : "f"(a), "f"(b));
    return v;
}
__device__ __forceinline__ float exp2_sm(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}
__device__ __forceinline__ float div_sm(float x, float z) {
    float out;
    asm("div.full.f32 %0, %1, %2;" : "=f"(out) : "f"(x), "f"(z));
    return out;
}
__device__ __forceinline__ u32 addr(const b16* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int swizzle(int token, int vec) {
    // One vector is 8 bf16. Consecutive 16-byte ldmatrix rows go to
    // different banks even though each dense token spans 256 bytes.
    return token*D + (vec ^ (token & 7))*8;
}
__device__ __forceinline__ void ldm_k(u32 (&x)[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];"
                 : "=r"(x[0]),"=r"(x[1]),"=r"(x[2]),"=r"(x[3]) : "r"(a));
}
__device__ __forceinline__ void ldm_v(u32 (&x)[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];"
                 : "=r"(x[0]),"=r"(x[1]),"=r"(x[2]),"=r"(x[3]) : "r"(a));
}
__device__ __forceinline__ void mma(float (&acc)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void stage(const b16* src, int stride, const int* map,
                                      b16* dst, bool active) {
    if (active) {
        const int token = threadIdx.x >> 4;
        const int vec = threadIdx.x & 15;
        #pragma unroll
        for (int i=0;i<4;++i) {
            int t = token+16*i;
            const b16* g = src+map[t]*stride+8*vec;
            u32 s = addr(dst+swizzle(t,vec));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void arrive() {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
}
__device__ __forceinline__ float row_max(float a) {
    a = fmaxf(a,__shfl_xor_sync(0xffffffff,a,2));
    return fmaxf(a,__shfl_xor_sync(0xffffffff,a,1));
}
__device__ __forceinline__ float row_sum(float a) {
    a = __fadd_rn(a,__shfl_xor_sync(0xffffffff,a,2));
    return __fadd_rn(a,__shfl_xor_sync(0xffffffff,a,1));
}

extern "C" __global__ __launch_bounds__(256)
void mc8x_128(const b16* __restrict__ q, const b16* __restrict__ k, const b16* __restrict__ v,
              const int64_t* __restrict__ perm, const int* __restrict__ ind,
              const b16* __restrict__ residual, b16* __restrict__ output,
              int n,int top,int heads,int sq,int sk,int sv,int srh,int srn,float scale) {
    extern __shared__ __align__(16) unsigned char arena[];
    b16* sm = reinterpret_cast<b16*>(arena);
    const int group=blockIdx.x, h=blockIdx.y;
    const int lane=threadIdx.x & 31, warp=threadIdx.x >> 5;
    const int row=group*GROUP + warp*16 + (lane>>2);
    const int x=2*(lane&3);
    const int* ids=ind+(h*gridDim.x+group)*top;
    k += h*D;
    v += h*D;
    q += h*D;
    perm += h*n;
    stage(k,sk,ids,sm,true);
    stage(v,sv,ids,sm+TILE,true);
    int src[2] = {row<n ? int(perm[row]) : 0,row+8<n ? int(perm[row+8]) : 0};
    u32 qa[8][4];
    #pragma unroll
    for (int a=0;a<8;++a) {
        #pragma unroll
        for (int r=0;r<2;++r) {
            const b16* p=q+src[r]*sq+a*16+x;
            qa[a][r] = load2(p);
            qa[a][r+2] = load2(p+8);
        }
    }
    float result[16][4]={};
    float denom[2]={}, maxp[2]={-CUDART_INF_F,-CUDART_INF_F};
    const float factor=__fmul_rn(scale,1.4426950408889634f);
    #pragma unroll 1
    for (int base=0;base<top;base+=T) {
        int cur=(base/T)&1;
        b16* here=sm+2*TILE*cur;
        b16* next=sm+2*TILE*(1-cur);
        const int* future=ids+base+T;
        const bool more=base+T<top;
        arrive();
        stage(k,sk,future,next,more);
        float score[8][4]={};
        #pragma unroll
        for (int i=0;i<8;++i) {
            #pragma unroll
            for (int j=0;j<4;++j) {
                u32 kb[4];
                const int token=j*16+(lane&7)+(lane>>4)*8;
                const int vec=2*i+((lane>>3)&1);
                ldm_k(kb,addr(here+swizzle(token,vec)));
                mma(score[2*j],qa[i],kb[0],kb[1]);
                mma(score[2*j+1],qa[i],kb[2],kb[3]);
            }
        }
        u32 prob[4][4];
        #pragma unroll
        for (int r=0;r<2;++r) {
            int z=2*r;
            float hi=maxp[r];
            #pragma unroll
            for (int j=0;j<8;++j) {
                hi=fmaxf(hi,__fmul_rn(score[j][z],factor));
                hi=fmaxf(hi,__fmul_rn(score[j][z+1],factor));
            }
            hi=row_max(hi);
            float alpha=exp2_sm(maxp[r]-hi);
            maxp[r]=hi;
            // Preserve the four-warp reference tree, including local summand
            // order. BF16 products and FP32 normalization have distinct inputs.
            float parts[4];
            #pragma unroll
            for (int j=0;j<4;++j) {
                float a=exp2_sm(__fmaf_rn(score[j][z],factor,-hi));
                float b=exp2_sm(__fmaf_rn(score[j][z+1],factor,-hi));
                float c=exp2_sm(__fmaf_rn(score[j+4][z],factor,-hi));
                float d=exp2_sm(__fmaf_rn(score[j+4][z+1],factor,-hi));
                prob[j>>1][2*(j&1)+r]=pack(a,b);
                prob[(j>>1)+2][2*(j&1)+r]=pack(c,d);
                parts[j]=row_sum(__fadd_rn(__fadd_rn(__fadd_rn(a,b),c),d));
            }
            float sum=__fadd_rn(__fadd_rn(parts[0],parts[2]),__fadd_rn(parts[1],parts[3]));
            denom[r]=__fmaf_rn(denom[r],alpha,sum);
            #pragma unroll
            for (int j=0;j<16;++j) {
                result[j][z]=__fmul_rn(result[j][z],alpha);
                result[j][z+1]=__fmul_rn(result[j][z+1],alpha);
            }
        }
        arrive();
        stage(v,sv,future,next+TILE,more);
        #pragma unroll
        for (int i=0;i<4;++i) {
            #pragma unroll
            for (int j=0;j<8;++j) {
                u32 vb[4];
                const int token=i*16+(lane&15);
                const int vec=2*j+(lane>>4);
                ldm_v(vb,addr(here+TILE+swizzle(token,vec)));
                mma(result[2*j],prob[i],vb[0],vb[1]);
                mma(result[2*j+1],prob[i],vb[2],vb[3]);
            }
        }
    }
    #pragma unroll
    for (int r=0;r<2;++r) {
        const int jrow=row+8*r;
        if (jrow<n) {
            const b16* delta=residual+h*srh+jrow*srn+x;
            b16* out=output+src[r]*(heads*D)+h*D+x;
            #pragma unroll
            for (int j=0;j<16;++j) {
                u32 y=pack(div_sm(result[j][2*r],denom[r]),div_sm(result[j][2*r+1],denom[r]));
                auto pair=*reinterpret_cast<const __nv_bfloat162*>(&y);
                auto correction=*reinterpret_cast<const __nv_bfloat162*>(delta+8*j);
                *reinterpret_cast<__nv_bfloat162*>(out+8*j)=__hadd2(pair,correction);
            }
        }
    }
}
