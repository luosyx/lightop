// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Build with scripts/build_gfx936_mono.sh. LIGHTOP_DSV41_C7 selects
// seven expert replicas and per-band completion. Default to three (m21).
// DeepSeek V4.1 Flash, gfx936. Scratch and peer tables are stream-private.
// Admission follows the HCU TP8 team's ticket scheme. Only concurrently
// resident blocks take part in the grid barriers, including on graph replay.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp8.h>
#include <stdint.h>
#include <cstring>

namespace lightop::dsv41::ep8 {
using BF = hip_bfloat16;
using u64 = unsigned long long;
constexpr int D = 5120, H = 2304, R = 8, M = 24, K = 6, Heads = 64;
constexpr int T = 256, Blocks = 320, Tokens = R*M, Jobs = Tokens*K;
#define DEV __device__ __forceinline__
struct Args {
    uint64_t p[64];
    template<class A> DEV A *ptr(int i) const { return reinterpret_cast<A *>(p[i]); }
    DEV int n(int i) const { return static_cast<int>(p[i]); }
    DEV float f(int i) const { return __uint_as_float(n(i)); }
};
struct GridState { unsigned arrived, admitted, done, phase; };
struct Ticket { unsigned id, count; };
struct Team {
    int block, blocks, tid, lane, wave, waves, id, size;
    GridState *s;
    unsigned *phase;
    DEV bool join(GridState *g, Ticket *b) {
        s = g; phase=&g->phase;
        if (!threadIdx.x) {
            b->id = __hip_atomic_fetch_add(&s->arrived, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (!b->id) {
                u64 t0 = __builtin_amdgcn_s_memrealtime();
                unsigned n;
                do {
                    n = __hip_atomic_load(&s->arrived, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                } while (n < gridDim.x && __builtin_amdgcn_s_memrealtime()-t0 < 1500ull);
                s->phase = 0;
                __hip_atomic_store(&s->admitted, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
            do {
                b->count = __hip_atomic_load(&s->admitted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            } while (!b->count);
        }
        __syncthreads();
        block = b->id; blocks = b->count;
        tid = threadIdx.x; lane = tid % 64; id = block*T + tid;
        size = blocks*T; wave = id / 64; waves = size / 64;
        return block < blocks;
    }
    DEV void sync() const {
        __threadfence();
        __syncthreads();
        if (!tid) {
            unsigned i = __hip_atomic_fetch_add(phase, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            unsigned end = i-i%blocks+blocks;
            while (__hip_atomic_load(phase, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < end) {}
        }
        __syncthreads();
    }
    DEV void finish() const {
        __syncthreads();
        if (!tid && __hip_atomic_fetch_add(&s->done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)+1 == gridDim.x) {
            s->arrived = s->admitted = s->done = 0;
        }
    }
};
template<class A> DEV A sum(A x) {
    #pragma unroll
    for (int i = 32; i; i >>= 1) x += __shfl_xor(x,i);
    return x;
}
DEV float peak(float x) {
    #pragma unroll
    for (int i=32; i; i>>=1) x=fmaxf(x,__shfl_xor(x,i));
    return x;
}
// Both operands are aligned device allocations. Explicit address
// space lets the compiler track outstanding vector reads precisely.
template<class V, class A>
DEV V load_global(const A *p) {
    using Global = unsigned __attribute__((ext_vector_type(4),address_space(1)));
    static_assert(sizeof(V)==16);
    auto x=*((const Global *)p);
    V ret;
    __builtin_memcpy(&ret,&x,sizeof(V));
    return ret;
}
using Acc4 = int __attribute__((ext_vector_type(4)));
// The gfx936 I8 matrix instruction consumes four K slices per wave.
// A lanes are output channels, B lanes are tokens. Its four accumulator
// elements belong to tokens (lane >> 4) + 4*i in the current 16-row tile.
template<int W, int N, int InPitch, int SPitch, int Group, int OutPitch=N, bool Packed=false>
DEV void block_mm(Team t,int rows,const int8_t *x,const float *xs,
                  const int8_t *w,const float *ws,BF *out) {
    int col=t.lane%16, s=t.lane/16;
    for(int v=t.wave; v<((rows+15)/16)*(N/16); v+=t.waves) {
        int c=(v%(N/16))*16+col, g=c/Group, r0=(v/(N/16))*16;
        const int8_t *a=Packed?w+(c/16)*16*W+(s*16+col)*16:w+c*W;
        const int8_t *b=x+min(rows-1,r0+col)*InPitch+g*W;
        Acc4 d{};
        constexpr int Unroll=Packed?10:4;
        #pragma unroll Unroll
        for(int k=0;k<W;k+=64) {
            int off=k+s*16;
            long2 u=*reinterpret_cast<const long2*>(a+(Packed?k*16:off));
            long2 y=*reinterpret_cast<const long2*>(b+off);
            d=__builtin_amdgcn_mmac_i32_16x16x32i8(u.x,y.x,d);
            d=__builtin_amdgcn_mmac_i32_16x16x32i8(u.y,y.y,d);
        }
        #pragma unroll
        for(int i=0;i<4;i++) {
            int r=r0+s+4*i;
            if(r<rows) out[r*OutPitch+c]=BF(d[i]*xs[r*SPitch+g]*ws[c]);
        }
    }
}
// These wave-uniform bases stay in SGPRs. Channel and row offsets
// are within the same allocation, bounded by the matrix dimensions.
DEV long2 buf_vec(const int8_t *ptr,int offset,int bytes) {
    Acc4 r{};
    u64 addr=reinterpret_cast<u64>(ptr);
    r[0]=int(addr); r[1]=int(addr>>32);
    r[2]=bytes; r[3]=0x00020000;
    Acc4 reg=__builtin_amdgcn_buffer_load_dwordx4(r,0,offset,false,false);
    long2 val;
    __builtin_memcpy(&val,&reg,sizeof(val));
    return val;
}
template<int W, int N, int InPitch, int SPitch, int Group, int OutPitch=N>
// WoA and shared up optionally store [N/16, W/64, 4, 16, 16].
// A wave reads four 256-byte slices, one per K subgroup. Keep the
// original [N,W] addressing for other projections and existing clients.
DEV void single_mm(Team t,int rows,const int8_t *x,const float *xs,
                  const int8_t *w,const float *ws,BF *out,bool panel) {
    int col=t.lane%16, s=t.lane/16;
    for(int v=t.wave; v<((rows+15)/16)*(N/16); v+=t.waves) {
        int c=(v%(N/16))*16+col, g=c/Group, r0=(v/(N/16))*16;
        Acc4 d{};
        // Keep four input pairs in flight while reducing the previous group.
        constexpr int S=4;
        static_assert(W%(64*S)==0);
        long2 u[S], y[S];
        int xoff=min(rows-1,r0+col)*InPitch+g*W+s*16;
        int woff=panel ? (c/16)*(16*W)+(s*16+col)*16 : c*W+s*16;
        #pragma unroll
        for(int j=0;j<S;j++) {
            u[j]=buf_vec(w,woff+j*64*(panel?16:1),N*W);
            y[j]=buf_vec(x,xoff+j*64,rows*InPitch);
        }
        #pragma unroll 1
        for(int k=64*S;k<W;k+=64*S) {
            long2 next[S], row[S];
            #pragma unroll
            for(int j=0;j<S;j++) {
                next[j]=buf_vec(w,woff+(k+j*64)*(panel?16:1),N*W);
                row[j]=buf_vec(x,xoff+k+j*64,rows*InPitch);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int j=0;j<S;j++) {
                d=__builtin_amdgcn_mmac_i32_16x16x32i8(u[j].x,y[j].x,d);
                d=__builtin_amdgcn_mmac_i32_16x16x32i8(u[j].y,y[j].y,d);
                u[j]=next[j]; y[j]=row[j];
            }
        }
        #pragma unroll
        for(int j=0;j<S;j++) {
            d=__builtin_amdgcn_mmac_i32_16x16x32i8(u[j].x,y[j].x,d);
            d=__builtin_amdgcn_mmac_i32_16x16x32i8(u[j].y,y[j].y,d);
        }
        #pragma unroll
        for(int i=0;i<4;i++) {
            int r=r0+s+4*i;
            if(r<rows) out[r*OutPitch+c]=BF(d[i]*xs[r*SPitch+g]*ws[c]);
        }
    }
}
template<int W, int N, int InPitch, int SPitch, int Group, int OutPitch=N>
DEV void paired_mm(Team t,int rows,const int8_t *x,const float *xs,
                  const int8_t *w,const float *ws,BF *out,bool panel=false) {
    static_assert(M<=32, "K2 uses at most two panels");
    // Two token panels share the same channel tile. Keep a separate
    // exact I32 accumulator per panel and mask rows before scale loads.
    if(rows<=16) {
        single_mm<W,N,InPitch,SPitch,Group,OutPitch>(t,rows,x,xs,w,ws,out,panel);
        return;
    }
    const int col=t.lane%16, s=t.lane/16;
    for(int v=t.wave; v<N/16; v+=t.waves) {
        int c=v*16+col, g=c/Group;
        const int8_t *a=panel ? w+v*(16*W)+(s*16+col)*16 : w+c*W+s*16;
        const int8_t *x0=x+col*InPitch+g*W;
        const int8_t *x1=x+min(rows-1,16+col)*InPitch+g*W;
        Acc4 d0{},d1{};
        #pragma unroll 4
        for(int k=0;k<W;k+=64) {
            int off=k+s*16;
            long2 u=*reinterpret_cast<const long2*>(a+k*(panel?16:1));
            long2 y=*reinterpret_cast<const long2*>(x0+off);
            long2 z=*reinterpret_cast<const long2*>(x1+off);
            d0=__builtin_amdgcn_mmac_i32_16x16x32i8(u.x,y.x,d0);
            d1=__builtin_amdgcn_mmac_i32_16x16x32i8(u.x,z.x,d1);
            d0=__builtin_amdgcn_mmac_i32_16x16x32i8(u.y,y.y,d0);
            d1=__builtin_amdgcn_mmac_i32_16x16x32i8(u.y,z.y,d1);
        }
        #pragma unroll
        for(int j=0;j<4;j++) {
            int r=s+4*j;
            out[r*OutPitch+c]=BF(d0[j]*xs[r*SPitch+g]*ws[c]);
            if(r+16<rows) out[(r+16)*OutPitch+c]=BF(d1[j]*xs[(r+16)*SPitch+g]*ws[c]);
        }
    }
}
// Reuse the normalization staging area across disjoint block phases.
// Both producer and consumer meet a block barrier before leaving a phase.
DEV Acc4 *block_scratch() {
    __shared__ Acc4 storage[D * sizeof(BF) / sizeof(Acc4)];
    return storage;
}

template<int W,int Unroll=1> DEV void quant(const BF *v,int8_t *q,float *scale,int lane) {
    float a = 1.e-8f;
    #pragma unroll Unroll
    for(int j=lane;j<W;j+=64) a=fmaxf(a,fabsf(float(v[j])));
    a=peak(a);
    if(!lane) *scale=a*(1.f/127.f);
    float r=127.f/a;
    #pragma unroll Unroll
    for(int j=lane;j<W;j+=64)
        q[j]=(int8_t)fminf(127.f,fmaxf(-127.f,nearbyintf(float(v[j])*r)));
}

DEV float silu_mul(float g, float u, float lim) {
    g=fminf(g,lim); u=fmaxf(-lim,fminf(lim,u));
    return g/(1.f+expf(-g))*u;
}
// Use one workgroup to quantize a row. Keep the BF16 rounding before
// the max, and combine the four wave maxima locally in LDS.
template<int W, bool Normalize=false, bool Activate=false, bool PackNorm=false, bool Publish=false>
DEV void row_quant(Team t,const BF *x,int8_t *q,float *scale,const BF *w=nullptr,BF *out=nullptr,float limit=0.f) {
    static_assert(W%T==0);
    __shared__ float maxima[T/64];
    __shared__ float inv;
    if constexpr(Normalize) {
        // Preserve the lane order in the normalized result. Cooperatively
        // stage the 80 terms in LDS, then perform the original XOR tree.
        // Pack four values belonging to the same RMS accumulator.
        // The LDS read order matches the scalar XOR reduction exactly.
        using Pack = unsigned short __attribute__((ext_vector_type(4)));
        static_assert(W<=D);
        Pack *staged=reinterpret_cast<Pack*>(block_scratch());
        #pragma unroll
        for(int i=t.tid;i<W/4;i+=T) {
            Pack p;
            #pragma unroll
            for(int j=0;j<4;j++) p[j]=x[(i/64)*256+t.lane+j*64].data;
            staged[i]=p;
        }
        __syncthreads();
        if(t.tid<64) {
            float sq=0;
            #pragma unroll 5
            for(int i=t.lane;i<W/4;i+=64) {
                Pack p=staged[i];
                #pragma unroll
                for(int j=0;j<4;j++) {
                    float v=__uint_as_float(unsigned(p[j])<<16);
                    sq+=v*v;
                }
            }
            float z=rsqrtf(sum(sq)/W+1.e-20f);
            if(!t.tid) inv=z;
        }
        __syncthreads();
    }
    if constexpr(PackNorm && W==D && Normalize) {
        using BF4 = unsigned short __attribute__((ext_vector_type(4)));
        using I4 = signed char __attribute__((ext_vector_type(4)));
        BF4 tmp[D/(4*T)];
        float a=1.e-8f;
        #pragma unroll
        for(int j=0;j<D/(4*T);j++) {
            int pos=t.tid+j*T;
            BF4 v=reinterpret_cast<const BF4*>(x)[pos];
            BF4 b=reinterpret_cast<const BF4*>(w)[pos];
            #pragma unroll
            for(int k=0;k<4;k++) {
                float f=__uint_as_float(unsigned(v[k])<<16);
                float weight=__uint_as_float(unsigned(b[k])<<16);
                BF val=BF(f*inv*weight);
                v[k]=val.data;
                a=fmaxf(a,fabsf(float(val)));
            }
            tmp[j]=v;
            reinterpret_cast<BF4*>(out)[pos]=v;
        }
        a=peak(a);
        if(!t.lane) maxima[t.tid/64]=a;
        __syncthreads();
        a=fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));
        if(!t.tid) *scale=a*(1.f/127.f);
        float r=127.f/a;
        #pragma unroll
        for(int j=0;j<D/(4*T);j++) {
            I4 vals;
            #pragma unroll
            for(int k=0;k<4;k++) {
                float v=__uint_as_float(unsigned(tmp[j][k])<<16);
                vals[k]=(int8_t)fminf(127.f,fmaxf(-127.f,nearbyintf(v*r)));
            }
            reinterpret_cast<I4*>(q)[t.tid+j*T]=vals;
        }
    } else {
        BF tmp[W/T];
        float a=1.e-8f;
        #pragma unroll
        for(int j=0;j<W/T;j++) {
            int pos=t.tid+j*T;
            BF v=x[pos];
            if constexpr(Activate)
                v=BF(silu_mul(float(v),float(x[W+pos]),limit));
            if constexpr(Normalize) {
                v=BF(float(v)*inv*float(w[pos]));
                out[pos]=v;
            }
            tmp[j]=v;
            a=fmaxf(a,fabsf(float(v)));
        }
        a=peak(a);
        if(!t.lane) maxima[t.tid/64]=a;
        __syncthreads();
        a=fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));
        if(!t.tid) *scale=a*(1.f/127.f);
        float r=127.f/a;
        #pragma unroll
        for(int j=0;j<W/T;j++)
            q[t.tid+j*T]=(int8_t)fminf(127.f,fmaxf(-127.f,nearbyintf(float(tmp[j])*r)));
    }
    // Order every producer lane before the CTA leader updates the counter.
    if constexpr(Publish) __threadfence();
    __syncthreads();
}


// The sender owns inputs and output slots. Each (source,row,topk slot)
// belongs to exactly one receiver, including repeated destination ranks.
struct alignas(256) Mailbox {
    unsigned epoch,ready[R];
    int rows, role;
    int experts[M][K];
    float scales[M];
    alignas(128) int8_t x[M][D];
    alignas(128) BF out[M][K][D];
    // One source owns each input slot. Never overwrite live combine data.
    static constexpr int Pushed=12;
    struct Inbox {
        int rows, role;
        int experts[M][K];
        float scales[M];
        alignas(128) int8_t x[Pushed][D];
    };
    Inbox rx[R];
#if defined(LIGHTOP_DSV41_C7)
    // One single-writer receipt per (band, source). Epoch is the dispatch
    // epoch. The next dispatch cannot complete before all receivers finish.
    static constexpr int Bands=2;
    alignas(128) unsigned receipt[Bands][R];
#endif
};
static_assert(sizeof(Mailbox) <= (2u<<20));
struct Route { int source, row, slot, local; };
#if defined(LIGHTOP_DSV41_C7)
constexpr int Copies=7;
// Each pass pairs disjoint ranks. A physical expert can be moved at
// most once; use distinct top experts for all passes out of one rank.
// First three XOR dimensions as in the three-replica layout.
DEV int mask_for(int i){return i<3?1<<i:i==3?3:i+1;}
static_assert(Copies>=1 && Copies<=R-1);
#else
constexpr int Copies=3;
// Each pass pairs disjoint ranks. A physical expert can be moved at
// most once; use distinct top experts for all passes out of one rank.
DEV int mask_for(int i){return (i==3?3:1<<i);}
#endif
struct Exchange {
    unsigned count;
    int failed;
    Route work[Jobs];
    unsigned counts[48+Copies],tile_count,tiles[Jobs];
    int task_ids[48+Copies][Jobs];
    unsigned hist[384], candidate_count;
    float act_scale[Tokens],hidden_scale[Jobs];
    alignas(128) int8_t act[Tokens][D],hidden[Jobs][H];
    alignas(128) BF tmp[Jobs][H];
    // Private to one stream. Clear before the existing dispatch rendezvous.
    // At most 48 partial tiles plus one full tile per 16 jobs.
    static constexpr int MaxTiles=48+Copies+Jobs/16;
    static_assert(3*MaxTiles<=Jobs);
    // Use the unreachable tail of tiles[] to keep the existing scratch ABI.
    static_assert(4*MaxTiles+4<=Jobs);
    DEV unsigned *tile_phase() { return tiles+2*MaxTiles+4; }
    DEV unsigned *up_ready() { return tiles+Jobs-MaxTiles; }
};
struct Peers {
    Mailbox **p;
    int rank;
    Exchange *e;
    // Block 0 completes the peer handshake. Other blocks may run local
    // work until the caller's grid sync, but may not read peer inputs yet.
    DEV void exchange(Team t) const {
        __threadfence_system();
        t.sync();
        Mailbox *local=p[rank];
        if (!t.block) {
            if (!t.tid) ++local->epoch;
            __syncthreads();
            if (t.tid<R) {
                unsigned epoch=local->epoch;
                __hip_atomic_store(&p[t.tid]->ready[rank],epoch,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
                u64 start=__builtin_amdgcn_s_memrealtime();
                while(int(__hip_atomic_load(&local->ready[t.tid],__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)-epoch)<0) {
                    if (__builtin_amdgcn_s_memrealtime()-start>300000000ull) {
                        atomicExch(&e->failed,1);
                        break;
                    }
                }
            }
        }
    }
    DEV void meet(Team t) const {
        exchange(t);
        t.sync();
    }
};
struct Routed {
    const int8_t *up, *down;
    const float *us, *ds;
    int ne, k;
    float limit;
    const int *plan;
    const int8_t *up_extra, *down_extra;
    const float *us_extra, *ds_extra;
};
// Decode signed HIPC nibbles in registers; DAS has already divided the
// channel scale by sixteen. Each lane loads one packed 16-element K slice.
DEV long expand8(unsigned v) {
    return long((uint64_t(v & 0xf0f0f0f0u)) | (uint64_t((v<<4) & 0xf0f0f0f0u)<<32));
}
// Up readiness is local to a tile team. Each row producer releases its completed row
// to its tile and each Down wave acquires just its own tile. All CTAs finish
// their own row tasks before polling, including with single-CTA admission.
DEV bool wait_panel(Exchange *e,unsigned *flag,unsigned seen,unsigned need) {
    if(__builtin_expect(seen>=need,1)) return true;
    u64 start=__builtin_amdgcn_s_memrealtime();
    do {
        __builtin_amdgcn_s_sleep(1);
        if(__builtin_amdgcn_s_memrealtime()-start>300000000ull) {
            atomicExch(&e->failed,1);
            return false;
        }
    } while(__hip_atomic_load(flag,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT)<need);
    return true;
}
// Vectorize two adjacent packed output channels at a time. A 16-byte
// read covers both channels and both accumulators use the same input.
#if defined(LIGHTOP_DSV41_C7)
template<bool Up,int Bands=1>
DEV void grouped_experts(Team t,Peers group,Routed w,int begin,int tiles,int band=0) {
    constexpr int N=Up?H:D, W=Up?D:H, Stride=Up?2*H:D;
    Exchange *e=group.e;
    int lane=t.lane, col=lane&15, sub=lane/16;
    static_assert(N%(32*Bands)==0);
    constexpr int span=N/(32*Bands);
    // A wave owns 32 consecutive channels. Every band visits every
    // tile, including the final incomplete expert row.
    for(int job=t.wave;job<tiles*span;job+=t.waves) {
        int tile=job/span*(N/32)+band*span+job%span;
#else
template<bool Up>
DEV void grouped_experts(Team t,Peers group,Routed w,int begin,int tiles) {
    constexpr int N=Up?H:D, W=Up?D:H, Stride=Up?2*H:D;
    Exchange *e=group.e;
    int lane=t.lane, col=lane&15, sub=lane/16;
    for(int tile=t.wave;tile<tiles*(N/32);tile+=t.waves) {
#endif
        unsigned *flag=e->up_ready()+(begin+tile/(N/32));
        int base=tile%(N/32);
        int pc=2*col;
        int c=base*32+((pc&24)>>2)+((pc&6)<<2);
        unsigned code=e->tiles[(begin+tile/(N/32))];
        int ex=code>>16, start=code&65535;
        int rows=min(16,int(e->counts[ex])-start);
        const int *jobs=e->task_ids[ex]+start;
        int task=jobs[min(rows-1,col)];
        const int8_t *x;
        if constexpr(Up) {
            Route a=e->work[task];
            x=e->act[a.source*M+a.row];
        } else {
            x=e->hidden[task];
        }
        // Extra weights and scales are separate so the resident model is never copied.
        bool extra=ex>=w.ne;
        int wi=extra ? ex-w.ne:ex;
        const int8_t *matrix=Up?(extra?w.up_extra:w.up):(extra?w.down_extra:w.down);
        const float *chan=Up?(extra?w.us_extra:w.us):(extra?w.ds_extra:w.ds);
        const int8_t *mat=matrix+size_t(wi)*Stride*W/2;
        const uint4 *p=reinterpret_cast<const uint4*>(mat)+(base*4+sub)*16+col;
        Acc4 d[2]{},v[2]{};
        // Prologue and drain keep all loads within the expert row.
        unsigned seen=0;
        if constexpr(!Up) {
            seen=__hip_atomic_load(flag,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
            __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr(!Up) {
            constexpr int Early=4;
            uint4 cache[Early];
            #pragma unroll
            for(int i=0;i<Early;i++)cache[i]=load_global<uint4>(p+i*2*Stride);
            __builtin_amdgcn_sched_barrier(0);
            if(!wait_panel(e,flag,seen,rows))continue;
            #pragma unroll
            for(int i=0;i<Early;i++){
                uint4 g=cache[i];
                long2 b=load_global<long2>(x+i*64+sub*16);
            d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.x),b.x,d[0]);
            d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.z),b.x,d[1]);
            d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.y),b.y,d[0]);
            d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.w),b.y,d[1]);
            }
            #pragma unroll 4
            for(int i=Early;i<W/64;i++){
                uint4 g=load_global<uint4>(p+i*2*Stride);
                long2 b=load_global<long2>(x+i*64+sub*16);
            d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.x),b.x,d[0]);
            d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.z),b.x,d[1]);
            d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.y),b.y,d[0]);
            d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.w),b.y,d[1]);
            }
        }else{
        uint4 g=load_global<uint4>(p), u{};
        if constexpr(Up) u=load_global<uint4>(p+2*H);
        // The first Down panel is independent of the tile's activation.
        if constexpr(!Up) {
            if(!wait_panel(e,flag,seen,rows)) continue;
        }
        long2 b=load_global<long2>(x+sub*16);
        #pragma unroll 1
        for(int j=1;j<W/64;j++) {
            uint4 gn=load_global<uint4>(p+j*2*Stride), un{};
            if constexpr(Up) un=load_global<uint4>(p+j*2*Stride+2*H);
            long2 bn=load_global<long2>(x+j*64+sub*16);
            __builtin_amdgcn_sched_barrier(0);
            d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.x),b.x,d[0]);
            d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.z),b.x,d[1]);
            d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.y),b.y,d[0]);
            d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.w),b.y,d[1]);
            if constexpr(Up) {
                v[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(u.x),b.x,v[0]);
                v[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(u.z),b.x,v[1]);
                v[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(u.y),b.y,v[0]);
                v[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(u.w),b.y,v[1]);
            }
            g=gn; u=un; b=bn;
        }
        {
            d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.x),b.x,d[0]);
            d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.z),b.x,d[1]);
            d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.y),b.y,d[0]);
            d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(g.w),b.y,d[1]);
            if constexpr(Up) {
                v[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(u.x),b.x,v[0]);
                v[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(u.z),b.x,v[1]);
                v[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(u.y),b.y,v[0]);
                v[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(expand8(u.w),b.y,v[1]);
            }
        }
        }
        #pragma unroll
        for(int j=0;j<4;j++) {
            int r=sub+4*j;
            if(r>=rows) continue;
            int idx=jobs[r];
            Route a=e->work[idx];
            // A source slot has exactly one owning wave. Write adjacent
            // BF16 channels as one aligned dword, including remote outputs.
            using Duo=unsigned short __attribute__((ext_vector_type(2)));
            Duo packed;
            #pragma unroll
            for(int i=0;i<2;i++) {
                if constexpr(Up) {
                    const float *s=chan+wi*H*2+c+i;
                    float sx=e->act_scale[a.source*M+a.row];
                    float g=float(BF(d[i][j]*sx*s[0])), u=float(BF(v[i][j]*sx*s[H]));
                    packed[i]=BF(silu_mul(g,u,w.limit)).data;
                } else {
                    packed[i]=BF(d[i][j]*e->hidden_scale[idx]*chan[wi*D+c+i]).data;
                }
            }
            BF *dst;
            if constexpr(Up) dst=e->tmp[idx]+c;
            else dst=group.p[a.source]->out[a.row][a.slot]+c;
            *reinterpret_cast<Duo*>(dst)=packed;
        }
    }
}
DEV void reset_route(Team t,Peers group,Routed w,int m) {
    auto *e=group.e;
    auto *box=group.p[group.rank];
    for(int j=t.id;j<Exchange::MaxTiles;j+=t.size) {e->up_ready()[j]=0; e->tile_phase()[j]=0;}
#if defined(LIGHTOP_DSV41_C7)
    static_assert(4*Exchange::MaxTiles+4+Mailbox::Bands<=Jobs);
    if(t.id<Mailbox::Bands)e->tile_phase()[Exchange::MaxTiles+t.id]=0;
#endif
    if(t.id<48+Copies) e->counts[t.id]=0;
    if(w.plan) {
        for(int i=t.id;i<384;i+=t.size) e->hist[i]=0;
        if(!t.id) e->candidate_count=0;
    }
    if(!t.id) e->tile_count=0;
    if (!t.id) {box->rows=m; box->role=w.k+8*w.ne; e->count=0;}
}
// The peer buffers have fixed dimensions. Validate the remote header
// before reading a row and reject the whole exchange at the next sync.
template<bool Push=false>
DEV void gather_route(Team t,Peers group,Routed w) {
    auto *e=group.e;
    if(t.id<R) {
        auto *other=[&](){
            if constexpr(Push)return &group.p[group.rank]->rx[t.id];
            else return group.p[t.id];
        }();
        if (other->role!=w.k+8*w.ne || unsigned(other->rows)>M)
            atomicExch(&e->failed,1);
    }
    for(int i=t.wave;i<Tokens;i+=t.waves) {
        int src=i/M, r=i%M;
        auto *peer=[&](){
            if constexpr(Push)return &group.p[group.rank]->rx[src];
            else return group.p[src];
        }();
        if (peer->role!=w.k+8*w.ne || unsigned(peer->rows)>M || r>=peer->rows) continue;
        int phys=t.lane<w.k?peer->experts[r][t.lane]:-1;
        int ex=phys-group.rank*w.ne;
        bool mine=unsigned(ex)<unsigned(w.ne);
        if(w.plan) {
            // All ranks see identical integer counts after the existing dispatch
            // handshake. No additional cross-rank messages or floating decisions.
            if(unsigned(phys)<unsigned(w.ne*R))
                atomicAdd(&e->hist[phys],1u);
            else if(t.lane<w.k)
                atomicExch(&e->failed,1);
#if defined(LIGHTOP_DSV41_C7)
            // There is at most one pass linking this owner to us. Reject
            // invalid physical IDs before any indexed plan access.
            if(!mine && unsigned(phys)<unsigned(w.ne*R)) {
                int owner=w.ne==48?int(unsigned(phys)/48):phys>>4;
                int key=owner^group.rank;
                int pass=key==4?2:key==3?3:key-1;
                if(unsigned(pass)<Copies && w.plan[R*pass+owner]==phys) {
                    ex=w.ne+pass;mine=true;
                }
#else
            #pragma unroll
            for(int j=0;j<Copies;j++) {
                if(phys==w.plan[j*R+(group.rank^mask_for(j))] && phys>=0) {
                    ex=w.ne+j;mine=true;
                }
#endif
            }
        }
        unsigned long long owners=__ballot(mine);
        if(mine) {
            unsigned task=atomicAdd(&e->count,1u);
            e->work[task]={src,r,t.lane,ex};
            unsigned index=atomicAdd(&e->counts[ex],1u);
            e->task_ids[ex][index]=task;
            if(!(index%16)) {
                unsigned pos=w.plan?Exchange::MaxTiles+atomicAdd(&e->candidate_count,1u):atomicAdd(&e->tile_count,1u);
                e->tiles[pos]=(ex<<16)|index;
            }
        }
        if(owners) {
            if constexpr(Push) {
                if(r<Mailbox::Pushed) {
                    const auto &in=group.p[group.rank]->rx[src];
                    if(!t.lane)e->act_scale[i]=in.scales[r];
                    for(int v=t.lane;v<D/16;v+=64)
                        reinterpret_cast<int4*>(e->act[i])[v]=reinterpret_cast<const int4*>(in.x[r])[v];
                    continue;
                }
            }
            if(!t.lane) e->act_scale[i]=group.p[src]->scales[r];
            for(int v=t.lane;v<D/16;v+=64)
                reinterpret_cast<int4*>(e->act[i])[v]=reinterpret_cast<const int4*>(group.p[src]->x[r])[v];
        }
    }
}
template<bool Post=false>
DEV void finish_route(Team t,Peers group,Routed w,int m,const float *weights,
                      BF *out,const BF *shared,BF *res=nullptr,const float *coeff=nullptr) {
    auto *e=group.e;
    auto *box=group.p[group.rank];
    // Under low admission, a single team covers all tiles. Each producer
    // is resident and finishes its team's Up jobs before any quantization.
    if(e->tile_count) {
        Team all=t;
        Team part=all;
        int total=e->tile_count, low=0, count=total;
        if(all.blocks>=total){
            constexpr int STRIP=1;
            int div=all.blocks/total, rest=all.blocks%total;
            int head=(div+1)*rest;
            int group_id=all.block<head?all.block/(div+1):rest+(all.block-head)/div;
            int first=group_id*div+min(group_id,rest);
            int remain=min(STRIP,total-(group_id/STRIP)*STRIP);
            int begin=group_id/STRIP*STRIP;
            int blocks=remain*div+min(begin+remain,rest)-min(begin,rest);
            int block=all.block-(begin*div+min(begin,rest));
            // Count every contributing block exactly once. At least
            // H/32/4 blocks cover a complete Up panel in one iteration.
            // Smaller teams and low admission retain the strided path.
            blocks=min(blocks,36);
            low=begin;
            count=remain;
            part.block=block;
            part.blocks=blocks;
            part.id=block*T+part.tid; part.size=T*blocks;
            part.wave=(part.tid/64)*blocks+block; part.waves=4*blocks;
            part.phase=e->tile_phase()+low;
        }
        // Bypass the producer barrier only on blocks with no Up/Quant work.
        // Down still acquires all completed rows for each target panel.
        if(part.block<part.blocks) {
            Team t=part;
            grouped_experts<true>(t,group,w,low,count);
            t.sync();
            for(int i=t.block;i<count*16;i+=t.blocks) {
                int z=low+i%count,row=i/count;
                unsigned code=e->tiles[z];
                int ex=code>>16, start=code&65535;
                if(row+start>=int(e->counts[ex])) continue;
                unsigned *flag=e->up_ready()+z;
                int j=e->task_ids[ex][row+start];
                row_quant<H,false,false,false,true>(t,e->tmp[j],e->hidden[j],e->hidden_scale+j);
                if(!t.tid) __hip_atomic_fetch_add(flag,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
#if defined(LIGHTOP_DSV41_C7)
    if constexpr(!Post) {
        grouped_experts<false>(t,group,w,0,e->tile_count);
        group.meet(t);
        if (e->failed) return;
        for(int i=t.id;i<m*D;i+=t.size) {
            int r=i/D;
            float v=0;
            #pragma unroll
            for(int j=0;j<K;j++)
                if(j<w.k)v+=float(box->out[r][j][i%D])*weights[r*w.k+j];
            BF f=BF(float(BF(v))+(shared? float(shared[i]):0.f));
            if constexpr(Post) {
                // Each thread owns all four components of its residual.
                // Read every old component before the first in-place store.
                const float *c=coeff+24*r;
                BF *y=res+4*D*r+i%D;
                BF next[4];
                #pragma unroll
                for(int j=0;j<4;j++) {
                    float a=c[4+j]*float(f);
                    #pragma unroll
                    for(int h=0;h<4;h++) a+=c[8+4*h+j]*float(y[h*D]);
                    next[j]=BF(a);
                }
                #pragma unroll
                for(int j=0;j<4;j++) y[j*D]=next[j];
            } else out[i]=f;
        }
        t.sync();
    } else {
        constexpr int Bands=Mailbox::Bands, width=D/Bands;
        // Assign only admitted blocks. Below Bands blocks, each resident
        // CTA handles several bands in ascending order, preventing cycles.
        Team u=t;
        int first, step;
        if(t.blocks<Bands) {
            first=t.block; step=t.blocks;
            u.blocks=1;u.block=0;
        } else {
            step=Bands;
            first=t.block%Bands;
            u.block=t.block/Bands;
            u.blocks=(t.blocks+Bands-1-first)/Bands;
        }
        u.id=u.block*T+t.tid; u.size=u.blocks*T;
        u.wave=(t.tid/64)*u.blocks+u.block;
        u.waves=4*u.blocks;
        for(int band=first;band<Bands;band+=step) {
            grouped_experts<false,Bands>(u,group,w,0,e->tile_count,band);
            // Local completion is independent for each band. Remote stores
            // of all participating lanes must be visible before the receipt.
            unsigned *count=e->tile_phase()+Exchange::MaxTiles+band;
            __threadfence_system();
            __syncthreads();
            __shared__ unsigned last;
            if(!u.tid) {
                unsigned seq=__hip_atomic_fetch_add(count,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
                last=seq+1==u.blocks;
            }
            __syncthreads();
            const unsigned epoch=box->epoch;
            if(last && u.tid<R)
                __hip_atomic_store(&group.p[u.tid]->receipt[band][group.rank],epoch,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
            // Each active consumer checks all eight single-writer slots.
            if(u.block*T<m*width) {
                if(!u.block && u.tid<R) {
                    u64 start=__builtin_amdgcn_s_memrealtime();
                    while(int(__hip_atomic_load(&box->receipt[band][u.tid],__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)-epoch)<0){
                        if(__builtin_amdgcn_s_memrealtime()-start>300000000ull) {
                            atomicExch(&e->failed,1); break;
                        }
                    }
                }
                if(!u.block) {
                    if(!u.tid && shared) {
                        unsigned writers=t.blocks==1?1:t.blocks-min(t.blocks-1,160);
                        while(__hip_atomic_load(e->tile_phase()+Exchange::MaxTiles+Mailbox::Bands,
                                             __ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT)<writers) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                    __syncthreads();
                    if(!u.tid)__hip_atomic_store(count,unsigned(u.blocks)+1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
                } else if(!u.tid) {
                    while(__hip_atomic_load(count,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT)<=unsigned(u.blocks)) {}
                }
                __syncthreads();
                if(!e->failed) {
                    for(int j0=u.id;j0<m*width;j0+=u.size) {
                        int r=j0/width,i=r*D+band*width+j0%width;
                        float v=0;
                        #pragma unroll
                        for(int j=0;j<K;j++)
                            if(j<w.k)v+=float(box->out[r][j][i%D])*weights[r*w.k+j];
                        BF f=BF(float(BF(v))+(shared? float(shared[i]):0.f));
                        if constexpr(Post) {
                            // Each thread owns all four components of its residual.
                            // Read every old component before the first in-place store.
                            const float *c=coeff+24*r;
                            BF *y=res+4*D*r+i%D;
                            BF next[4];
                            #pragma unroll
                            for(int j=0;j<4;j++) {
                                float a=c[4+j]*float(f);
                                #pragma unroll
                                for(int h=0;h<4;h++) a+=c[8+4*h+j]*float(y[h*D]);
                                next[j]=BF(a);
                            }
                            #pragma unroll
                            for(int j=0;j<4;j++) y[j*D]=next[j];
                        } else out[i]=f;
                    }
                }
            }
            if(step<Bands)__syncthreads();
        }
    }
#else
    grouped_experts<false>(t,group,w,0,e->tile_count);
    if constexpr(Post) {
        int active=min(t.blocks,max(1,m*(D/T)));
        // Publish a single device-scope flag after the coordinator
        // acquires all eight peer epochs. No writer advances past Down.
        auto *done=e->tiles+2*Exchange::MaxTiles+2;
        group.exchange(t);
        if(t.block>=active)return;
        if(!t.block) {
            __syncthreads();
            if(!t.tid)__hip_atomic_store(done,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
        }else if(!t.tid) {
            while(!__hip_atomic_load(done,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT)) {}
        }
        __syncthreads();
        t.size=active*T;
    }else group.meet(t);
    if (e->failed) return;
    for(int i=t.id;i<m*D;i+=t.size) {
        int r=i/D;
        float v=0;
        #pragma unroll
        for(int j=0;j<K;j++)
            if(j<w.k)v+=float(box->out[r][j][i%D])*weights[r*w.k+j];
        BF f=BF(float(BF(v))+(shared? float(shared[i]):0.f));
        if constexpr(Post) {
            // Each thread owns all four components of its residual.
            // Read every old component before the first in-place store.
            const float *c=coeff+24*r;
            BF *y=res+4*D*r+i%D;
            BF next[4];
            #pragma unroll
            for(int j=0;j<4;j++) {
                float a=c[4+j]*float(f);
                #pragma unroll
                for(int h=0;h<4;h++) a+=c[8+4*h+j]*float(y[h*D]);
                next[j]=BF(a);
            }
            #pragma unroll
            for(int j=0;j<4;j++) y[j*D]=next[j];
        } else out[i]=f;
    }
    if constexpr(!Post) t.sync();
#endif
}
DEV void route_moe(Team t, Peers group, Routed w, int m, const BF *input,
                   const int *physical, const float *weights, BF *out, const BF *shared) {
    auto *box=group.p[group.rank];
    reset_route(t,group,w,m);
    for(int r=t.wave;r<m;r+=t.waves) {
        if(t.lane<w.k) {
            int id=physical[r*w.k+t.lane];
            box->experts[r][t.lane]=id;
        }
        quant<D,8>(input+r*D,box->x[r],box->scales+r,t.lane);
    }
    group.meet(t);
    if(group.e->failed) return;
    gather_route(t,group,w);
    t.sync();
    if (group.e->failed) return;
    finish_route(t,group,w,m,weights,out,shared);
}


DEV Routed routed(const Args &a) {
    return {a.ptr<int8_t>(5),a.ptr<int8_t>(6),a.ptr<float>(7),a.ptr<float>(8),
            a.n(9),a.n(10),a.f(11),
            a.ptr<int>(55),a.ptr<int8_t>(56),a.ptr<int8_t>(57),
            a.ptr<float>(58),a.ptr<float>(59)};
}
DEV Peers peers(const Args &a) {
    return {a.ptr<Mailbox*>(2),a.n(3),a.ptr<Exchange>(1)};
}
__global__ __launch_bounds__(T) void check_ep8(Args a) {
    __shared__ Ticket ticket;
    Team t;
    if(t.join(a.ptr<GridState>(0),&ticket))
        route_moe(t,peers(a),routed(a),a.n(4),a.ptr<BF>(12),a.ptr<int>(13),
                  a.ptr<float>(14),a.ptr<BF>(15),nullptr);
    t.finish();
}

// Four mHC streams, with pre[4], post[4], comb[4][4] in row-major order.
struct alignas(128) Front {
    BF base[D], qkv[1792];
    int8_t xq[D], qrq[1280];
    float xs, qrs;
};
DEV void collapse(Team t,int m,const BF *res,const float *pre,BF *v) {
    for(int i=t.id;i<m*D;i+=t.size) {
        int r=i/D;
        float x=0;
        #pragma unroll
        for(int j=0;j<4;j++)
            x+=(pre?pre[4*r+j]:float(j==0))*float(res[(r*4+j)*D+i%D]);
        v[i]=BF(x);
    }
}
DEV void mix(Team t,int m,const BF *res,const float *fn,const float *hcscale,
             const float *bias,float *coef) {
    // Assign one CTA per mHC output and split its dot product across
    // the four waves. Keep both reductions in FP32.
    __shared__ float2 partial[4];
    int start=(t.block+t.blocks-m%t.blocks)%t.blocks;
    for(int a=start;a<m*24;a+=t.blocks) {
        int r=a/24, col=a%24;
        float dot=0, ss=0;
        #pragma unroll 8
        for(int k=0;k<4*D/T;k++) {
            int p=k*T+t.tid;
            float v=float(res[r*4*D+p]);
            dot+=v*fn[col*4*D+p]; ss+=v*v;
        }
        dot=sum(dot); ss=sum(ss);
        if(!t.lane) partial[t.tid/64]=make_float2(dot,ss);
        __syncthreads();
        if(!t.tid) {
            float2 x0=partial[0],x1=partial[1],x2=partial[2],x3=partial[3];
            float d=(x0.x+x1.x)+(x2.x+x3.x),q=(x0.y+x1.y)+(x2.y+x3.y);
            float u=d*rsqrtf(q/(4*D)+1.e-20f);
            coef[a]=u*hcscale[col<4?0:col<8?1:2]+bias[col];
        }
        __syncthreads();
    }
    t.sync();
    for(int r=t.wave;r<m;r+=t.waves) {
        float *c=coef+24*r;
        int j=t.lane%16;
        float x=c[8+j],y=c[t.lane%8];
        float mx=fmaxf(x,__shfl_xor(x,1));
        mx=fmaxf(mx,__shfl_xor(mx,2));
        x=expf(x-mx);
        float d=x+__shfl_xor(x,1);
        x=x/(d+__shfl_xor(d,2))+1.e-6f;
        for(int it=0;it<20;it++) {
            if(it) {
                d=x+__shfl_xor(x,1);
                x/=d+__shfl_xor(d,2)+1.e-6f;
            }
            d=x+__shfl_xor(x,4);
            x/=d+__shfl_xor(d,8)+1.e-6f;
        }
        if(t.lane<16) c[8+j]=x;
        if(t.lane<8) {
            float a=1.f/(1.f+expf(-y));
            c[t.lane]=j<4?a+1.e-6f:2.f*a;
        }
    }
}
DEV void post(Team t,int m,const BF *old,const BF *x,const float *coef,BF *out,BF *feature=nullptr) {
    for(int i=t.id;i<m*D;i+=t.size) {
        int r=i/D;
        const float *c=coef+24*r;
        BF y[4];
        #pragma unroll
        for(int j=0;j<4;j++) {
            float a=c[4+j]*float(x[i]);
            #pragma unroll
            for(int h=0;h<4;h++) a+=c[8+4*h+j]*float(old[(r*4+h)*D+i%D]);
            y[j]=BF(a);
        }
        #pragma unroll
        for(int j=0;j<4;j++) out[(r*4+j)*D+i%D]=y[j];
        // The next collapse consumes the same four rounded values.
        // Keep each one in a register until its last use.
        if(feature) {
            float a=0;
            #pragma unroll
            for(int j=0;j<4;j++) a+=c[j]*float(y[j]);
            feature[i]=BF(a);
        }
    }
}
DEV float rope(float v,const float *freq,int lane,bool inv=false) {
    float b=__shfl_xor(v,1);
    return v*freq[lane&~1]+(((lane&1)!=inv)?b:-b)*freq[lane|1];
}
DEV uint8_t encode(float x) {
    return __hip_fp8_e4m3{x}.__x;
}
DEV float decode(uint8_t b) {
    unsigned mag=b&127u;
    float v=mag<8?mag*(1.f/512.f):__uint_as_float((mag+960u)<<20);
    return b&128u?-v:v;
}
// One CTA computes a 16x16 Q-A or KV tile. Four waves split the K
// reduction. Maximum magnitude 5120*128*128 fits in signed int32.
// Apply channel and token scales once after the exact integer reduction.
template<int N,bool Packed>
DEV void narrow_qkv(Team t,int rows,const Front *f,const int8_t *w,
                    const float *ws,BF *out,int shift) {
    static_assert(D%256==0 && T==256);
    const int col=t.lane&15, sub=t.lane/16, warp=t.tid/64;
    auto *buf=block_scratch();
    for(int v=(t.block+t.blocks-shift%t.blocks)%t.blocks;
        v<((rows+15)/16)*(N/16);v+=t.blocks) {
        int c=(v%(N/16))*16+col,r0=(v/(N/16))*16;
        const int8_t *x=f[min(rows-1,r0+col)].xq;
        Acc4 dot{};
        #pragma unroll 4
        for(int k=0;k<D;k+=256) {
            int o=k+64*warp+16*sub;
            // [N/16, D/64, 4, 16, 16]. A whole wave reads one 1 KiB strip.
            const int off=Packed?(c/16)*16*D+16*(k+64*warp)+(sub*16+col)*16:c*D+o;
            long2 u=*reinterpret_cast<const long2*>(w+off);
            long2 b=*reinterpret_cast<const long2*>(x+o);
            dot=__builtin_amdgcn_mmac_i32_16x16x32i8(u.x,b.x,dot);
            dot=__builtin_amdgcn_mmac_i32_16x16x32i8(u.y,b.y,dot);
        }
        buf[t.tid]=dot;
        __syncthreads();
        int r=r0+sub+4*warp;
        if(r<rows) {
            int acc=0;
            #pragma unroll
            for(int j=0;j<4;j++)
                acc+=reinterpret_cast<const int*>(buf)[4*(64*j+t.lane)+warp];
            out[r*(sizeof(Front)/sizeof(BF))+c]=BF(acc*f[r].xs*ws[c]);
        }
        __syncthreads();
    }
}
// Exactly one contiguous 16-channel W8 projection tile per CTA. When
// 25*m+112 CTAs are resident the final 112 blocks are free during mHC.
// Prefetch up to 20 wave fragments across its publication barrier.
template<int Fetch>
DEV void front_stream(Team t,const Args &a,Front *f,int v,int rows) {
    const int warp=t.tid/64, sub=t.lane/16, col=t.lane%16;
    const bool kv=v>=80;
    int panel=kv?v-80:v;
    auto *w=kv?a.ptr<int8_t>(15):a.ptr<int8_t>(13);
    auto *ws=kv?a.ptr<float>(16):a.ptr<float>(14);
    const int base=panel*16*D+16*64*warp+(sub*16+col)*16;
    long2 xw[Fetch];
    #pragma unroll
    for(int j=0;j<Fetch;j++)
        xw[j]=load_global<long2>(w+base+j*256*16);
    // Pairs with the mix() barrier in the other admitted blocks.
    t.sync();
    const int8_t *x=f[min(rows-1,col)].xq+64*warp+16*sub;
    Acc4 dot{};
    #pragma unroll
    for(int j=0;j<Fetch;j++) {
        long2 u=xw[j],b=load_global<long2>(x+j*256);
        dot=__builtin_amdgcn_mmac_i32_16x16x32i8(u.x,b.x,dot);
        dot=__builtin_amdgcn_mmac_i32_16x16x32i8(u.y,b.y,dot);
    }
    #pragma unroll 4
    for(int j=Fetch;j<D/256;j++){
        long2 u=load_global<long2>(w+base+j*256*16), b=load_global<long2>(x+j*256);
        dot=__builtin_amdgcn_mmac_i32_16x16x32i8(u.x,b.x,dot);
        dot=__builtin_amdgcn_mmac_i32_16x16x32i8(u.y,b.y,dot);
    }
    Acc4 *buf=block_scratch();
    buf[t.tid]=dot;
    __syncthreads();
    int r=sub+4*warp;
    if(r<rows){
        int acc=0;
        #pragma unroll
        for(int j=0;j<4;j++)acc+=reinterpret_cast<int*>(buf)[4*(64*j+t.lane)+warp];
        f[r].qkv[v*16+col]=BF(acc*f[r].xs*ws[panel*16+col]);
    }
    __syncthreads();
}
// Collapse directly into the private LDS of the single RMS producer.
// Each original BF16 result has the same coefficient order and lane index.
DEV void collapse_quant(Team t,int row,const BF *res,const float *pre,BF *out,const BF *w,int8_t *q,float *scale) {
    __shared__ float maxima[4],inv;
    using BF4 = unsigned short __attribute__((ext_vector_type(4)));
    using I4 = signed char __attribute__((ext_vector_type(4)));
    auto *staged=reinterpret_cast<unsigned short*>(block_scratch());
    float weights[4];
    #pragma unroll
    for(int i=0;i<4;i++)weights[i]=pre?pre[4*row+i]:float(i==0);
    BF4 data[5];
    #pragma unroll 5
    for(int j=0;j<5;j++){
        BF4 p[4],result;
        #pragma unroll
        for(int i=0;i<4;i++)
            p[i]=reinterpret_cast<const BF4*>(res+(row*4+i)*D)[j*T+t.tid];
        #pragma unroll
        for(int k=0;k<4;k++){
            float value=0;
            #pragma unroll
            for(int i=0;i<4;i++)value+=weights[i]*__uint_as_float(unsigned(p[i][k])<<16);
            result[k]=BF(value).data;
        }
        data[j]=result;
        reinterpret_cast<BF4*>(staged)[j*T+t.tid]=result;
    }
    __syncthreads();
    if(t.tid<64){
        float sq=0;
        #pragma unroll 8
        for(int i=t.lane;i<D;i+=64) {
            float z=__uint_as_float(unsigned(staged[i])<<16);
            sq+=z*z;
        }
        float a=rsqrtf(sum(sq)/D+1.e-20f);
        if(!t.tid)inv=a;
    }
    __syncthreads();
    BF4 tmp[D/(4*T)];
    float a=1.e-8f;
    #pragma unroll
    for(int j=0;j<D/(4*T);j++) {
        int pos=t.tid+j*T;
        BF4 v=data[j];
        BF4 b=reinterpret_cast<const BF4*>(w)[pos];
        #pragma unroll
        for(int k=0;k<4;k++) {
            float f=__uint_as_float(unsigned(v[k])<<16);
            float weight=__uint_as_float(unsigned(b[k])<<16);
            BF val=BF(f*inv*weight);
            v[k]=val.data;
            a=fmaxf(a,fabsf(float(val)));
        }
        tmp[j]=v;
        reinterpret_cast<BF4*>(out)[pos]=v;
    }
    a=peak(a);
    if(!t.lane) maxima[t.tid/64]=a;
    __syncthreads();
    a=fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));
    if(!t.tid) *scale=a*(1.f/127.f);
    float r=127.f/a;
    #pragma unroll
    for(int j=0;j<D/(4*T);j++) {
        I4 vals;
        #pragma unroll
        for(int k=0;k<4;k++) {
            float v=__uint_as_float(unsigned(tmp[j][k])<<16);
            vals[k]=(int8_t)fminf(127.f,fmaxf(-127.f,nearbyintf(v*r)));
        }
        reinterpret_cast<I4*>(q)[t.tid+j*T]=vals;
    }
    __syncthreads();
}
template<int Panels>
DEV void front(Team t,const Args &a) {
    // Modes 4/5 are the packed counterparts of 2/3, selected by the caller.
    constexpr bool Packed=Panels==4 || Panels==5;
    const int m=a.n(1), lane=t.lane;
    t.wave=(t.tid/64)*t.blocks+t.block;
    Front *f=a.ptr<Front>(2);
    BF *x=a.ptr<BF>(3), *qr=a.ptr<BF>(4), *q=a.ptr<BF>(5);
    const BF *res=a.ptr<BF>(6);
    if(Panels==5 && m>0 && t.blocks>=25*m+112) {
        const int cut=t.blocks-112;
        if(t.block>=cut) {
            front_stream<10>(t,a,f,t.block-cut,m);
        } else {
            for(int r=t.block;r<m;r+=t.blocks) {
                collapse_quant(t,r,res,a.ptr<float>(7),x+r*D,a.ptr<BF>(12),f[r].xq,&f[r].xs);
            }
            Team mixer=t;
            mixer.wave=(mixer.wave+mixer.waves-m%mixer.waves)%mixer.waves;
            mix(mixer,m,res,a.ptr<float>(8),a.ptr<float>(9),a.ptr<float>(10),a.ptr<float>(11));
        }
    } else {
        for(int r=t.block;r<m;r+=t.blocks) {
            collapse_quant(t,r,res,a.ptr<float>(7),x+r*D,a.ptr<BF>(12),f[r].xq,&f[r].xs);
        }
        Team mixer=t;
        mixer.wave=(mixer.wave+mixer.waves-m%mixer.waves)%mixer.waves;
        mix(mixer,m,res,a.ptr<float>(8),a.ptr<float>(9),a.ptr<float>(10),a.ptr<float>(11));
        // mix() already synchronizes normalized inputs. Its final Sinkhorn
        // updates only the independent coefficients. Start the QKV projection
        // on different waves, avoiding a grid barrier before these reads.
        if constexpr(Panels>=2) {
            narrow_qkv<1280,Packed>(t,m,f,a.ptr<int8_t>(13),a.ptr<float>(14),f[0].qkv,0);
            narrow_qkv<512,Packed>(t,m,f,a.ptr<int8_t>(15),a.ptr<float>(16),f[0].qkv+1280,
                            80*((m+15)/16));
        } else {
            Team qa=t;
            qa.wave=(t.wave+t.waves-(2*m)%t.waves)%t.waves;
            block_mm<D,1280,sizeof(Front),sizeof(Front)/4,1280,sizeof(Front)/sizeof(BF)>(
                qa,m,f[0].xq,&f[0].xs,a.ptr<int8_t>(13),a.ptr<float>(14),f[0].qkv);
            Team kv=t;
            kv.wave=(qa.wave+qa.waves-(80*((m+15)/16))%t.waves)%t.waves;
            block_mm<D,512,sizeof(Front),sizeof(Front)/4,512,sizeof(Front)/sizeof(BF)>(
                kv,m,f[0].xq,&f[0].xs,a.ptr<int8_t>(15),a.ptr<float>(16),f[0].qkv+1280);
        }
    }
    t.sync();
    for(int r=t.block;r<m;r+=t.blocks) {
        row_quant<1280,true>(t,f[r].qkv,f[r].qrq,&f[r].qrs,a.ptr<BF>(17),qr+r*1280);
    }
    for(int r=(t.block+t.blocks-m%t.blocks)%t.blocks;r<m;r+=t.blocks) {
        int slot=a.ptr<int>(22)[r];
        int page=a.n(24);
        if(slot<0 || slot/page>=a.n(28)) continue;
        uint8_t *base=a.ptr<uint8_t>(23)+(slot/page)*a.p[25];
        uint8_t *payload=base+(slot%page)*576;
        float v[8],ss=0;
        #pragma unroll
        for(int j=0;j<8;j++) {
            v[j]=float(f[r].qkv[1280+j*64+lane]);
            ss+=v[j]*v[j];
        }
        float inv=rsqrtf(sum(ss)/512+1.e-20f);
        #pragma unroll
        for(int l=0;l<2;l++) {
            int j=4*l+t.tid/64;
            float u=float(f[r].qkv[1280+j*64+lane])*inv*float(a.ptr<BF>(18)[64*j+lane]);
            if(j<7) {
                float mx=fmaxf(peak(fabsf(u)),1.e-4f)/448.f;
                unsigned b=__float_as_uint(mx);
                int e=(b>>23)+((b&0x7fffff)!=0);
                payload[64*j+lane]=encode(u*__uint_as_float(unsigned(254-e)<<23));
                if(!lane) base[page*576+(slot%page)*8+j]=e;
            } else {
                const float *freq=a.ptr<float>(21)+64*a.ptr<int64_t>(26)[r];
                reinterpret_cast<BF*>(payload+448)[lane]=BF(rope(u,freq,lane));
            }
        }
    }
    t.sync();
    if constexpr(Panels==2 || Panels==4) {
        paired_mm<1280,Heads*512,sizeof(Front),sizeof(Front)/4,Heads*512>(
            t,m,f[0].qrq,&f[0].qrs,a.ptr<int8_t>(19),a.ptr<float>(20),q,Packed);
    } else {
        block_mm<1280,Heads*512,sizeof(Front),sizeof(Front)/4,Heads*512,Heads*512,Packed>(
            t,m,f[0].qrq,&f[0].qrs,a.ptr<int8_t>(19),a.ptr<float>(20),q);
    }
    t.sync();
    for(int i=t.wave;i<m*Heads;i+=t.waves) {
        BF *p=q+i*512;
        const float *freq=a.ptr<float>(21)+64*a.ptr<int64_t>(26)[i/Heads];
        float inv=1;
        if(a.n(27)) {
            float ss=0;
            #pragma unroll
            for(int j=lane;j<512;j+=64) ss+=float(p[j])*float(p[j]);
            inv=rsqrtf(sum(ss)/512+1.e-20f);
            #pragma unroll
            for(int j=lane;j<448;j+=64) p[j]=BF(float(p[j])*inv);
        }
        p[448+lane]=BF(rope(float(p[448+lane])*inv,freq,lane));
    }
}
template<int Panels>
__global__ __launch_bounds__(T) void dsv41_k1(Args a) {
    __shared__ Ticket ticket;
    Team t;
    if(t.join(a.ptr<GridState>(0),&ticket)) front<Panels>(t,a);
    t.finish();
}

// One wave scores one token over the 32 index heads. K pages are
// planar INT8 with one FP32 scale per key. The 8-slot candidate table
// and 64-slot full table both address this same physical cache.
__global__ __launch_bounds__(T) void dsv41_k2i(Args a) {
    int lane=threadIdx.x%64, r=blockIdx.y;
    int width=a.n(6), begin=blockIdx.x*T;
    float *row=a.ptr<float>(5)+size_t(r)*width;
    int n=min(width,a.ptr<int>(3)[r]);
    // Pages after the live prefix require no scoring. Use the whole CTA
    // for the masked suffix, including partially filled table pages.
    int col=begin+threadIdx.x;
    if(col>=n && col<width) row[col]=-INFINITY;
    const int b=a.n(7),page=a.n(8),sub=lane>>4,key=lane&15;
    const int *table=a.ptr<int>(4)+(r/a.n(9))*a.n(10);
    for(int first=begin+(threadIdx.x/64)*16;first<min(begin+T,n);first+=64) {
        const int j=first+key;
        int slot=(j<n)?table[j/b]*b+(j%b):-1;
        bool valid=slot>=0 && slot/page<a.n(11);
        if(!valid) slot=0;
        const int8_t *cache=a.ptr<int8_t>(1)+size_t(slot/page)*page*132;
        const int8_t *k=cache+(slot%page)*128;
        const int8_t *q=a.ptr<int8_t>(0)+(r*32+key)*128;
        Acc4 d[2]{};
        #pragma unroll
        for(int h=0;h<2;h++) {
            #pragma unroll
            for(int l=0;l<4;l++) {
                long x=reinterpret_cast<const long*>(k)[l*4+sub];
                long y=reinterpret_cast<const long*>(q+h*2048)[l*4+sub];
                d[h]=__builtin_amdgcn_mmac_i32_16x16x32i8(x,y,d[h]);
            }
        }
        float partial[4];
        const float *weights=a.ptr<float>(2)+r*32+sub;
        #pragma unroll
        for(int z=0;z<4;z++) {
            float lo=fmaxf(float(d[0][z]),0.f)*weights[z*4];
            float hi=fmaxf(float(d[1][z]),0.f)*weights[16+z*4];
            partial[z]=lo+hi;
        }
        // Preserve the same XOR reduction tree (16,8,4,2,1) over heads.
        float v=(partial[0]+partial[2])+(partial[1]+partial[3]);
        v+=__shfl_xor(v,32);
        v+=__shfl_xor(v,16);
        if(!sub && j<n) {
            float sf=reinterpret_cast<const float*>(cache+128*page)[slot%page];
            row[j]=valid?v*sf:-INFINITY;
        }
    }
}


// Resident key pages hold 64 slots. A wave reads two eight-slot
// entries, including the case where they map to different physical pages.
__global__ __launch_bounds__(T) void dsv41_sparse8(Args a) {
    constexpr int Span=256;
    const int lane=threadIdx.x%64,sub=lane>>4,key=lane&15;
    const int r=blockIdx.y,begin=blockIdx.x*Span,width=a.n(6);
    float *row=a.ptr<float>(5)+size_t(r)*width;
    int n=min(width,a.ptr<int>(3)[r]);
    #pragma unroll
    for(int col=begin+threadIdx.x;col<begin+Span;col+=T)
        if(col>=n && col<width)row[col]=-INFINITY;
    if(begin>=n)return;
    const int *table=a.ptr<int>(4)+(r/a.n(9))*a.n(10);
    const int8_t *q=a.ptr<int8_t>(0)+(r*32+key)*128;
    long2 frag[2][2];
    #pragma unroll
    for(int h=0;h<2;h++){
        #pragma unroll
        for(int z=0;z<2;z++)
            frag[h][z]=load_global<long2>(q+h*2048+z*64+sub*16);
    }
    const float *weights=a.ptr<float>(2)+r*32+sub;
    float wt[8];
    #pragma unroll
    for(int z=0;z<8;z++)wt[z]=weights[z*4];
    #pragma unroll 1
    for(int first=begin+(threadIdx.x/64)*16;first<min(begin+Span,n);first+=64) {
        int j=first+key;
        int pg=(j<n)?table[j/8]:-1;
        bool valid=unsigned(pg)<unsigned(a.n(11))*8u;
        int slot=valid?pg*8+(j&7):0;
        const int8_t *cache=a.ptr<int8_t>(1)+size_t(slot/64)*64*132;
        const int8_t *k=cache+(slot%64)*128;
        Acc4 d[2]{};
        #pragma unroll
        for(int z=0;z<2;z++){
            long2 pack=load_global<long2>(k+z*64+sub*16);
            #pragma unroll
            for(int h=0;h<2;h++){
                d[h]=__builtin_amdgcn_mmac_i32_16x16x32i8(pack.x,frag[h][z].x,d[h]);
                d[h]=__builtin_amdgcn_mmac_i32_16x16x32i8(pack.y,frag[h][z].y,d[h]);
            }
        }
        float partial[4];
        #pragma unroll
        for(int z=0;z<4;z++) {
            float lo=fmaxf(float(d[0][z]),0.f)*wt[z];
            float hi=fmaxf(float(d[1][z]),0.f)*wt[4+z];
            partial[z]=lo+hi;
        }
        // Preserve the same XOR reduction tree (16,8,4,2,1) over heads.
        float v=(partial[0]+partial[2])+(partial[1]+partial[3]);
        v+=__shfl_xor(v,32);
        v+=__shfl_xor(v,16);
        if(!sub && j<n) {
            float sf=reinterpret_cast<const float*>(cache+128*64)[slot%64];
            row[j]=valid?v*sf:-INFINITY;
        }
    }
}


// A wave streams sixteen strips. Specialize only the 64-slot full page table.
__global__ __launch_bounds__(T) void dsv41_k2i_full(Args a) {
    int lane=threadIdx.x%64, r=blockIdx.y;
    constexpr int Span=T*4;
    int width=a.n(6), begin=blockIdx.x*Span;
    float *row=a.ptr<float>(5)+size_t(r)*width;
    int n=min(width,a.ptr<int>(3)[r]);
    // Each masked output is owned by one thread. Use vector stores only on
    // aligned complete pages in the all-masked suffix.
    if(begin>=n && begin+Span<=width && !(reinterpret_cast<u64>(row)&15u)) {
        reinterpret_cast<float4*>(row+begin)[threadIdx.x]=make_float4(-INFINITY,-INFINITY,-INFINITY,-INFINITY);
        return;
    }
    #pragma unroll
    for(int t=0;t<Span;t+=T) {
        int col=begin+threadIdx.x+t;
        if(col>=n && col<width) row[col]=-INFINITY;
    }
    if(begin>=n) return;
    const int page=64,sub=lane>>4,key=lane&15;
    const int *table=a.ptr<int>(4)+(r/a.n(9))*a.n(10);
    // Keep query fragments resident across all strips of this wave.
    const int8_t *q=a.ptr<int8_t>(0)+(r*32+key)*128;
    long qreg[2][4];
    #pragma unroll
    for(int h=0;h<2;h++) {
        #pragma unroll
        for(int l=0;l<4;l++)
            qreg[h][l]=reinterpret_cast<const long*>(q+h*2048)[l*4+sub];
    }
    #pragma unroll 1
    for(int first=begin+(threadIdx.x/64)*16;first<min(begin+Span,n);first+=64) {
        const int j=first+key;
        // A 16-entry strip cannot straddle an aligned 64-entry page.
        int p=table[first/64];
        bool valid=unsigned(p)<unsigned(a.n(11));
        int slot=(valid?p:0)*64+(j&63);
        const int8_t *cache=a.ptr<int8_t>(1)+size_t(slot/page)*page*132;
        const int8_t *k=cache+(slot%page)*128;
        float sf=reinterpret_cast<const float*>(cache+128*page)[slot%page];
        Acc4 d[2]{};
        #pragma unroll
        for(int l=0;l<4;l++) {
            long x=reinterpret_cast<const long*>(k)[l*4+sub];
            d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(x,qreg[0][l],d[0]);
            d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(x,qreg[1][l],d[1]);
        }
        float partial[4];
        const float *weights=a.ptr<float>(2)+r*32+sub;
        #pragma unroll
        for(int z=0;z<4;z++) {
            float lo=fmaxf(float(d[0][z]),0.f)*weights[z*4];
            float hi=fmaxf(float(d[1][z]),0.f)*weights[16+z*4];
            partial[z]=lo+hi;
        }
        // Preserve the same XOR reduction tree (16,8,4,2,1) over heads.
        float v=(partial[0]+partial[2])+(partial[1]+partial[3]);
        v+=__shfl_xor(v,32);
        v+=__shfl_xor(v,16);
        if(!sub && j<n) {
            row[j]=valid?v*sf:-INFINITY;
        }
    }
}


// P consecutive query rows often point to the same historical 64-key page.
// For every strip check each physical index at runtime, including speculative
// suffixes and distinct requests. Reuse a loaded key only on exact equality.
template<int P,int Span>
__global__ __launch_bounds__(T) void dsv41_query_group(Args a){
    int lane=threadIdx.x%64,sub=lane/16,key=lane%16;
    int width=a.n(6), begin=blockIdx.y*Span,base=blockIdx.x*P;
    int n[P],end=0;
    float* out=a.ptr<float>(5)+size_t(base)*width;
    #pragma unroll
    for(int u=0;u<P;u++){
        n[u]=min(width,a.ptr<int>(3)[base+u]);
        end=max(end,n[u]);
        float* row=out+u*width;
        if(begin>=n[u] && begin+Span<=width && !(reinterpret_cast<u64>(row)&15u)){
            #pragma unroll
            for(int j=threadIdx.x;j<Span/4;j+=T)
                reinterpret_cast<float4*>(row+begin)[j]=make_float4(-INFINITY,-INFINITY,-INFINITY,-INFINITY);
        } else {
            #pragma unroll
            for(int j=begin+threadIdx.x;j<begin+Span;j+=T)
                if(j>=n[u] && j<width) row[j]=-INFINITY;
        }
    }
    if(begin>=end)return;
    const int* table[P];
    long qr[P][2][4];
    // A lane consumes two aligned 16-byte fragments. Permute INT8 K
    // identically in Q and the cached key. FP32 reduction order is unchanged.
    float weight[P][8];
    #pragma unroll
    for(int u=0;u<P;u++) {
        int r=base+u;
        #pragma unroll
        for(int w=0;w<8;w++)weight[u][w]=a.ptr<float>(2)[r*32+4*w+sub];
        table[u]=a.ptr<int>(4)+(r/a.n(9))*a.n(10);
        const int8_t* q=a.ptr<int8_t>(0)+(r*32+key)*128;
        #pragma unroll
        for(int h=0;h<2;h++){
            #pragma unroll
            for(int z=0;z<2;z++){
                long2 pack=load_global<long2>(reinterpret_cast<const long*>(q+h*2048)+8*z+2*sub);
                qr[u][h][2*z]=pack.x;
                qr[u][h][2*z+1]=pack.y;
            }
        }
    }
    constexpr int Pages=Span/64;
    static_assert(Pages%4==0);
    int pages[Pages];
    bool full=true;
    #pragma unroll
    for(int r=0;r<P;r++){
        full&=(begin+Span<=n[r]) && !(reinterpret_cast<u64>(table[r])&15u);
    }
    if(full) {
        #pragma unroll
        for(int d=0;d<Pages;d+=4){
            using I4=int __attribute__((ext_vector_type(4)));
            I4 ids[P];
            #pragma unroll
            for(int r=0;r<P;r++)ids[r]=*reinterpret_cast<const I4*>(table[r]+begin/64+d);
            #pragma unroll
            for(int l=0;l<4;l++) {
                pages[d+l]=ids[0][l];
                full&=unsigned(ids[0][l])<unsigned(a.n(11));
                #pragma unroll
                for(int r=1;r<P;r++)full&=ids[r][l]==ids[0][l];
            }
        }
    }
    if(full) {
        constexpr int Batch=2;
        #pragma unroll
        for(int l=0;l<Span/64;l+=Batch) {
            long kk[Batch][4];
            float factors[Batch];
            #pragma unroll
            for(int q=0;q<Batch;q++) {
            int j=begin+(l+q)*64+(threadIdx.x/64)*16+key;
                int id=pages[l+q];
                const int8_t* cache=a.ptr<int8_t>(1)+size_t(id)*64*132;
                const int8_t* row=cache+128*(j&63);
                factors[q]=reinterpret_cast<const float*>(cache+128*64)[j&63];
                #pragma unroll
                for(int z=0;z<2;z++){
                    long2 pack=load_global<long2>(reinterpret_cast<const long*>(row)+8*z+2*sub);
                    kk[q][2*z]=pack.x; kk[q][2*z+1]=pack.y;
                }
            }
            #pragma unroll
            for(int q=0;q<Batch;q++){
            int j=begin+(l+q)*64+(threadIdx.x/64)*16+key;
                float sf=factors[q];
            #pragma unroll
            for(int u=0;u<P;u++){
            Acc4 d[2]{};
            #pragma unroll
            for(int z=0;z<4;z++) {
                d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(kk[q][z],qr[u][0][z],d[0]);
                d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(kk[q][z],qr[u][1][z],d[1]);
            }
            float partial[4];
            #pragma unroll
            for(int z=0;z<4;z++)
                partial[z]=fmaxf(float(d[0][z]),0.f)*weight[u][z]+fmaxf(float(d[1][z]),0.f)*weight[u][4+z];
            float v=(partial[0]+partial[2])+(partial[1]+partial[3]);
            v+=__shfl_xor(v,32);
            v+=__shfl_xor(v,16);
            if(!sub)out[u*width+j]=v*sf;
            }
            }
        }
        return;
    }
    #pragma unroll 1
    for(int first=begin+(threadIdx.x/64)*16;first<min(begin+Span,end);first+=64){
        int j=first+key;
        int last=-1;
        long k[4]{};
        float sf=0;
        #pragma unroll
        for(int u=0;u<P;u++) {
            if(first>=n[u])continue;
            int id=table[u][first/64];
            bool valid=unsigned(id)<unsigned(a.n(11));
            if(valid && id!=last){
                const int8_t* cache=a.ptr<int8_t>(1)+size_t(id)*64*132;
                const int8_t* row=cache+128*(j&63);
                sf=reinterpret_cast<const float*>(cache+128*64)[j&63];
                #pragma unroll
                for(int z=0;z<2;z++){
                    long2 pack=load_global<long2>(reinterpret_cast<const long*>(row)+8*z+2*sub);
                    k[2*z]=pack.x; k[2*z+1]=pack.y;
                }
                last=id;
            }
            Acc4 d[2]{};
            #pragma unroll
            for(int z=0;z<4;z++) {
                d[0]=__builtin_amdgcn_mmac_i32_16x16x32i8(k[z],qr[u][0][z],d[0]);
                d[1]=__builtin_amdgcn_mmac_i32_16x16x32i8(k[z],qr[u][1][z],d[1]);
            }
            float partial[4];
            #pragma unroll
            for(int z=0;z<4;z++)
                partial[z]=fmaxf(float(d[0][z]),0.f)*weight[u][z]+fmaxf(float(d[1][z]),0.f)*weight[u][4+z];
            float v=(partial[0]+partial[2])+(partial[1]+partial[3]);
            v+=__shfl_xor(v,32);
            v+=__shfl_xor(v,16);
            if(!sub && j<n[u])out[u*width+j]=valid?v*sf:-INFINITY;
        }
    }
}

// K2 consumes the actual SWA ring and the selected compressed pages.
// 16x16 tiles reuse decoded KV over 16 heads per wave.
// Includes row padding for the 128-token SWA and 512 compressed slots.
constexpr int SlotLimit=1024;
struct Tail {
    alignas(128) uint16_t keys[M][SlotLimit/16][512/4][16][4];
    alignas(128) uint16_t vt[M][SlotLimit/4][512][4];
    alignas(128) uint16_t prob_pair[M*Heads/16][SlotLimit/4][16][2][4];
    int valid[M][SlotLimit];
    alignas(128) float logits[M*Heads][SlotLimit];
    alignas(128) BF context[M][Heads*512];
    int8_t qa[M][Heads*512], qb[M][8192];
    float sa[M][8], sb[M];
    BF oa[M][8192], ob[M][D], features[M][D];
    int8_t feature_q[M][D], mid_q[M][H];
    float feature_s[M], mid_s[M];
    BF gu[M][2*H], shared[M][D], routed[M][D];
    float gate_part[M][16][384];
    float scores[M][384], prob[M*K], ffn[M][24];
};
template<bool FusedQK>
DEV void attention(const Args &a, Team t, Tail *z) {
    // Each scheduled wave covers 16 heads and 16 slots or output columns.
    // Keep K and its block transpose local to the rank; both have 4 BF16
    // elements per MMAC operand. The two BF16 terms retain the softmax tail.
    using Vec = short __attribute__((ext_vector_type(4)));
    using Acc = float __attribute__((ext_vector_type(4)));
    const int rows=a.n(4), width=FusedQK?640:(a.n(19)+a.n(26));
    const int tiles=(width+15)/16, padded=tiles*16;
    int lane=t.lane, col=lane&15, sub=lane>>4;
    // The 128+512 window has enough slots to amortize the four-wave
    // cooperative transpose. Preserve the original short-window kernel.
    if constexpr(FusedQK) {
        // Reuse context storage until the PV stage. Pack one group of
        // sixteen heads along the dimension fetched by a QK matrix load.
        for(int i=t.id;i<rows*Heads*128;i+=t.size) {
            int r=i/(Heads*128), h=(i/128)%Heads, u=i%128;
            reinterpret_cast<Vec*>(z->context[r])[(h/16*128+u)*16+h%16]=
                reinterpret_cast<const Vec*>(a.ptr<BF>(13))[i];
        }
        t.sync();
        // Four 16-head groups share each 16-slot K tile. Keep compressed
        // input private to this CTA and publish only the V transpose.
        constexpr int Step=64, Parts=Step/64;
        // K packs have four BF16 components. Two padding elements
        // separate consecutive rows. Pages alternate: the barrier that
        // publishes the next strip also protects the previous readers.
        constexpr int Pitch=18;
        constexpr int BufSize=Pitch*(Step/4);
        constexpr int Buffers=2;
        static_assert(Buffers*BufSize*sizeof(Vec)<=D*sizeof(BF));
        Vec *stage=reinterpret_cast<Vec*>(block_scratch());
        auto *live=reinterpret_cast<int*>(stage+Buffers*BufSize);
        static_assert(Buffers*BufSize*sizeof(Vec)+16*sizeof(int)<=D*sizeof(BF));
        int wave=t.tid/64;
        for(int v=t.block;v<rows*tiles;v+=t.blocks){
            int r=v/tiles, o0=(v%tiles)*16, w=t.tid/16;
            int j=(o0+w)<a.n(19)?15:22, k=j==15?o0+w:o0+w-a.n(19);
            int page=a.n(j+1);
            int slot=o0+w<width && k<a.ptr<int>(j+5)[r] ? a.ptr<int>(j+3)[r*a.n(j+4)+k] : -1;
            bool valid=slot>=0 && slot/page<a.n(j+6);
            if(!col) live[w]=valid;
            using Q4=uint8_t __attribute__((ext_vector_type(4)));
            Q4 b[7]{};
            uint8_t scale[8]{};
            Vec rot{};
            if(valid){
                const auto *base=a.ptr<uint8_t>(j)+size_t(slot/page)*a.n(j+2);
                const auto *p=base+(slot%page)*576;
                const auto *s=base+page*576+(slot%page)*8;
                __builtin_memcpy(scale,s,8);
                #pragma unroll
                for(int p0=0;p0<7;p0++)
                    b[p0]=reinterpret_cast<const Q4*>(p+p0*64)[col];
                rot=reinterpret_cast<const Vec*>(p+448)[col];
            }
            int h0=r*Heads+wave*16;
            auto *q=reinterpret_cast<const Vec*>(z->context[r])+wave*16*128+col;
            Acc acc{};
            #pragma unroll
            for(int step=0;step<512/Step;step++){
                Vec *buf=stage+(step%Buffers)*BufSize;
                #pragma unroll
                for(int l=0;l<Parts;l++) {
                    int j0=step*Parts+l;
                    Vec val=rot;
                    if(j0<7){
                        float mul=__uint_as_float(unsigned(scale[j0])<<23);
                        #pragma unroll
                        for(int m=0;m<4;m++)val[m]=BF(decode(b[j0][m])*mul).data;
                    }
                    buf[(l*16+col)*Pitch+w]=val;
                }
                __syncthreads();
                #pragma unroll
                for(int d=0;d<Step/16;d++){
                    int off=d*4+sub;
                    Vec u=buf[off*Pitch+col];
                    Vec x=q[(step*(Step/4)+off)*16];
                    acc=__builtin_amdgcn_mmac_f32_16x16x16bf16(u,x,acc);
                }
                #pragma unroll
                for(int l=0;l<Parts;l++){
                    int d=t.tid%64, g=t.tid/64;
                    Vec x;
                    #pragma unroll
                    for(int s=0;s<4;s++){
                        Vec *from=buf+(l*16+d/4)*Pitch+g*4+s;
                        x[s]=reinterpret_cast<const short*>(from)[d%4];
                    }
                    *reinterpret_cast<Vec*>(z->vt[r][o0/4+g][step*Step+l*64+d])=x;
                }
            }
            int ok=live[col];
            #pragma unroll
            for(int j=0;j<4;j++)
                z->logits[h0+sub+4*j][o0+col]=ok?acc[j]*a.f(29):-INFINITY;
            __syncthreads();
        }
        t.sync();
    } else {
        // Four waves unpack adjacent slots and transpose within the block.
        // padded is a multiple of 16, so the whole block is always active.
        auto slots=reinterpret_cast<unsigned short (*)[512]>(block_scratch());
        int wave=t.tid/64;
        for(int v=4*t.block+wave;v<rows*padded;v+=t.waves) {
            int r=v/padded, o=v%padded;
            int j=o<a.n(19)?15:22, k=j==15?o:o-a.n(19);
            int page=a.n(j+1);
            int slot=o<width && k<a.ptr<int>(j+5)[r] ? a.ptr<int>(j+3)[r*a.n(j+4)+k] : -1;
            bool valid=slot>=0 && slot/page<a.n(j+6);
            if(!lane) z->valid[r][o]=valid;
            unsigned short val[8]{};
            if(valid) {
                const uint8_t *base=a.ptr<uint8_t>(j)+size_t(slot/page)*a.n(j+2);
                const uint8_t *p=base+(slot%page)*576;
                const uint8_t *s=base+page*576+(slot%page)*8;
                #pragma unroll
                for(int b=0;b<7;b++)
                    val[b]=BF(decode(p[b*64+lane])*__uint_as_float(unsigned(s[b])<<23)).data;
                val[7]=reinterpret_cast<const BF*>(p+448)[lane].data;
            }
            #pragma unroll
            for(int b=0;b<8;b++) slots[wave][b*64+lane]=val[b];
            __syncthreads();
            #pragma unroll
            for(int b=0;b<2;b++) {
                int d=b*256+t.tid;
                Vec x;
                #pragma unroll
                for(int k=0;k<4;k++) x[k]=slots[k][d];
                *reinterpret_cast<Vec*>(z->vt[r][o/4][d])=x;
            }
            #pragma unroll
            for(int b=0;b<2;b++) {
                int m=t.tid%4,d=b*64+t.tid/4;
                Vec x=reinterpret_cast<Vec*>(slots[m])[d];
                *reinterpret_cast<Vec*>(z->keys[r][o/16][d][(o&12)+m])=x;
            }
            __syncthreads();
        }
        // Reuse context storage until the PV stage. Pack one group of
        // sixteen heads along the dimension fetched by a QK matrix load.
        for(int i=t.id;i<rows*Heads*128;i+=t.size) {
            int r=i/(Heads*128), h=(i/128)%Heads, u=i%128;
            reinterpret_cast<Vec*>(z->context[r])[(h/16*128+u)*16+h%16]=
                reinterpret_cast<const Vec*>(a.ptr<BF>(13))[i];
        }
        t.sync();
        for(int v=t.wave;v<rows*4*tiles;v+=t.waves) {
            int r=v/(4*tiles), h0=r*Heads+((v/tiles)%4)*16;
            int o=(v%tiles)*16+col;
            auto key=z->keys[r][o/16];
            auto q=reinterpret_cast<const Vec*>(z->context[r])+(h0%Heads)*128+col;
            Acc acc{};
            #pragma unroll 4
            for(int k=0;k<512;k+=16) {
                int off=k+4*sub;
                Vec u=*reinterpret_cast<const Vec*>(key[off/4][col]);
                Vec b=q[(off/4)*16];
                acc=__builtin_amdgcn_mmac_f32_16x16x16bf16(u,b,acc);
            }
            bool live=z->valid[r][o];
            #pragma unroll
            for(int j=0;j<4;j++)
                z->logits[h0+sub+4*j][o]=live ? acc[j]*a.f(29) : -INFINITY;
        }
        t.sync();
    }
    for(int i=t.wave;i<rows*Heads;i+=t.waves) {
        constexpr int Strips=FusedQK?10:SlotLimit/64;
        float sink=a.ptr<float>(14)[i%Heads];
        float mx=sink, v[Strips];
        #pragma unroll
        for(int k=0;k<Strips;k++) {
            int j=lane+64*k;
            v[k]=j<padded?z->logits[i][j]:-INFINITY;
            mx=fmaxf(mx,v[k]);
        }
        mx=peak(mx);
        float ss=0;
        #pragma unroll
        for(int k=0;k<Strips;k++) {
            v[k]=isfinite(v[k])?expf(v[k]-mx):0.f;
            ss+=v[k];
        }
        float tot=sum(ss)+(isfinite(sink)?expf(sink-mx):0.f);
        float inv=tot==0?0:1.f/tot;
        #pragma unroll
        for(int k=0;k<Strips;k++) {
            int j=lane+64*k;
            if(j<padded) {
                float p=v[k]*inv;
                BF hi=BF(p);
                z->prob_pair[i/16][j/4][i%16][0][j%4]=hi.data;
                z->prob_pair[i/16][j/4][i%16][1][j%4]=BF(p-float(hi)).data;
            }
        }
    }
    t.sync();
    for(int v=t.wave;v<rows*128;v+=t.waves) {
        int r=v/128, h0=r*Heads+(v/32%4)*16;
        int d=(v%32)*16+col;
        Acc hi{},lo{};
        using Pair = short __attribute__((ext_vector_type(8)));
        int aligned=padded/64*64;
        for(int first=0;first<aligned;first+=64) {
            #pragma unroll
            for(int kk=0;kk<4;kk++) {
                int off=first/4+kk*4+sub;
                Vec val=*reinterpret_cast<const Vec*>(z->vt[r][off][d]);
                Pair p=*reinterpret_cast<const Pair*>(z->prob_pair[h0/16][off][col]);
                Vec upper=__builtin_shufflevector(p,p,0,1,2,3);
                Vec lower=__builtin_shufflevector(p,p,4,5,6,7);
                hi=__builtin_amdgcn_mmac_f32_16x16x16bf16(val,upper,hi);
                lo=__builtin_amdgcn_mmac_f32_16x16x16bf16(val,lower,lo);
            }
        }
        for(int k=aligned;k<padded;k+=16) {
            int off=k/4+sub;
            Vec val=*reinterpret_cast<const Vec*>(z->vt[r][off][d]);
            Pair p=*reinterpret_cast<const Pair*>(z->prob_pair[h0/16][off][col]);
            Vec upper=__builtin_shufflevector(p,p,0,1,2,3);
            Vec lower=__builtin_shufflevector(p,p,4,5,6,7);
            hi=__builtin_amdgcn_mmac_f32_16x16x16bf16(val,upper,hi);
            lo=__builtin_amdgcn_mmac_f32_16x16x16bf16(val,lower,lo);
        }
        const float *freq=a.ptr<float>(30)+64*a.ptr<int64_t>(31)[r];
        #pragma unroll
        for(int j=0;j<4;j++) {
            int h=h0+sub+4*j;
            float x=float(BF(hi[j]+lo[j]));
            if(d>=448) x=rope(x,freq,d&63,true);
            z->context[r][(h%Heads)*512+d]=BF(x);
        }
    }
    t.sync();
}

DEV void ob_residual(int r,int channel,BF projected,const Args &args,Tail *z) {
        constexpr int Step=D;
        int i=r*Step+channel;
        const BF *old=args.ptr<BF>(36);
        const float *coef=args.ptr<float>(37);
        BF *out=args.ptr<BF>(50);
        BF *feature=z->features[0];
        const float *coeffs=coef+24*r;
        BF y[4];
        #pragma unroll
        for(int j=0;j<4;j++) {
            float a=coeffs[4+j]*float(projected);
            #pragma unroll
            for(int h=0;h<4;h++) a+=coeffs[8+4*h+j]*float(old[(r*4+h)*D+channel]);
            y[j]=BF(a);
        }
        #pragma unroll
        for(int j=0;j<4;j++) out[(r*4+j)*D+channel]=y[j];
        // The next collapse consumes the same four rounded values.
        // Keep each one in a register until its last use.
        if(feature) {
            float a=0;
            #pragma unroll
            for(int j=0;j<4;j++) a+=coeffs[j]*float(y[j]);
            feature[i]=BF(a);
        }
}
template<int W,int N,int I,int S,int Group>
DEV void split1_mm(Team t,int rows,const int8_t *x,const float *xs,
                          const int8_t *w,const float *ws,const Args &args,Tail *z,bool panel=false) {
    constexpr int P=4, G=4/P;
    static_assert(W%(64*P)==0 && N%(16*G)==0 && T==256);
    const int lane=t.lane, col=lane%16, sub=lane/16;
    const int wave=t.tid/64, part=wave%P;
    auto *buf=block_scratch();
    // Four waves own contiguous, disjoint 2048-element slices of WoB.
    // Accumulate in INT32, then apply both scales once. Max sum 8192*128*128.
    for(int tile=t.block;tile<((rows+15)/16)*(N/16/G);tile+=t.blocks){
        int v=(tile%(N/16/G))*G+wave/P, r0=tile/(N/16/G)*16;
        int c=16*v+col,g=c/Group;
        int offx=min(rows-1,r0+col)*I+g*W+16*sub;
        int offw=panel?v*16*W+(sub*16+col)*16:c*W+16*sub;
        Acc4 acc{};
        #pragma unroll 4
        for(int j=0;j<W/(64*P);j++) {
            int k=(j*64+part*(W/P));
            long2 u=load_global<long2>(w+offw+k*(panel?16:1));
            long2 b=load_global<long2>(x+offx+k);
            acc=__builtin_amdgcn_mmac_i32_16x16x32i8(u.x,b.x,acc);
            acc=__builtin_amdgcn_mmac_i32_16x16x32i8(u.y,b.y,acc);
        }
        buf[t.tid]=acc;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<4;j+=P){
            int r=r0+sub+(part+j)*4;
            if(r>=rows)continue;
            int dot=0;
            #pragma unroll
            for(int u=0;u<P;u++)
                dot+=reinterpret_cast<const int*>(buf)[4*((wave-part+u)*64+lane)+part+j];
            ob_residual(r,c,BF(dot*xs[r*S+g]*ws[c]),args,z);
        }
        __syncthreads();
    }
}

// BF16 -> INT8 in aligned stripes. A row occupies one complete CTA.
template<int W> DEV void quant_project(Team t,const BF *src,int8_t *dst,float *scale) {
    constexpr int Chunk=8;
    constexpr int Steps=W/(Chunk*T);
    static_assert(W%(T*Chunk)==0);
    using Pack=unsigned short __attribute__((ext_vector_type(Chunk)));
    using BytePack=signed char __attribute__((ext_vector_type(Chunk)));
    __shared__ float mx[4];
    float val=1.e-8f;
    Pack data[Steps];
    #pragma unroll
    for(int i=0;i<Steps;i++){
        data[i]=reinterpret_cast<const Pack*>(src)[i*T+t.tid];
        #pragma unroll
        for(int k=0;k<Chunk;k++)
            val=fmaxf(val,fabsf(__uint_as_float(unsigned(data[i][k])<<16)));
    }
    val=peak(val);
    if(!t.lane)mx[t.tid/64]=val;
    __syncthreads();
    val=fmaxf(fmaxf(mx[0],mx[1]),fmaxf(mx[2],mx[3]));
    if(!t.tid)*scale=val*(1.f/127.f);
    float inv=127.f/val;
    #pragma unroll
    for(int i=0;i<Steps;i++){
        BytePack bytes;
        #pragma unroll
        for(int k=0;k<Chunk;k++) {
            float x=__uint_as_float(unsigned(data[i][k])<<16);
            bytes[k]=(int8_t)fminf(127.f,fmaxf(-127.f,nearbyintf(x*inv)));
        }
        reinterpret_cast<BytePack*>(dst)[i*T+t.tid]=bytes;
    }
    __syncthreads();
}
DEV void output_projection(const Args &a,Team t,Tail *z) {
    int m=a.n(4);
    for(int i=t.block;i<m*8;i+=t.blocks) {
        int g=i%8,r=i/8;
        quant_project<4096>(t,z->context[r]+g*4096,z->qa[r]+g*4096,&z->sa[r][g]);
    }
    t.sync();
    paired_mm<4096,8192,32768,8,1024>(
        t,m,z->qa[0],z->sa[0],a.ptr<int8_t>(32),a.ptr<float>(33),z->oa[0],a.p[54]!=0);
    t.sync();
    for(int r=t.block;r<m;r+=t.blocks)
        quant_project<8192>(t,z->oa[r],z->qb[r],&z->sb[r]);
    t.sync();
    if(m<=16){
        split1_mm<8192,D,8192,1,D>(
        t,m,z->qb[0],z->sb,a.ptr<int8_t>(34),a.ptr<float>(35),a,z);
    } else {
        paired_mm<8192,D,8192,1,D>(
        t,m,z->qb[0],z->sb,a.ptr<int8_t>(34),a.ptr<float>(35),z->ob[0]);
        t.sync();
        post(t,m,a.ptr<BF>(36),z->ob[0],a.ptr<float>(37),a.ptr<BF>(50),z->features[0]);
    }
}
DEV void gate(const Args &a,Team t,Tail *z,Mailbox *box,Peers group) {
    int m=a.n(4), experts=a.n(9)*R,k=a.n(10);
    // Score independent 16x16 tiles alongside the shared branch.
    // The number of admitted blocks may be smaller than the tile count.
    int tiles=(experts+15)/16;
    int active=((m+15)/16)*tiles;
    constexpr int Parts=16;
    for(int job=t.wave;job<active*Parts;job+=t.waves) {
        using Vec=short __attribute__((ext_vector_type(4)));
        using Acc=float __attribute__((ext_vector_type(4)));
        int sub=t.lane/16, col=t.lane%16, part=job%Parts;
        int r0=(job/Parts/tiles)*16, ex=(job/Parts%tiles)*16+col;
        auto *w=a.ptr<BF>(42)+min(ex,experts-1)*D;
        auto *x=z->features[min(r0+col,m-1)];
        Acc d{};
        #pragma unroll 5
        for(int l=0;l<D/(16*Parts);l++) {
            int off=(part*(D/(16*Parts))+l)*16+sub*4;
            Vec u=*reinterpret_cast<const Vec*>(w+off);
            Vec v=*reinterpret_cast<const Vec*>(x+off);
            d=__builtin_amdgcn_mmac_f32_16x16x16bf16(u,v,d);
        }
        #pragma unroll
        for(int j=0;j<4;j++) {
            int r=r0+sub+4*j;
            if(r<m && ex<experts) z->gate_part[r][part][ex]=d[j];
        }
    }

    t.sync();
    // One admitted block owns all scores of one row. The route team
    // can export the result immediately after its normal peer rendezvous.
    // The shared-MoE team uses storage in different blocks.
    float *scores=reinterpret_cast<float*>(block_scratch());
    for(int r=t.block;r<m;r+=t.blocks) {
        for(int ex=t.tid;ex<experts;ex+=T) {
            float v=0;
            #pragma unroll
            for(int p=0;p<Parts;p++) v+=z->gate_part[r][p][ex];
            if(a.n(53)) v=float(BF(v));
            scores[ex]=sqrtf(v>20?v:log1pf(expf(v)));
        }
        __syncthreads();
        if(t.tid<64) {
            float values[6];
            #pragma unroll
            for(int j=0;j<6;j++) {
                int ex=t.lane*6+j;
                values[j]=ex>=experts?-INFINITY:scores[ex]+(a.p[43]?a.ptr<float>(43)[ex]:0.f);
            }
            // LDS stores keep the score accumulation and normalization order.
            float *prob=scores+768;
            float total=0;
            int picked=0;
            for(int j=0;j<k;j++) {
                // Contiguous channel intervals make the first set lane the
                // owner of the lowest expert index, even for tied scores.
                float local=-INFINITY;
                #pragma unroll
                for(int u=0;u<6;u++)local=fmaxf(local,values[u]);
                float top=peak(local);
                unsigned long long hits=__ballot(local==top);
                int lane=__ffsll(hits)-1;
                int candidate=384;
                #pragma unroll
                for(int u=5;u>=0;--u)
                    if(values[u]==local)candidate=t.lane*6+u;
                int best=__shfl(candidate,lane);
                if(top==-INFINITY || best>=experts)best=0;
                #pragma unroll
                for(int u=0;u<6;u++)if(best==t.lane*6+u)values[u]=-INFINITY;
                if(!t.lane) {
                    prob[j]=scores[best];
                    total+=prob[j];
                }
                if(t.lane%8==j)picked=best;
            }
            int slot=t.lane%8, dst=t.lane/8;
            if(slot<k)
                group.p[dst]->rx[group.rank].experts[r][slot]=a.p[44]?a.ptr<int>(44)[picked]:picked;
            if(!t.lane) for(int j=0;j<k;j++)
                z->prob[r*k+j]=prob[j]/fmaxf(total,1.e-20f)*a.f(45);
        }
        __syncthreads();
    }
}
// A lane models one of eight EP ranks. Use only complete expert moves;
// independent atomic ordering of rows on two ranks must not affect ownership.
DEV int cost_of(unsigned rows){
    return int((rows+15)/16);
}
DEV void resolve_tiles(Team t,Peers group,Routed w) {
    if(t.block) return;
    Exchange *e=group.e;
    const int id=t.lane&7;
    int load=0;
    // The dense table has either 48 or 16 physical experts per rank.
    #pragma unroll
    for(int i=0;i<6;i++){
        int col=i*8+(t.lane>>3);
        if(col<w.ne) load+=cost_of(e->hist[id*w.ne+col]);
    }
    #pragma unroll
    for(int i=8;i<=32;i<<=1) load+=__shfl_xor(load,i);
    const int idx=t.tid;
    const bool valid=idx<int(e->candidate_count);
    const unsigned code=valid?e->tiles[Exchange::MaxTiles+idx]:0u;
    const int local=code>>16;
    bool keep=local<w.ne;
#if defined(LIGHTOP_DSV41_C7)
    // One lane per (pass, source rank) preloads its complete route
    // and count before the seven sequential decisions. The spare lanes
    // load pass zero, never dereference a non-existing table row.
    int round=t.lane/R;
    int physical=w.plan[(round<Copies?round:0)*R+id];
    if(unsigned(physical-id*w.ne)>=unsigned(w.ne)) {
        atomicExch(&e->failed,1);
        physical=id*w.ne;
    }
    int cost=cost_of(e->hist[physical]);
    #pragma unroll
    for(int j=0;j<Copies;j++) {
        const int mask=mask_for(j);
        int phys=__shfl(physical,j*R+id);
        int amount=__shfl(cost,j*R+id);
#else
    #pragma unroll
    for(int j=0;j<Copies;j++) {
        const int mask=mask_for(j);
        int phys=w.plan[j*R+id];
        // The plan is checked on the host. Also fail closed on invalid IDs.
        if(unsigned(phys-id*w.ne)>=unsigned(w.ne)) {
            atomicExch(&e->failed,1);
            phys=id*w.ne;
        }
        int amount=cost_of(e->hist[phys]);
#endif
        int diff=load-__shfl_xor(load,mask);
        int mv=(amount>0 && diff>amount)?amount:0;
        int take=__shfl_xor(mv,mask);
        load+=take-mv;
        int out_id=__shfl(mv?phys:-1,group.rank);
        int in_cost=__shfl(take,group.rank);
        if(local<w.ne && local+group.rank*w.ne==out_id) keep=false;
        if(local==w.ne+j) keep=in_cost!=0;
    }
    // At most 48 + Copies + 72 entries including all full 16-row tiles.
    // Two waves compact the chosen jobs into the original tile array.
    unsigned long long live=__ballot(valid&&keep);
    const int n=__popcll(live);
    unsigned offset=0;
    if(!t.lane && n) offset=atomicAdd(&e->tile_count,unsigned(n));
    offset=__shfl(offset,0);
    if(valid&&keep)
        e->tiles[offset+__popcll(live&((1ull<<t.lane)-1))]=code;
}
// All calls use the admitted CTA count; no waiting on nonresident CTAs.
DEV Team slice(Team t,int begin,int n,unsigned *counter) {
    t.block-=begin;
    t.blocks=n;
    t.id=t.block*T+t.tid;
    t.size=n*T;
    t.wave=t.id/64;
    t.waves=t.size/64;
    t.phase=counter;
    return t;
}
DEV void shared_branch(const Args &a,Team t,Tail *z,int m) {
    t.wave=(t.tid/64)*t.blocks+t.block;
    paired_mm<D,2*H,D,1,2*H>(
        t,m,z->feature_q[0],z->feature_s,a.ptr<int8_t>(46),a.ptr<float>(47),z->gu[0],a.p[54]!=0);
    t.sync();
    for(int r=t.block;r<m;r+=t.blocks)
        row_quant<H,false,true>(t,z->gu[r],z->mid_q[r],&z->mid_s[r],nullptr,nullptr,a.f(11));
    t.sync();
    paired_mm<H,D,H,1,D>(
        t,m,z->mid_q[0],z->mid_s,a.ptr<int8_t>(48),a.ptr<float>(49),z->shared[0]);
}
DEV void route_branch(const Args &a,Team t,Tail *z,Peers group,Routed w,int m) {
    Mailbox *box=group.p[group.rank];
    reset_route(t,group,w,m);
    // Norm already emitted exactly the W8 activation and scale needed
    // by the routed experts. Publish it once, without re-quantization.
    for(int i=Mailbox::Pushed*(D/16)+t.id;i<m*(D/16);i+=t.size)
        reinterpret_cast<int4*>(box->x)[i]=reinterpret_cast<const int4*>(z->feature_q)[i];
    for(int r=Mailbox::Pushed+t.id;r<m;r+=t.size) box->scales[r]=z->feature_s[r];
    Team wide=t;
    wide.wave=(t.tid/64)*t.blocks+t.block;

    // Publish the header separately even for a rank with no active rows.
    if(t.id<R) {
        auto &in=group.p[t.id]->rx[group.rank];
        in.rows=m;
        in.role=w.k+8*w.ne;
    }
    // Stream the common prefix while gate() computes scores. The
    // producer and receiver choose the path by source row, never by local m.
    constexpr int Bands=5;
    int nr=min(Mailbox::Pushed,m);
    int offset=(((w.ne*R+15)/16)*((m+15)/16)*16)%wide.waves;
    int ticket=(wide.wave+wide.waves-offset)%wide.waves;
    for(int job=ticket;job<nr*R*Bands;job+=wide.waves){
        const int dst=(job/Bands%R)^group.rank, r=job/(Bands*R);
        auto &in=group.p[dst]->rx[group.rank];
        if(!t.lane && job%Bands==0)in.scales[r]=z->feature_s[r];
        for(int v=wide.lane+64*(job%Bands);v<D/16;v+=64*Bands)
            reinterpret_cast<int4*>(in.x[r])[v]=reinterpret_cast<const int4*>(z->feature_q[r])[v];
    }
    gate(a,wide,z,box,group);

    // All local contributions are finished before publishing the routes.
    group.meet(t);
    if(group.e->failed) return;
    gather_route<true>(wide,group,w);
    t.sync();
    if(group.e->failed) return;
    if(w.plan) {
        resolve_tiles(t,group,w);
#if defined(LIGHTOP_DSV41_C7)
        if(!t.block){
            // Publish every plan store before the CTA leader opens the latch.
            __threadfence();
            __syncthreads();
        }
#else
        t.sync();
        if(group.e->failed) return;
#endif
    }
}
DEV void overlap_moe(const Args &a,Team t,Tail *z) {
    int m=a.n(4);
    Peers group=peers(a);
    Routed w=routed(a);
    Mailbox *box=group.p[group.rank];
    bool shared=a.p[46]!=0;
    // Sparsity metadata uses [0,2*MaxTiles), quant flags the final MaxTiles.
    // Counter initialization is published by mix() before either branch.
#if defined(LIGHTOP_DSV41_C7)
    static_assert(4*Exchange::MaxTiles+4<=Jobs);
    unsigned *counts=group.e->tiles+2*Exchange::MaxTiles;
    const int n=shared && t.blocks>1 ? min(t.blocks-1,160) : t.blocks;
    if(t.block<n) {
        route_branch(a,slice(t,0,n,counts),z,group,w,m);
        // Word 3 is private to this launch. The earlier mix barrier publishes its reset.
        // A failed exchange follows the same handoff so no shared CTA is stranded.
        if(!t.id)__hip_atomic_store(counts+3,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
    }
    // One-CTA fallback runs both functions in order.
    if(shared && (t.block>=n || t.blocks==1)) {
        int begin=t.blocks==1?0:n;
        shared_branch(a,slice(t,begin,t.blocks-begin,counts+1),z,m);
        __threadfence();
        __syncthreads();
        if(!t.tid) __hip_atomic_fetch_add(group.e->tile_phase()+Exchange::MaxTiles+Mailbox::Bands,
                                            1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
    }
    // Only the route plan is needed for Up. The existing combine exchange
    // still joins all CTAs and orders stores from the shared MMAC path.
    if(t.block!=0) {
        if(!t.tid)while(!__hip_atomic_load(counts+3,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT)) {
                __builtin_amdgcn_s_sleep(1);
            }
        __syncthreads();
    }
#else
    static_assert(3*Exchange::MaxTiles+2<=Jobs);
    unsigned *counts=group.e->tiles+2*Exchange::MaxTiles;
    const int n=shared && t.blocks>1 ? min(t.blocks-1,128) : t.blocks;
    if(t.block<n)
        route_branch(a,slice(t,0,n,counts),z,group,w,m);
    // One-CTA fallback runs both functions in order.
    if(shared && (t.block>=n || t.blocks==1)) {
        int begin=t.blocks==1?0:n;
        shared_branch(a,slice(t,begin,t.blocks-begin,counts+1),z,m);
    }
    t.sync();
#endif
    if(group.e->failed)return;
    Team wide=t;
    wide.wave=(t.tid/64)*t.blocks+t.block;
    finish_route<true>(wide,group,w,m,z->prob,nullptr,shared?z->shared[0]:nullptr,
                       a.ptr<BF>(50),z->ffn[0]);
}
// Only one HIP launch. The next layer consumes the materialized residual
// and the previous FFN pre coefficients. Keep the role-specific router map.
template<bool FusedQK>
DEV void tail(const Args &a, Team t) {
    Tail *z=a.ptr<Tail>(12);
    int m=a.n(4);
    BF *res=a.ptr<BF>(50);
    // Admit one wave from every resident block before giving any
    // block a second head or channel tile. Preserve the dense thread IDs
    // for the peer handshake and the routed gather later in the launch.
    Team wide=t;
    wide.wave=(t.tid/64)*t.blocks+t.block;
    attention<FusedQK>(a,wide,z);
    output_projection(a,wide,z);
    // The feature row and mHC coefficients consume different inputs.
    // Compute them concurrently, using the existing mHC grid barrier.
    t.sync();
    for(int r=t.block;r<m;r+=t.blocks) {
        row_quant<D,true,false,true>(t,z->features[r],z->feature_q[r],&z->feature_s[r],a.ptr<BF>(41),z->features[r]);
    }
    // Both branches use their own monotonically increasing phase.
    if(!t.id) {
        auto *c=peers(a).e->tiles+2*Exchange::MaxTiles;
#if defined(LIGHTOP_DSV41_C7)
        c[0]=c[1]=c[2]=c[3]=0;
        static_assert(4*Exchange::MaxTiles+5+Mailbox::Bands<=Jobs);
        peers(a).e->tile_phase()[Exchange::MaxTiles+Mailbox::Bands]=0;
#else
        c[0]=c[1]=c[2]=0;
#endif
    }
    Team mixer=wide;
    mixer.wave=(mixer.wave+mixer.waves-m%mixer.waves)%mixer.waves;
    mix(mixer,m,res,a.ptr<float>(38),a.ptr<float>(39),a.ptr<float>(40),z->ffn[0]);
    for(int r=mixer.wave;r<m;r+=mixer.waves)
        if(t.lane<4) a.ptr<float>(51)[4*r+t.lane]=z->ffn[r][t.lane];
    // Gate's first barrier also publishes the mHC outputs. Neither
    // routing nor the shared projections read those coefficients.
    overlap_moe(a,t,z);
    if(peers(a).e->failed) return;
    if(a.p[52] && !t.id) atomicAdd(a.ptr<unsigned>(52),1u);
}
__global__ __launch_bounds__(T) void dsv41_k2(Args a) {
    __shared__ Ticket ticket;
    Team t;
    if(t.join(a.ptr<GridState>(0),&ticket)) tail<false>(a,t);
    t.finish();
}
__global__ __launch_bounds__(T) void dsv41_k2_lds(Args a) {
    __shared__ Ticket ticket;
    Team t;
    if(t.join(a.ptr<GridState>(0),&ticket)) tail<true>(a,t);
    t.finish();
}

// Optional ABI extension for callers which prepare the two W8 panels.
extern "C" int dsv41_mono_front_panel_version() { return 1; }
extern "C" int dsv41_mono_w8_panel_version() { return 1; }

extern "C" int dsv41_replica_count(){return Copies;}
extern "C" size_t dsv41_mono_bytes(int kind) {
    switch(kind) {
        case 0: return sizeof(GridState);
        case 1: return sizeof(Exchange);
        case 2: return sizeof(Mailbox);
        case 3: return sizeof(Front)*M;
        case 4: return sizeof(Tail);
        default: return 0;
    }
}
extern "C" int dsv41_mono_launch(int op, const uint64_t *args, int n, hipStream_t stream) {
    if(!args || n<1 || n>64) return hipErrorInvalidValue;
    Args a{};
    std::memcpy(a.p,args,n*sizeof(uint64_t));
    switch(op) {
        case 0:
            if(n!=16 || a.p[3]>=R || a.p[4]>M || !a.p[10] || a.p[10]>K || !a.p[9] || a.p[9]>48)
                return hipErrorInvalidValue;
            hipLaunchKernelGGL(check_ep8,dim3(Blocks),dim3(T),0,stream,a);
            break;
        case 1:
            if((n!=29 && (n!=30 || a.p[29]!=1)) || !a.p[1] || a.p[1]>M || !a.p[24] || !a.p[28]) return hipErrorInvalidValue;
            if(n==30) {
                if(a.p[1]>16)
                    hipLaunchKernelGGL(dsv41_k1<4>,dim3(Blocks),dim3(T),0,stream,a);
                else
                    hipLaunchKernelGGL(dsv41_k1<5>,dim3(Blocks),dim3(T),0,stream,a);
            } else if(a.p[1]>16)
                hipLaunchKernelGGL(dsv41_k1<2>,dim3(Blocks),dim3(T),0,stream,a);
            else
                hipLaunchKernelGGL(dsv41_k1<3>,dim3(Blocks),dim3(T),0,stream,a);
            break;
        case 2:
            if(n!=13 || !a.p[6] || !a.p[7] || !a.p[8] || !a.p[9] ||
               !a.p[10] || !a.p[11] || !a.p[12] || a.p[12]>M) return hipErrorInvalidValue;
            if(a.p[8]==64 && a.p[7]==8 && a.p[6]>=4096 && a.p[6]<=65535ull*256 && a.p[11]<=0x00ffffff && ((a.p[0]|a.p[1])&15u)==0)
                hipLaunchKernelGGL(dsv41_sparse8,dim3((a.p[6]+255)/256,a.p[12]),dim3(T),0,stream,a);
            else if(a.p[8]==64 && a.p[7]==64 && a.p[6]>=4096 && a.p[6]<=65535ull*512 && a.p[12]%3==0 && ((a.p[0]|a.p[1])&15u)==0)
                hipLaunchKernelGGL(HIP_KERNEL_NAME(dsv41_query_group<3,512>),dim3(a.p[12]/3,(a.p[6]+511)/512),dim3(T),0,stream,a);
            else if(a.p[8]==64 && a.p[7]==64 && a.p[6]>=4096)
                hipLaunchKernelGGL(dsv41_k2i_full,dim3((a.p[6]+4*T-1)/(4*T),a.p[12]),dim3(T),0,stream,a);
            else
                hipLaunchKernelGGL(dsv41_k2i,dim3((a.p[6]+T-1)/T,a.p[12]),dim3(T),0,stream,a);
            break;
        case 3:
            // The optional final 1 identifies [N/16,W/64,4,16,16] WoA and shared up.
            if(n==60 && (a.p[54]!=1 || !a.p[55] || !a.p[56] || !a.p[57] || !a.p[58] || !a.p[59] ||
                !((a.p[9]==48 && a.p[10]==6)||(a.p[9]==16 && a.p[10]==3))))return hipErrorInvalidValue;
            if((n!=54 && n!=60 && (n!=55 || a.p[54]!=1)) || a.p[19]+a.p[26]>SlotLimit || a.p[3]>=R || a.p[4]>M || !a.p[10] || a.p[10]>K ||
               !a.p[9] || a.p[9]>48) return hipErrorInvalidValue;
            // No change to caller arguments or peer buffer sizes.
            if(a.p[19]==128 && a.p[26]==512 && a.p[4]>=6)
                hipLaunchKernelGGL(dsv41_k2_lds,dim3(Blocks),dim3(T),0,stream,a);
            else
                hipLaunchKernelGGL(dsv41_k2,dim3(Blocks),dim3(T),0,stream,a);
            break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
} // namespace lightop::dsv41::ep8
