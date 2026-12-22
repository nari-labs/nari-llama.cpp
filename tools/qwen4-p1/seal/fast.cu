// Each host thread owns one context with up to eight independent sessions. The two
// original Q4 reservations provide *storage only*. Both K and V are SealKV.
// The independent pooled QSA index keeps the backend's normal Q4_0 format.
#include "tail.h"
#include "common.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <mutex>
#include <vector>
#include <cstdlib>
#include <cstring>
#include "encode.cuh"

// Advertise physical slot addressing to the matching hybrid memory planner.
extern "C" bool p1_sealkv_indirect_rows() { return true; }

namespace p1_seal {
constexpr int default_capacity = 131584;
constexpr int max_capacity = 262144;
static thread_local int capacity=default_capacity;
constexpr int width = 2112; // 2048 selected entries + pending tail + alignment
constexpr int max_streams = 8;
constexpr int tile = 8;
constexpr int groups = width/64;
constexpr int ring_rows = 128+512; // preserves the old tail through a 128-row microbatch
static_assert(561*default_capacity/2 + ring_rows*512*2 + 128 < default_capacity*288);

struct Cache {
    int capacity;
    int *codes;
    BF *scales;
    unsigned char *means;
    BF *mus;
    BF *ring; // Both heads of K in reservation 0, both V heads in reservation 1.
    Counter *counters;

    __host__ __device__ Cache(void *p,int rows) : capacity(rows) {
        codes = static_cast<int *>(p);
        scales = reinterpret_cast<BF *>(codes+capacity*64);
        means = reinterpret_cast<unsigned char *>(scales+capacity*4);
        mus = reinterpret_cast<BF *>(means+capacity*16);
        ring = mus+capacity/4;
        counters = reinterpret_cast<Counter *>(ring+ring_rows*512);
    }

    __device__ Cache at(int stream_id) const {
        return Cache(reinterpret_cast<unsigned char *>(codes)+size_t(stream_id)*capacity*288,capacity);
    }
};

// One workspace per context shared across layers. The original K/V reservations hold
// only the compressed cache, raw ring and a small cursor, even during capture.
// Equal microbatches of up to 128 total rows, one partial block per stream,
// two K/V heads. Only blocks closed by the current microbatch are encoded.
constexpr int block_max = (128/16 + max_streams)*2;
constexpr int stripes = (max_capacity+1023)/1024;
struct Scratch {
    Counter stats[8]; // scale accepts, read samples, encoded blocks, errors, rows, decode calls
    alignas(16) float residual[block_max*64*128], sd[block_max*64];
    int list[block_max+1], temp[block_max*1024], codes[block_max*1024];
    int physical[128], stream_id[128], visible[128], block_stream[block_max], block_index[block_max];
    BF gain[block_max*64], raw_k[block_max*4096], raw_v[block_max*4096];
    BF scales[block_max*64], mus[block_max*4];
    unsigned char means[block_max*256];
    int indices[128*width], counts[128];
    unsigned votes[128*stripes*32];
    int totals[128*stripes];
    float partial[2*tile*8*groups*258];
    int saved_rows[max_streams];
};
// One GPU, shared model, private llama_context per host worker. Device
// symbols are immutable after setup. All replay state belongs to that worker.
static std::once_flag codec;
static thread_local Scratch *work;
static thread_local cudaStream_t stream;
static thread_local const ggml_tensor *pending_pool;
static_assert(128*stripes*32 >= max_streams*max_capacity/4);


constexpr int tile_smem=2*64*256*sizeof(BF);
__global__ void grouped_attention(Cache,Cache,const float *,size_t,size_t,float,int,Scratch *);

static void init(cudaStream_t st) {
    if (!work) {
        stream = st;
        if (const char *env=std::getenv("P1_SESSION_CAPACITY")) {
            char *end=nullptr;
            long n=std::strtol(env,&end,10);
            GGML_ASSERT(*env && !*end && n>=default_capacity && n<=max_capacity && n%512==0);
            capacity=int(n);
        }
        std::call_once(codec, [] {
            CUDA_CHECK(static_cast<cudaError_t>(configure(rotation_signs,codebook_f16)));
            CUDA_CHECK(cudaFuncSetAttribute(grouped_attention,cudaFuncAttributeMaxDynamicSharedMemorySize,tile_smem));
        });
        CUDA_CHECK(cudaMalloc(&work,sizeof(Scratch)));
        CUDA_CHECK(cudaMemsetAsync(work->stats,0,sizeof(work->stats),st));
        CUDA_CHECK(cudaMemsetAsync(work->saved_rows,0,sizeof(work->saved_rows),st));
        fprintf(stderr,"P1 SealKV graph refit active, scratch=%zu capacity=%d bytes/head=%d ring_rows=%d\n",
                sizeof(Scratch),capacity,561*capacity/2,ring_rows);
    }
    GGML_ASSERT(stream == st);
}

__device__ int slot(int p) { return p<128 ? p : 128+p%512; }

// Pair channels 32 apart for vector loads without changing dot-product order.
// Ring and attention tiles share the layout, the encoder still sees natural order.
__device__ int paired_column(int d) { return (d&~63)+2*(d%32)+d%64/32; }

// A fresh graph or replay can append, reset, or resume from a restored checkpoint.
__global__ void write_rows(const float *data, size_t stride, const int64_t *pos, Cache base, int streams, Scratch *s) {
    int i=blockIdx.x, d=threadIdx.x;
    int64_t index=pos[i];
    int capacity=base.capacity;
    if (index<0 || index>=int64_t(capacity)*streams) {
        if (!d) {
            s->physical[i]=0;
            atomicAdd(s->stats+3,1ULL);
        }
        return;
    }
    // SET_ROWS uses flat physical indexes even when attention uses a view of
    // one stream. Each stream has a private Q4 allocation of capacity rows.
    int stream_id=index/capacity, p=index%capacity;
    Cache cache=base.at(stream_id);
    if (!d && p<s->saved_rows[stream_id]) __trap();
    if (!d) {
        s->physical[i]=stream_id;
        if (!i || pos[i-1]/capacity!=stream_id) {
            cache.counters[1]=p;
        } else if (pos[i-1]+1!=index) atomicAdd(s->stats+3,1ULL);
        if (i+1==gridDim.x || pos[i+1]/capacity!=stream_id) cache.counters[0]=p+1;
    }
    cache.ring[slot(p)*512+paired_column(d)]=BF(data[stride*i+d]);
}

// K/V views start at the lowest active physical stream. The other rows
// need not be adjacent. Read the actual SET_ROWS destinations on every
// graph replay, even when the number of active sessions stays constant.
__global__ void plan(Cache k,Cache v,int rows,int streams,int mask_rows,int limit,Scratch *s) {
    int t=threadIdx.x;
    int first=0,end=0,start=0,active=0;
    int base=max_streams;
    for(int j=0;j<streams;j++) base=min(base,s->physical[j*rows]);
    int stream_id=0;
    if(t<streams) {
        stream_id=s->physical[t*rows]-base;
        Cache key=k.at(stream_id),value=v.at(stream_id);
        end=key.counters[0];
        first=end-rows;
        bool valid=end==value.counters[0] && first>=0 && end<=k.capacity && end<=mask_rows &&
                   key.counters[1]==first && value.counters[1]==first;
        int previous=key.counters[2], delta=previous-first;
        if (first<s->saved_rows[s->physical[t*rows]]) __trap();
        if (first>0 && delta!=0) {
            // The raw 512-row ring covers the visible 256-row tail, up to
            // 127 rejected tokens, and 128 new rows. A closed block spanning
            // the rejected suffix cannot be read while incomplete. Re-encode
            // it as soon as it closes again.
            valid=valid && delta>0 && delta<=limit && previous==value.counters[2] &&
                  first>key.counters[3] && first>value.counters[3];
            if (valid) {
                atomicAdd(s->stats+6,Counter(delta));
                atomicAdd(s->stats+7,Counter(2*max(0,previous/16-max(8,first/16))));
            }
        }
        if(!valid) atomicAdd(s->stats+3,1ULL);
        key.counters[3]=value.counters[3]=first;
        key.counters[2]=value.counters[2]=end;
        start=max(8,first/16);
        active=valid?2*max(0,end/16-start):0;
    }
    if (t<32) {
        int scan=active;
        #pragma unroll
        for(int j=1;j<max_streams;j*=2) {
            int prev=__shfl_up_sync(mask,scan,j);
            if(t>=j) scan+=prev;
        }
        if(t==max_streams-1) {
            s->list[0]=scan;
            s->stats[2]+=scan;
            s->stats[4]+=rows*streams;
            if(rows==1) s->stats[5]+=streams;
        }
        for(int j=0;j<active;j++) {
            int i=scan-active+j;
            s->list[1+i]=i;
            s->block_stream[i]=stream_id;
            s->block_index[i]=start+j/2;
        }
    }
    __shared__ int lengths[max_streams];
    if(t<streams) lengths[t]=first;
    __syncthreads();
    if(t<rows*streams) {
        if(s->physical[t]!=s->physical[(t/rows)*rows]) atomicAdd(s->stats+3,1ULL);
        s->stream_id[t]=s->physical[t]-base;
        s->visible[t]=lengths[t/rows]+t%rows+1;
    }
}

__global__ void stage(Cache k,Cache v,Scratch *s) {
    int t=threadIdx.x, i=blockIdx.x, j=i/16;
    if (j>=s->list[0]) return;
    int src=slot(s->block_index[j]*16+i%16)*512+(j%2)*256+paired_column(t);
    s->raw_k[i*256+t]=k.at(s->block_stream[j]).ring[src];
    s->raw_v[i*256+t]=v.at(s->block_stream[j]).ring[src];
}

__global__ void publish(Cache k,Cache v,Scratch *s) {
    int j=blockIdx.x, t=threadIdx.x;
    if(j>=s->list[0]) return;
    Cache dst=(j%2?v:k).at(s->block_stream[j]);
    int b=s->block_index[j];
    // Transpose each 64-byte code and mean group into 16 words. A warp
    // reads its four 32-channel stripes with one coalesced word load.
    // The encoder, scale refit, representation size and codebook are unchanged.
    const unsigned char *src=reinterpret_cast<const unsigned char *>(s->codes+j*1024);
    for(int i=t;i<1024;i+=256) {
        int pos=(i/16)*64+(i%16);
        unsigned a=src[pos],b1=src[pos+16],c=src[pos+32],d=src[pos+48];
        dst.codes[b*1024+i]=a|(b1<<8)|(c<<16)|(d<<24);
    }
    if(t<64) {
        dst.scales[b*64+t]=s->scales[j*64+t];
        const unsigned char *m=s->means+j*256+(t/16)*64+(t%16);
        unsigned a=m[0],b1=m[16],c=m[32],d=m[48];
        reinterpret_cast<unsigned *>(dst.means+b*256)[t]=a|(b1<<8)|(c<<16)|(d<<24);
    }
    if(t<4) dst.mus[b*4+t]=s->mus[j*4+t];
}

static void encode(cudaStream_t st,Cache k,Cache v,int n,int streams,int mask_rows,Scratch *s) {
    int blocks=streams*2*((n+15)/16), rows=blocks*64;
    // Checkpoint restoration moves the cursor. Disable speculative suffix rollback.
    plan<<<1,128,0,st>>>(k,v,n,streams,mask_rows,0,s);
    stage<<<blocks*16,256,0,st>>>(k,v,s);
    residuals<<<blocks*4,512,0,st>>>(s->raw_k,s->raw_v,s->list,s->residual,s->sd,s->means,s->mus);
    viterbi_kernel<4,true,64><<<rows/4,128,4*WARP_SMEM+2048,st>>>(
        nullptr,s->residual,s->sd,d_lut,d_words,s->temp,s->gain,rows,rows,rows,rows,nullptr,nullptr,s->list);
    scatter<<<blocks*4,256,0,st>>>(s->list,s->temp,s->gain,s->codes,s->scales);
    refit_scales<<<rows/4,128,0,st>>>(s->raw_k,s->raw_v,s->codes,s->scales,s->means,s->mus,s->stats,s->list);
    publish<<<blocks,256,0,st>>>(k,v,s);
}

// Each CTA records 1024 mask bits and a count. Compaction uses the count
// prefix to write the exact sorted index list without scanning all 128K
// positions in a single CTA or synchronizing on the host.
__global__ void ballots(const half *values,int n,size_t stride,Scratch *s) {
    int row=blockIdx.y, t=threadIdx.x, count=0;
    int stripe=row*stripes+blockIdx.x;
    __shared__ int counts[8];
    #pragma unroll
    for(int i=0;i<4;i++) {
        int p=blockIdx.x*1024+t+i*256;
        unsigned bits=__ballot_sync(mask,p<n && float(values[row*stride+p])==0);
        if(!(t%32)) {
            s->votes[stripe*32+i*8+t/32]=bits;
            count+=__popc(bits);
        }
    }
    if(!(t%32)) counts[t/32]=count;
    __syncthreads();
    if (t<32) {
        int total=__reduce_add_sync(mask,t<8?counts[t]:0);
        if(!t) s->totals[stripe]=total;
    }
}

__global__ void positions(Scratch *s) {
    int row=blockIdx.y, t=threadIdx.x, lane=t%32, warp=t/32;
    int prior=0;
    for(int i=lane; i<blockIdx.x; i+=32) prior+=s->totals[row*stripes+i];
    int base=__reduce_add_sync(mask,prior);
    unsigned own=s->votes[(row*stripes+blockIdx.x)*32+lane];
    int count=__popc(own), scan=count;
    #pragma unroll
    for(int j=1;j<32;j*=2) {
        int prev=__shfl_up_sync(mask,scan,j);
        if(lane>=j) scan+=prev;
    }
    if (blockIdx.x+1==gridDim.x && t==31) {
        int total=base+scan;
        s->counts[row]=min(width,total);
        if (!total || total>width) atomicAdd(s->stats+3,1ULL);
    }
    #pragma unroll
    for(int w=warp;w<32;w+=8) {
        unsigned bits=__shfl_sync(mask,own,w);
        int start=base+__shfl_sync(mask,scan-count,w);
        if (bits&(1u<<lane)) {
            int idx=start+__popc(bits&((1u<<lane)-1));
            int p=blockIdx.x*1024+w*32+lane;
            if(idx>=width || p>=s->visible[row]) atomicAdd(s->stats+3,1ULL);
            else s->indices[row*width+idx]=p;
        }
    }
}

__device__ __forceinline__ void unpack(int p,int j,Cache cache,BF *keys,BF *values,const __half *table) {
    int lane=threadIdx.x%32,role=threadIdx.x/32%4;
    int row=p*4+role,block=p/16*4+role;
    unsigned bits=cache.codes[row*16+lane/2];
    unsigned means=reinterpret_cast<unsigned *>(cache.means)[block*16+lane/2];
    float scale=cache.scales[row], mean=cache.mus[block];
    // A 10-bit trellis code crosses into the following byte. At the
    // last byte of a stripe, the following byte belongs to the next stripe.
    unsigned extra=__shfl_sync(mask,bits,(lane+2)&31);
    if(lane>=30) extra=__funnelshift_r(extra,extra,8);
    float x[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        unsigned word=((bits>>(i*8))&255)|((extra>>(i*8))<<8);
        int id=(word>>(4*(lane&1)))&1023;
        int mu=(means>>(8*i+4*(lane&1)))&15;
        x[i]=(float(table[id])*scale+(mu-8)*mean)*signs[32*i+lane];
    }
    // Each butterfly applies a unit sign before the addition. Its fused
    // operation is exact for the multiplication and preserves the sum order.
    #pragma unroll
    for (int n=1;n<32;n*=2) {
        float sign=lane&n?-1.f:1.f;
        #pragma unroll
        for(int i=0;i<4;i++) x[i]=fmaf(x[i],sign,__shfl_xor_sync(mask,x[i],n));
    }
    float a=x[0]+x[1], b=x[0]-x[1], c=x[2]+x[3], d=x[2]-x[3];
    x[0]=a+c; x[1]=b+d; x[2]=a-c; x[3]=b-d;
    BF *dst=(role<2?keys:values)+j*256+128*(role%2);
    #pragma unroll
    for(int i=0;i<2;i++) reinterpret_cast<__nv_bfloat162 *>(dst)[lane+32*i]=
        __floats2bfloat162_rn(x[2*i],x[2*i+1]);
}

// One CTA consumes 64 positions for a KV head and its eight queries. Decode
// each key and value once into shared memory, retaining the original BF16
// reconstruction, FP32 dot products, and ascending-order value accumulation.
__global__ void grouped_attention(Cache k,Cache v,const float *q,size_t sq,size_t sh,float scale,
                                  int offset,Scratch *s) {
    int chunk=blockIdx.x, head=blockIdx.y, r=blockIdx.z, row=offset+r;
    int n=min(64,s->counts[row]-chunk*64);
    if(n<=0) return;
    int stream_id=s->stream_id[row];
    Cache packed=(head?v:k).at(stream_id);
    int t=threadIdx.x, lane=t%32, warp=t/32, h=warp/2, member=t%128;
    extern __shared__ __align__(16) unsigned char scratch[];
    BF *keys=reinterpret_cast<BF *>(scratch), *values=keys+64*256;
    __shared__ float scores[8][64];
    __shared__ __half table[1024];
    reinterpret_cast<half2 *>(table)[t]=reinterpret_cast<const half2 *>(lut)[t];
    __syncthreads();
    int cut=boundary(s->visible[row]);
    const int *positions=s->indices+row*width+chunk*64;
    int first=positions[0],last=positions[n-1];
    if(first>=128 && first<cut && !t) atomicAdd(s->stats+1,1ULL);
    if(first>=128 && last<cut && n==64) {
        #pragma unroll 2
        for(int j=t/128;j<64;j+=4) unpack(positions[j],j,packed,keys,values,table);
    } else {
        for(int j=t/128;j<n;j+=4) {
            int p=positions[j];
            if(p>=128 && p<cut) {
                unpack(p,j,packed,keys,values,table);
            } else {
                const BF *raw=(member<64?k:v).at(stream_id).ring+slot(p)*512+head*256;
                reinterpret_cast<uint2 *>((member<64?keys:values)+j*256)[member%64]=
                    reinterpret_cast<const uint2 *>(raw)[member%64];
            }
        }
    }
    // The last sparse tile can be short. Zero pad it so the fixed-size
    // dot and value loops are safe; masked scores contribute zero below.
    for(int j=n+t/128;j<64;j+=4) {
        reinterpret_cast<uint2 *>((member<64?keys:values)+j*256)[member%64]=make_uint2(0u,0u);
    }
    float query[8];
    #pragma unroll
    for(int j=0;j<8;j++) query[j]=q[row*sq+(head*8+h)*sh+lane+j*32];
    __syncthreads();
    float *score=scores[h];
    #pragma unroll 8
    for(int j=warp%2;j<64;j+=2) {
        float dot=0;
        #pragma unroll
        for(int i=0;i<4;i++) {
            auto p=__bfloat1622float2(reinterpret_cast<__nv_bfloat162 *>(keys+j*256)[lane+i*32]);
            dot+=query[2*i]*p.x;
            dot+=query[2*i+1]*p.y;
        }
        float x=sum_warp(dot)*scale;
        if(!lane) score[j]=x;
    }
    __syncthreads();
    float *out=s->partial+(((r+head*tile)*8+h)*groups+chunk)*258;
    if(!(warp%2)) {
        float x=fmaxf(lane<n?score[lane]:-INFINITY,lane+32<n?score[lane+32]:-INFINITY);
        for (int j=16;j;j>>=1) x=fmaxf(x,__shfl_xor_sync(mask,x,j));
        float a=lane<n?expf(score[lane]-x):0, b=lane+32<n?expf(score[lane+32]-x):0;
        score[lane]=a;
        score[lane+32]=b;
        float weight=sum_warp(a+b);
        if(!lane) {out[256]=x;out[257]=weight;}
    }
    __syncthreads();
    float value[4]={};
    #pragma unroll 16
    for(int j=0;j<64;j++) {
        #pragma unroll
        for(int d=0;d<2;d++) {
            auto p=__bfloat1622float2(reinterpret_cast<__nv_bfloat162 *>(values+j*256)[t%64+d*64]);
            value[2*d]+=score[j]*p.x;
            value[2*d+1]+=score[j]*p.y;
        }
    }
    #pragma unroll
    for(int d=0;d<4;d++) out[lane+(warp%2)*64+(d%2)*32+(d/2)*128]=value[d];
}

__global__ void combine(float *dst,int offset,Scratch *s,Counter *stats) {
    int r=blockIdx.y,head=blockIdx.x/8,h=blockIdx.x%8,d=threadIdx.x;
    int n=(s->counts[offset+r]+63)/64;
    const float *p=s->partial+((r+head*tile)*8+h)*groups*258;
    // CTA-wide peak is exact under reordering for finite scores. The sums
    // and value FMAs below retain the reference's ascending chunk order.
    __shared__ float coeff[groups], denom;
    if(d<32) {
        float peak=d<n?p[d*258+256]:-INFINITY;
        if (!d && n>32) peak=fmaxf(peak,p[32*258+256]);
        for (int j=16;j;j>>=1) peak=fmaxf(peak,__shfl_xor_sync(mask,peak,j));
        if (d<n) coeff[d]=expf(p[d*258+256]-peak);
        if (!d && n>32) coeff[32]=expf(p[32*258+256]-peak);
        __syncwarp();
        if (!d) {
            float total=0;
            #pragma unroll 8
            for(int j=0;j<n;j++) total+=coeff[j]*p[j*258+257];
            denom=total;
        }
    }
    __syncthreads();
    float sum=denom, value=0;
    #pragma unroll 8
    for(int j=0;j<n;j++) value+=coeff[j]*p[j*258+d];
    float out=value/sum;
    if(!isfinite(out)) atomicAdd(stats+3,1ULL);
    dst[((offset+r)*16+head*8+h)*256+d]=out;
}

static void run(ggml_tensor *dst, cudaStream_t st) {
    const auto *q=dst->src[0], *k=dst->src[1], *v=dst->src[2], *m=dst->src[3];
    int streams=q->ne[3], per_stream=q->ne[1], n=per_stream*streams;
    GGML_ASSERT(n>0 && n<=128 && q->type==GGML_TYPE_F32 && q->ne[0]==256 &&
                q->ne[2]==16 && streams>0 && streams<=max_streams &&
                k->ne[2]==2 && v->ne[2]==2 && k->ne[3]==streams && v->ne[3]==streams &&
                m && m->type==GGML_TYPE_F16 && m->ne[3]==streams && m->ne[0]>=per_stream &&
                m->ne[0]<=capacity && m->ne[1]==per_stream && m->nb[0]==2 && dst->type==GGML_TYPE_F32 &&
                (streams==1 || (q->nb[3]==per_stream*q->nb[1] && m->nb[3]==per_stream*m->nb[1] &&
                   dst->nb[3]==per_stream*dst->nb[2] && k->nb[3]==capacity*288 && v->nb[3]==capacity*288)) &&
                dst->nb[2]==16*256*4 && dst->ne[1]==16);
    float params[3];
    memcpy(params,dst->op_params,sizeof(params));
    GGML_ASSERT(params[0]>0 && params[1]==0 && params[2]==0 && !dst->src[4]);
    Cache keys(k->data,capacity), values(v->data,capacity);
    encode(st,keys,values,per_stream,streams,m->ne[0],work);
    int stripes_n=(m->ne[0]+1023)/1024;
    ballots<<<dim3(stripes_n,n),256,0,st>>>(static_cast<half *>(m->data),m->ne[0],m->nb[1]/2,work);
    positions<<<dim3(stripes_n,n),256,0,st>>>(work);
    for(int offset=0;offset<n;offset+=tile) {
        int rows=std::min(tile,n-offset);
        int columns=std::min(width,int(m->ne[0]));
        grouped_attention<<<dim3((columns+63)/64,2,rows),512,tile_smem,st>>>(
            keys,values,static_cast<float *>(q->data),q->nb[1]/4,q->nb[2]/4,params[0],offset,work);
        combine<<<dim3(16,rows),256,0,st>>>(static_cast<float *>(dst->data),offset,work,work->stats);
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace p1_seal

#include "checkpoint.cuh"
#include "snapshot.cuh"

// The launcher selects the P1 graph and one visible CUDA device.
void ggml_cuda_op_set_rows(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    using namespace p1_seal;
    const auto *x=dst->src[0], *idx=dst->src[1];
    if (checkpoint::enabled() && dst->type == GGML_TYPE_Q4_0 &&
            (dst->ne[0] == 128 || dst->ne[0] == 256 || dst->ne[0] == 512)) {
        init(ctx.stream());
        checkpoint::register_cache(dst);
        if (dst->ne[0] != 512) checkpoint::guard_qsa(dst);
    }
    if(dst->type!=GGML_TYPE_Q4_0 || dst->ne[0]!=512) {
        static auto next=reinterpret_cast<decltype(&ggml_cuda_op_set_rows)>(
            dlsym(RTLD_NEXT,"_Z21ggml_cuda_op_set_rowsR25ggml_backend_cuda_contextP11ggml_tensor"));
        GGML_ASSERT(next);
        return next(ctx,dst);
    }
    auto st=ctx.stream();
    init(st);
    int n=x->ne[1];
    int streams=dst->ne[1]/capacity;
    GGML_ASSERT(streams>0 && streams<=max_streams && dst->ne[1]==streams*capacity && dst->nb[1]==288 && n>0 && n<=128 &&
                x->ne[0]==512 && x->ne[2]==1 && idx->type==GGML_TYPE_I64);
    Cache c(dst->data,capacity);
    GGML_ASSERT(x->type==GGML_TYPE_F32);
    write_rows<<<n,512,0,st>>>(static_cast<float *>(x->data),x->nb[1]/4,
                               static_cast<int64_t *>(idx->data),c,streams,work);
}

extern "C" void p1_sealkv_attention(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    GGML_ASSERT(dst->src[1]->type==GGML_TYPE_Q4_0 && dst->src[2]->type==GGML_TYPE_Q4_0);
    p1_seal::init(ctx.stream());
    p1_seal::run(dst,ctx.stream());
}

// The pinned ggml scheduler copies host inputs to CUDA immediately before
// its graph launch. A canonical eight-stream decode can generate three of
// these inputs from the eight contiguous pool lengths. Other shapes retain
// their ordinary CPU construction and transfer.
namespace p1_seal {
struct PoolLayout {
    int edge[9], stride, n, sentinel, dummy;
};
struct PoolTransfer {
    PoolLayout layout;
    const void *src[3];
    void *dst[3];
    int width[3], height[3];
    size_t bytes[3];
    unsigned pending;
    bool active, proved, skip_host;
    int steps, audits, hits[3];
};
static thread_local PoolTransfer tx;

static bool disjoint(const void *a, size_t na, const void *b, size_t nb) {
    uintptr_t x=reinterpret_cast<uintptr_t>(a), y=reinterpret_cast<uintptr_t>(b);
    return x<y ? y-x>=na : x-y>=nb;
}

static bool pool_tensor(const ggml_tensor *p, int kind, int w, int h) {
    return p && p->buffer && p->data && p->type==(kind==2 ? GGML_TYPE_F16 : GGML_TYPE_I32) &&
           p->ne[0]==w && p->ne[1]==h && p->ne[2]==1 && p->ne[3]==1 && ggml_is_contiguous(p);
}

__global__ void generate_pool(int kind, PoolLayout d, void *out) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=d.n) return;
    if(kind==2) {
        int r=blockIdx.y;
        static_cast<half *>(out)[d.n*r+i]=half(i>=d.edge[r] && i<d.edge[r+1] ? 0.f:-INFINITY);
        return;
    }
    int r=0;
    #pragma unroll
    for(int j=1;j<=8;j++) r+=(i>=d.edge[j]);
    int base=4*(i-d.edge[r]);
    if(kind==0) {
        static_cast<int *>(out)[i]=r==8 ? d.dummy : r*d.stride+base+3;
    } else {
        int x=d.sentinel;
        static_cast<int4 *>(out)[i]=r==8 ? make_int4(x,x,x,x) : make_int4(base,base+1,base+2,base+3);
    }
}
} // namespace p1_seal

extern "C" bool p1_kpool_plan(const ggml_tensor *cells, const ggml_tensor *idx, const ggml_tensor *mask,
                              const int *counts, int stride, int sentinel, int dummy) {
    using namespace p1_seal;
    // An unobserved transport cannot be trusted. Keep generating the host
    // inputs until the scheduler has delivered all three verified copies.
    if(tx.active) {
        GGML_ASSERT(!tx.skip_host);
        tx.active=false;
        tx.proved=false;
    }
    if(getenv("P1_DISABLE_POOL_TRANSPORT") || !work || !stream || stride!=capacity ||
       sentinel>capacity || sentinel<=0 || dummy<0 || dummy>=stride || !cells ||
       cells->ne[0]<4096 || cells->ne[0]>max_streams*max_capacity/4 || cells->ne[0]%64) return false;
    int n=cells->ne[0];
    const ggml_tensor *src[]={cells,idx,mask};
    int w[]={n,4,n}, h[]={1,n,8};
    for(int i=0;i<3;i++) {
        if(!pool_tensor(src[i],i,w[i],h[i]) || src[i]->op!=GGML_OP_NONE ||
           !(src[i]->flags & GGML_TENSOR_FLAG_INPUT) || !ggml_backend_buffer_is_host(src[i]->buffer)) return false;
        for(int j=0;j<i;j++) {
            if(!disjoint(src[i]->data,ggml_nbytes(src[i]),src[j]->data,ggml_nbytes(src[j]))) return false;
        }
    }
    PoolLayout d={};
    d.stride=stride; d.n=n; d.sentinel=sentinel; d.dummy=dummy;
    for(int i=0;i<8;i++) {
        if(counts[i]<0 || counts[i]>stride/4) return false;
        d.edge[i+1]=d.edge[i]+counts[i];
    }
    // A larger padding interval reduces CUDA graph recapture. Only the live
    // ranges read the cache. The tail remains masked and uses the dummy slot.
    if(d.edge[8]>=n || n-d.edge[8]>2048) return false;
    for(int i=0;i<3;i++) {
        tx.width[i]=w[i]; tx.height[i]=h[i]; tx.bytes[i]=ggml_nbytes(src[i]);
        tx.src[i]=src[i]->data; tx.dst[i]=nullptr;
    }
    tx.layout=d;
    tx.pending=7;
    tx.active=true;
    tx.skip_host=tx.proved && !getenv("P1_POOL_AUDIT");
    tx.steps++;
    return tx.skip_host;
}

extern "C" void ggml_backend_tensor_set_async(ggml_backend_t backend, ggml_tensor *dst, const void *data,
                                              size_t offset, size_t size) {
    using namespace p1_seal;
    if(tx.active) for(int i=0;i<3;i++) {
        if(!disjoint(data,size,tx.src[i],tx.bytes[i])) {
            bool ok=(tx.pending & (1u<<i)) && data==tx.src[i] && offset==0 && size==tx.bytes[i] &&
                    pool_tensor(dst,i,tx.width[i],tx.height[i]) && !ggml_backend_buffer_is_host(dst->buffer) &&
                    ggml_backend_is_cuda(backend) && static_cast<ggml_backend_cuda_context *>(backend->context)->stream()==stream &&
                    (i!=1 || reinterpret_cast<uintptr_t>(dst->data)%alignof(int4)==0);
            for(int j=0;ok && j<3;j++) {
                if(tx.dst[j] && !disjoint(tx.dst[j],tx.bytes[j],dst->data,size)) ok=false;
            }
            if(!ok) {
                // A new route cannot consume an uninitialized host buffer.
                GGML_ASSERT(!tx.skip_host);
                tx.active=false;
                tx.proved=false;
                break;
            }
            tx.dst[i]=dst->data;
            generate_pool<<<dim3((tx.layout.n+255)/256,i==2?8:1),256,0,stream>>>(i,tx.layout,dst->data);
            CUDA_CHECK(cudaGetLastError());
            if(!tx.skip_host) {
                std::vector<unsigned char> result(size);
                CUDA_CHECK(cudaMemcpyAsync(result.data(),dst->data,size,cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                GGML_ASSERT(!memcmp(data,result.data(),size));
            }
            tx.hits[i]++;
            tx.pending &= ~(1u<<i);
            return;
        }
    }
    static auto next=reinterpret_cast<decltype(&ggml_backend_tensor_set_async)>(
        dlsym(RTLD_NEXT,"ggml_backend_tensor_set_async"));
    GGML_ASSERT(next);
    next(backend,dst,data,offset,size);
}

extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, ggml_cgraph *graph) {
    using namespace p1_seal;
    if (checkpoint::enabled()) {
        for (const auto & cp : checkpoint::snapshots.slot) {
            checkpoint::require(!cp.pending, "missing suffix removal before graph");
        }
    }
    if(tx.active && ggml_backend_is_cuda(backend)) {
        bool complete=!tx.pending && static_cast<ggml_backend_cuda_context *>(backend->context)->stream()==stream;
        GGML_ASSERT(complete || !tx.skip_host);
        if(complete && !tx.skip_host) tx.audits++;
        tx.proved=complete;
        tx.active=false;
    }
    static auto next=reinterpret_cast<decltype(&ggml_backend_graph_compute_async)>(
        dlsym(RTLD_NEXT,"ggml_backend_graph_compute_async"));
    GGML_ASSERT(next);
    return next(backend,graph);
}

// Reading counters after the request keeps all synchronization out of capture.
extern "C" void llama_free(struct llama_context *ctx) {
    using namespace p1_seal;
    static auto next=reinterpret_cast<decltype(&llama_free)>(dlsym(RTLD_NEXT,"llama_free"));
    GGML_ASSERT(next);
    if (work && ctx) {
        GGML_ASSERT(!tx.active || !tx.skip_host);
        fprintf(stderr,"P1 pool transport steps=%d audits=%d generated_cells=%d generated_indices=%d generated_mask=%d\n",
                tx.steps,tx.audits,tx.hits[0],tx.hits[1],tx.hits[2]);
        tx={};
        Counter stats[8];
        CUDA_CHECK(cudaMemcpy(stats,work->stats,sizeof(stats),cudaMemcpyDeviceToHost));
        fprintf(stderr,"P1 SealKV stats accepts=%llu reads=%llu blocks=%llu errors=%llu rows=%llu decode=%llu\n",
                stats[0],stats[1],stats[2],stats[3],stats[4],stats[5]);
        GGML_ASSERT(!stats[3]);
        checkpoint::finish(ctx);
        CUDA_CHECK(cudaFree(work));
        work=nullptr;
        stream=nullptr;
        capacity=default_capacity;
        pending_pool=nullptr;
    }
    next(ctx);
}

// 128-dimensional pooled QSA keys. One warp per row; each lane unpacks
// two adjacent Q4_0 bytes into the corresponding low and high nibble halves.
namespace p1_seal {
__global__ void pooled_rows(const block_q4_0 *pool, const int *index, float *dst, int rows) {
    int r=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if(r>=rows) return;
    const block_q4_0 *src=pool+index[r]*8+lane/8;
    float scale=src->d;
    unsigned bits=reinterpret_cast<const uint16_t *>(src->qs)[lane%8];
    float *out=dst+r*128+(lane/8)*32+(lane%8)*2;
    for (int j=0;j<2;j++) {
        int v=(bits>>(8*j))&255;
        out[j]=((v&15)-8)*scale;
        out[j+16]=((v>>4)-8)*scale;
    }
}
} // namespace p1_seal

void ggml_cuda_op_get_rows(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto *p=dst->src[0],*ids=dst->src[1];
    if(p->type==GGML_TYPE_Q4_0 && p->ne[0]==128 && p->nb[1]==8*sizeof(block_q4_0) &&
       p->ne[2]==1 && p->ne[3]==1 && ids->type==GGML_TYPE_I32 && ggml_is_contiguous(ids) &&
       ids->ne[0]==ggml_nelements(ids) && dst->type==GGML_TYPE_F32 && ggml_is_contiguous(dst)) {
        int n=ids->ne[0];
        // In this pinned graph the pooled GET_ROWS result feeds only an
        // indexer through a reshape. Snapshot its indices before the planner
        // can recycle them. Q4 rows belong to the persistent cache. The mask
        // consumes votes only after indexer scoring has finished.
        constexpr auto prefix="cache_idx_k_l";
        if(n>p1_seal::default_capacity/4 && n%64==0 && n<=p1_seal::max_streams*p1_seal::max_capacity/4 &&
           p->view_offs==4*sizeof(block_q4_0) && p->view_src && !strncmp(p->name,prefix,strlen(prefix)) &&
           p->ne[1]==p1_seal::capacity*p1_seal::max_streams && ids->op==GGML_OP_NONE) {
            p1_seal::init(ctx.stream());
            GGML_ASSERT(!p1_seal::pending_pool);
            p1_seal::pending_pool=dst;
            CUDA_CHECK(cudaMemcpyAsync(p1_seal::work->votes,ids->data,n*sizeof(int),
                                       cudaMemcpyDeviceToDevice,ctx.stream()));
            return;
        }
        p1_seal::pooled_rows<<<(n+7)/8,256,0,ctx.stream()>>>(
            static_cast<const block_q4_0 *>(p->data),static_cast<const int *>(ids->data),
            static_cast<float *>(dst->data),n);
        return;
    }
    static auto next=reinterpret_cast<decltype(&ggml_cuda_op_get_rows)>(
        dlsym(RTLD_NEXT,"_Z21ggml_cuda_op_get_rowsR25ggml_backend_cuda_contextP11ggml_tensor"));
    GGML_ASSERT(next);
    next(ctx,dst);
}

namespace p1_seal {
// QSA top-512 across disjoint score rows. Typical eight-turn prefixes
// occupy only a fraction of each row. Clip the scans to the live span
// after locating it, with exact lower-column tie handling on the final pass.
__global__ __launch_bounds__(1024) void qsa_rank(const float *scores,int cols,int *dst) {
    constexpr int threads=1024;
    int row=blockIdx.x, t=threadIdx.x, lane=t%32, warp=t/32;
    scores+=row*cols;
    dst+=row*512;
    __shared__ unsigned hist[8][256];
    __shared__ int lo,hi,rank,offset[32],counter,live;
    __shared__ unsigned prefix;
    if(!t) {
        lo=cols; hi=-1; rank=512; prefix=0; counter=0; live=0;
    }
    __syncthreads();
    int first=cols,last=-1,count=0;
    for(int i=t*4;i<cols;i+=threads*4) {
        float4 v=reinterpret_cast<const float4 *>(scores)[i/4];
        unsigned c=(v.x>-INFINITY)+(v.y>-INFINITY)+(v.z>-INFINITY)+(v.w>-INFINITY);
        if(c) { first=min(first,i); last=i+3; count+=c; }
    }
    first=__reduce_min_sync(mask,first);
    last=__reduce_max_sync(mask,last);
    count=__reduce_add_sync(mask,count);
    if(!lane && count) { atomicMin(&lo,first); atomicMax(&hi,last); atomicAdd(&live,count); }
    __syncthreads();
    if(live<=512) {
        // Fill with the lowest masked columns, matching the original radix tie break.
        // The first 512 columns always contain at least 512-live masked keys.
        for(int i=lo+t;i<=hi;i+=threads)
            if(scores[i]>-INFINITY) dst[atomicAdd(&counter,1)]=i;
        unsigned dead=__ballot_sync(mask,t<512 && !(scores[t]>-INFINITY));
        if(!lane) offset[warp]=__popc(dead);
        __syncthreads();
        int prior=__reduce_add_sync(mask,lane<warp?offset[lane]:0);
        int idx=live+prior+__popc(dead&((1u<<lane)-1));
        if(((dead>>lane)&1) && idx<512) dst[idx]=t;
        return;
    }
    int start=lo&~31, end=hi+1;
    #pragma unroll 1
    for(int shift=24;shift>=0;shift-=8) {
        hist[t/256][t%256]=0;
        hist[4+t/256][t%256]=0;
        unsigned before=prefix;
        int k=rank;
        __syncthreads();
        unsigned bits=0xffffff00u<<shift;
        for(int i=start+t;i<end;i+=threads) {
            unsigned key=__float_as_uint(scores[i]);
            key^=(0u-(key>>31))|0x80000000u;
            if((key&bits)==before) {
                unsigned bin=(key>>shift)&255;
                unsigned peers=__match_any_sync(__activemask(),bin);
                if(lane==__ffs(peers)-1) atomicAdd(&hist[warp%8][bin],__popc(peers));
            }
        }
        __syncthreads();
        int sum=0,num=0;
        if(t<256) {
            #pragma unroll
            for(int i=0;i<8;i++) num+=hist[i][255-t];
            sum=num;
            #pragma unroll
            for(int j=1;j<32;j*=2) {
                int n=__shfl_up_sync(mask,sum,j);
                if(lane>=j) sum+=n;
            }
            if(lane==31) offset[warp]=sum;
        }
        __syncthreads();
        if(t<256) {
            #pragma unroll
            for(int j=0;j<7;j++) if(warp>j) sum+=offset[j];
            if(sum>=k && sum-num<k) {
                prefix=before|(unsigned(255-t)<<shift);
                rank=k-(sum-num);
            }
        }
        __syncthreads();
    }
    unsigned target=prefix;
    int wcols=((end-start+1023)/1024)*32;
    start+=warp*wcols;
    end=min(end,start+wcols);
    int ties=0;
    for(int i=start+lane;i<end;i+=32) {
        unsigned k=__float_as_uint(scores[i]);
        k^=(0u-(k>>31))|0x80000000u;
        if(k>target) dst[atomicAdd(&counter,1)]=i;
        ties+=k==target;
    }
    ties=__reduce_add_sync(mask,ties);
    if(!lane) offset[warp]=ties;
    __syncthreads();
    int pos=__reduce_add_sync(mask,lane<warp?offset[lane]:0);
    for(int i=start; i<end && pos<rank && ties; i+=32) {
        int c=i+lane;
        unsigned k=c<end ? __float_as_uint(scores[c]):0;
        k^=(0u-(k>>31))|0x80000000u;
        unsigned bits=__ballot_sync(mask,c<end && k==target);
        int r=pos+__popc(bits&((1u<<lane)-1));
        if((bits>>lane)&1u && r<rank) dst[512-rank+r]=c;
        pos+=__popc(bits);
    }
}
} // namespace p1_seal

extern "C" bool p1_qsa_topk(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto *scores=dst->src[0];
    // Restrict this specialization to the pinned QSA indexer's radix path.
    // Smaller inputs use the fork's sort, larger inputs use its multiblock radix.
    int cols=scores->ne[0], rows=ggml_nrows(scores);
    if(scores->op!=GGML_OP_LIGHTNING_INDEXER || cols<=4096 || cols>32768 || cols%4 ||
       scores->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_I32 || rows<4 || dst->ne[0]!=512 ||
       !ggml_is_contiguous(scores) || !ggml_is_contiguous(dst)) return false;
    p1_seal::qsa_rank<<<rows,1024,0,ctx.stream()>>>(static_cast<const float *>(scores->data),cols,
                                                 static_cast<int *>(dst->data));
    return true;
}

namespace p1_seal {
// The pinned eight-query tile rounds pooled keys to F16 before its FP32
// dot products. Preserve its per-channel order and only skip a whole warp
// if every key it scores belongs to a masked sequence or padding.
__global__ void sparse_pool_score(const float *Q,const block_q4_0 *pool,const int *ids,
                                 const float *W,const half *M,float *dst,int cols) {
    int t=threadIdx.x,lane=t%32,row=t/32;
    int start=blockIdx.x*64;
    __shared__ half2 keys[64][65];
    __shared__ float2 queries[4][8][64];
    int i=start+lane;
    int token=row;
    const half *mask_row=M+token*cols;
    float m0=mask_row[i],m1=mask_row[i+32];
    bool visible=__any_sync(mask,m0>-INFINITY || m1>-INFINITY);
    if(visible) {
        #pragma unroll
        for(int h=0;h<4;h++) {
            float4 q=reinterpret_cast<const float4 *>(Q)[token*128+h*32+lane];
            queries[h][row][lane*2]=make_float2(q.x,q.y);
            queries[h][row][lane*2+1]=make_float2(q.z,q.w);
        }
    }
    #pragma unroll 4
    for(int r=row;r<64;r+=8) {
        const block_q4_0 *p=pool+8*ids[start+r]+lane/8;
        float d=p->d;
        unsigned bits=reinterpret_cast<const uint16_t *>(p->qs)[lane%8];
        int col=(lane/8)*16+lane%8;
        float a=int(bits&15)-8,b=int((bits>>8)&15)-8;
        float c=int((bits>>4)&15)-8,e=int((bits>>12)&15)-8;
        keys[r][col]=__floats2half2_rn(a*d,b*d);
        keys[r][col+8]=__floats2half2_rn(c*d,e*d);
    }
    __syncthreads();
    float x=0,y=0;
    if(visible) {
        float dot[4][2]={};
        #pragma unroll 8
        for(int c=0;c<64;c++) {
            float2 a=__half22float2(keys[lane][c]),b=__half22float2(keys[lane+32][c]);
            #pragma unroll
            for(int h=0;h<4;h++) {
                float2 q=queries[h][row][c];
                dot[h][0]=fmaf(q.y,a.y,fmaf(q.x,a.x,dot[h][0]));
                dot[h][1]=fmaf(q.y,b.y,fmaf(q.x,b.x,dot[h][1]));
            }
        }
        #pragma unroll
        for(int h=0;h<4;h++) {
            float w=W[token*4+h];
            x=fmaf(fmaxf(0.f,dot[h][0]),w,x);
            y=fmaf(fmaxf(0.f,dot[h][1]),w,y);
        }
    }
    dst[token*cols+i]=x+m0;
    dst[token*cols+i+32]=y+m1;
}
} // namespace p1_seal

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context &ctx,ggml_tensor *dst) {
    using namespace p1_seal;
    if(pending_pool) {
        const auto *q=dst->src[0],*k=dst->src[1],*w=dst->src[2],*m=dst->src[3];
        GGML_ASSERT(k->src[0]==pending_pool && k->data==pending_pool->data &&
                    k->op==GGML_OP_RESHAPE && ctx.stream()==stream);
        int cols=pending_pool->ne[1];
        auto *pool=static_cast<const block_q4_0 *>(pending_pool->src[0]->data);
        const int *ids=reinterpret_cast<const int *>(work->votes);
        pending_pool=nullptr;
        if(m && q->type==GGML_TYPE_F32 && q->ne[0]==128 && q->ne[1]==4 && q->ne[2]==8 &&
           q->ne[3]==1 && ggml_is_contiguous(q) && k->ne[2]==cols &&
           w->type==GGML_TYPE_F32 && w->ne[0]==4 && w->ne[1]==8 && ggml_is_contiguous(w) &&
           m->type==GGML_TYPE_F16 && m->ne[0]==cols && m->ne[1]==8 && ggml_is_contiguous(m) &&
           dst->type==GGML_TYPE_F32 && dst->ne[0]==cols && dst->ne[1]==8 && ggml_is_contiguous(dst)) {
            sparse_pool_score<<<cols/64,256,0,ctx.stream()>>>(
                static_cast<const float *>(q->data),pool,ids,static_cast<const float *>(w->data),
                static_cast<const half *>(m->data),static_cast<float *>(dst->data),cols);
            return;
        }
        // A shorter decode uses the original FP32 vector kernel and larger
        // batches share materialized keys across their eight-token tiles.
        pooled_rows<<<(cols+7)/8,256,0,ctx.stream()>>>(pool,ids,static_cast<float *>(k->data),cols);
    }
    static auto next=reinterpret_cast<decltype(&ggml_cuda_lightning_indexer)>(
        dlsym(RTLD_NEXT,"_Z27ggml_cuda_lightning_indexerR25ggml_backend_cuda_contextP11ggml_tensor"));
    GGML_ASSERT(next);
    next(ctx,dst);
}
