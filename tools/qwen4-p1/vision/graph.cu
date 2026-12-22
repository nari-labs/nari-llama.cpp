// Execute the scheduled single-device Qwen3-VL graph on its own stream.
// ggml has already allocated and aliased the buffers and populated the
// host inputs. We stage exactly two graph inputs, the normalized pixels
// and rotary positions, into the scheduler's device copies. No weights are copied, repacked or owned by this overlay.
#include "ggml-backend.h"
#include "attention.cuh"
#include "priority.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

namespace {

[[noreturn]] void fail(const char *reason, int line) {
    std::fprintf(stderr, "P1 vision CUDA refused %s line=%d errors=1\n", reason, line);
    std::abort();
}
#define REQUIRE(condition) do { if (!(condition)) fail(#condition, __LINE__); } while (0)
#define CUDA(call) do { const auto e = (call); if (e != cudaSuccess) fail(cudaGetErrorString(e), __LINE__); } while (0)

float param(const ggml_tensor *t, int i) {
    float x;
    std::memcpy(&x, t->op_params+i, sizeof(x));
    return x;
}

bool shape(const ggml_tensor *t, ggml_type type, int a, int b = 1, int c = 1, int d = 1) {
    return t && t->type == type && t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == d;
}

void device_tensor(const ggml_tensor *t) {
    REQUIRE(t && t->data && t->buffer && !std::strcmp(ggml_backend_buffer_name(t->buffer), "CUDA0"));
}

bool matrix(const ggml_tensor *t, int n) {
    return shape(t, GGML_TYPE_F32, width, n)
        || shape(t, GGML_TYPE_F32, 3456, n)
        || shape(t, GGML_TYPE_F32, 4304, n)
        || shape(t, GGML_TYPE_F32, 4608, n/4)
        || shape(t, GGML_TYPE_F32, 2048, n/4);
}

// Trigonometric and GELU tables are input-independent. Match the host
// math library and the existing ggml table without reading device data.
struct Workspace {
    cudaStream_t stream{};
    half *lut{};
    float2 *trig{};
    std::vector<float2> host;
    const int limit;

    explicit Workspace(int extent) : host(18*extent), limit(extent) {
        const auto *table = static_cast<const uint16_t *>(dlsym(RTLD_DEFAULT, "ggml_table_gelu_f16"));
        REQUIRE(table && table[0x3c00] != 0);
        const float ratio = powf(10000.f, -2.f/36.f);
        for (int p = 0; p < extent; ++p) {
            float theta = float(p);
            for (int j = 0; j < 18; ++j) {
                host[p*18+j] = make_float2(cosf(theta), sinf(theta));
                theta *= ratio;
            }
        }
        // A low-priority, nonblocking stream leaves other sessions' streams
        // independent. Use the stream-ordered pool to avoid device-wide free.
        int low, high;
        CUDA(cudaDeviceGetStreamPriorityRange(&low, &high));
        CUDA(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, low));
        CUDA(cudaMallocAsync(&lut, 65536*sizeof(half), stream));
        CUDA(cudaMallocAsync(&trig, host.size()*sizeof(float2), stream));
        CUDA(cudaMemcpyAsync(lut, table, 65536*sizeof(half), cudaMemcpyHostToDevice, stream));
        CUDA(cudaMemcpyAsync(trig, host.data(), host.size()*sizeof(float2), cudaMemcpyHostToDevice, stream));
    }

    ~Workspace() {
        CUDA(cudaFreeAsync(lut, stream));
        CUDA(cudaFreeAsync(trig, stream));
        CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaStreamDestroy(stream));
    }
};

void upload(const ggml_tensor *host, const ggml_tensor *device, cudaStream_t stream) {
    REQUIRE(host && device && host->data && host->buffer && (host->flags & GGML_TENSOR_FLAG_INPUT));
    REQUIRE(ggml_are_same_shape(host,device) && host->type == device->type);
    REQUIRE(ggml_is_contiguous(host) && ggml_is_contiguous(device));
    if (host == device) return;
    REQUIRE(ggml_backend_buffer_is_host(host->buffer));
    CUDA(cudaMemcpyAsync(device->data, host->data, ggml_nbytes(host), cudaMemcpyHostToDevice, stream));
}

void evaluate(ggml_tensor *t, int w, int h, const Workspace &work) {
    const int n = w*h;
    const auto *a = t->src[0], *b = t->src[1], *c = t->src[2];
    const auto stream = work.stream;
    REQUIRE(a);
    if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE) {
        REQUIRE(t->view_src && t->data == static_cast<char *>(t->view_src->data) + t->view_offs);
        return;
    }
    const int size = ggml_nelements(t);
    const int blocks = (size+255)/256;
    const auto *x = static_cast<const float *>(a->data);
    auto *out = static_cast<float *>(t->data);
    REQUIRE(size > 0 && ggml_is_contiguous(t));
    REQUIRE(t->type == GGML_TYPE_F32 || t->op == GGML_OP_IM2COL || t->op == GGML_OP_CPY);
    switch (t->op) {
        case GGML_OP_IM2COL:
            REQUIRE(shape(a, GGML_TYPE_F16, 16,16,3,width) && shape(b, GGML_TYPE_F32, 16*w,16*h,3));
            REQUIRE(shape(t, GGML_TYPE_F16, 768,w,h) && ggml_is_contiguous(b));
            REQUIRE(t->op_params[0] == 16 && t->op_params[1] == 16 && !t->op_params[2] && !t->op_params[3]
                    && t->op_params[4] == 1 && t->op_params[5] == 1);
            patches<<<blocks,256,0,stream>>>(static_cast<half *>(t->data), static_cast<float *>(b->data), w, h);
            break;
        case GGML_OP_CONT:
        case GGML_OP_CPY: {
            REQUIRE(ggml_nelements(a) == size && a->type == GGML_TYPE_F32);
            const Strides strides{int(a->ne[0]), int(a->ne[1]), int(a->ne[2]),
                int(a->nb[0]/4), int(a->nb[1]/4), int(a->nb[2]/4), int(a->nb[3]/4)};
            if (t->op == GGML_OP_CPY) {
                REQUIRE(shape(t, GGML_TYPE_F16,72,n,16));
                contiguous<<<blocks,256,0,stream>>>(static_cast<half *>(t->data), x, size, strides);
            } else {
                contiguous<<<blocks,256,0,stream>>>(out, x, size, strides);
            }
            break;
        }
        case GGML_OP_UPSCALE:
            REQUIRE(t->op_params[0] == (GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS));
            REQUIRE(shape(a, GGML_TYPE_F32, 48,48,width) && shape(t, GGML_TYPE_F32, w,h,width));
            REQUIRE(a->nb[0] == 4*width && a->nb[1] == 4*width*48 && a->nb[2] == 4);
            interpolate<<<blocks,256,0,stream>>>(out, x, w, h);
            break;
        case GGML_OP_ADD:
        case GGML_OP_MUL:
            REQUIRE(b && ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_are_same_shape(t,a));
            REQUIRE(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32);
            REQUIRE(ggml_are_same_shape(a,b) || shape(b, GGML_TYPE_F32, t->ne[0]));
            binary<<<blocks,256,0,stream>>>(out, x, static_cast<float *>(b->data), size, ggml_nelements(b),
                                           t->op == GGML_OP_MUL);
            break;
        case GGML_OP_NORM:
            REQUIRE(shape(a, GGML_TYPE_F32, width,n) && ggml_is_contiguous(a) && ggml_are_same_shape(a,t));
            REQUIRE(param(t,0) > 0.f);
            norm<<<n,128,0,stream>>>(out, x, param(t,0));
            break;
        case GGML_OP_ROPE:
            REQUIRE(shape(a, GGML_TYPE_F32, 72,16,n) && ggml_are_same_shape(a,t));
            REQUIRE(a->nb[0] == 4 && a->nb[1] == 288 && a->nb[2] == 4*3456);
            REQUIRE(shape(b, GGML_TYPE_I32,4*n) && ggml_is_contiguous(b) && !c);
            REQUIRE(t->op_params[1] == 36 && t->op_params[2] == GGML_ROPE_TYPE_VISION && !t->op_params[15]);
            REQUIRE(param(t,5) == 10000.f && param(t,6) == 1.f && param(t,7) == 0.f && param(t,8) == 1.f);
            for (int i = 11; i < 15; ++i) REQUIRE(t->op_params[i] == 18);
            rotate<<<(size/2+255)/256,256,0,stream>>>(out, x, static_cast<int *>(b->data), work.trig, n, work.limit);
            break;
        case GGML_OP_UNARY:
            REQUIRE(ggml_get_unary_op(t) == GGML_UNARY_OP_GELU && matrix(a,n));
            REQUIRE(ggml_is_contiguous(a) && ggml_are_same_shape(a,t));
            gelu<<<blocks,256,0,stream>>>(out, x, work.lut, size);
            break;
        case GGML_OP_MUL_MAT: {
            const int m = t->ne[0], cols = t->ne[1], k = a->ne[0];
            REQUIRE(shape(t, GGML_TYPE_F32, m,cols) && shape(a, GGML_TYPE_F16, k,m) && k%16 == 0);
            REQUIRE(b && ggml_is_contiguous(a) && ggml_is_contiguous(b));
            const dim3 grid((m+31)/32, (cols+15)/16);
            const auto *lhs = static_cast<const half *>(a->data);
            if (b->type == GGML_TYPE_F16) {
                REQUIRE(m == n && cols == width && k == 768 && shape(b, GGML_TYPE_F16, k,cols));
                product<<<grid,128,0,stream>>>(out, lhs, static_cast<half *>(b->data), m, cols, k);
            } else {
                REQUIRE(shape(b, GGML_TYPE_F32, k,cols) && matrix(t,n) && matrix(b,n));
                product<<<grid,128,0,stream>>>(out, lhs, static_cast<float *>(b->data), m, cols, k);
            }
            break;
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            REQUIRE(shape(t, GGML_TYPE_F32,72,16,n) && shape(a, GGML_TYPE_F32,72,n,16));
            REQUIRE(shape(b, GGML_TYPE_F16,72,n,16) && shape(c, GGML_TYPE_F16,72,n,16));
            REQUIRE(a->nb[0] == 4 && a->nb[1] == 4*width && a->nb[2] == 4*72);
            REQUIRE(ggml_is_contiguous(b) && ggml_is_contiguous(c));
            for (int i = 3; i < GGML_MAX_SRC; ++i) REQUIRE(!t->src[i]);
            const float s = param(t,0);
            REQUIRE(s == 1.f/sqrtf(72.f) && !param(t,1) && !param(t,2));
            auto *k = static_cast<half *>(b->data), *v = static_cast<half *>(c->data);
            if (n < 64) short_attention<<<dim3(n,16),32,0,stream>>>(out, x, k, v, n, s);
            else attention<<<dim3((n+qrows-1)/qrows,16),256,0,stream>>>(out, x, k, v, n, s);
            break;
        }
        default:
            fail(ggml_op_desc(t), __LINE__);
    }
    CUDA(cudaPeekAtLastError());
}

} // namespace

int p1_qwen3vl_cuda(ggml_backend_sched_t sched, ggml_cgraph *graph) {
    REQUIRE(sched && graph && ggml_backend_sched_get_n_splits(sched) == 1);
    const auto *raw = ggml_graph_get_tensor(graph, "inp_raw");
    REQUIRE(raw);
    // Reject unsupported media geometry before dispatch. A bad request must
    // release only its own slot, without aborting other active sessions.
    if (raw->ne[0] % 32 || raw->ne[1] % 32) return 0;
    const int w = raw->ne[0]/16, h = raw->ne[1]/16;
    if (w < 2 || h < 2 || int64_t(w)*h < 32 || int64_t(w)*h > 16384) return 0;
    const int n = w*h, nodes = ggml_graph_n_nodes(graph);
    REQUIRE(nodes == (w == 48 && h == 48 ? 818 : 823));
    REQUIRE(shape(ggml_graph_node(graph,-1), GGML_TYPE_F32,2048,n/4));
    int counts[GGML_OP_COUNT] = {};
    const ggml_tensor *pixels = nullptr, *positions = nullptr;
    for (int i = 0; i < nodes; ++i) {
        auto *t = ggml_graph_node(graph,i);
        device_tensor(t);
        for (auto *src : t->src) if (src) device_tensor(src);
        REQUIRE(unsigned(t->op) < GGML_OP_COUNT);
        ++counts[t->op];
        if (t->op == GGML_OP_IM2COL) {
            REQUIRE(!pixels || pixels == t->src[1]);
            pixels = t->src[1];
        } else if (t->op == GGML_OP_ROPE) {
            REQUIRE(!positions || positions == t->src[1]);
            positions = t->src[1];
        }
    }
    REQUIRE(counts[GGML_OP_FLASH_ATTN_EXT] == 27 && counts[GGML_OP_MUL_MAT] == 112);
    REQUIRE(counts[GGML_OP_ROPE] == 54 && counts[GGML_OP_NORM] == 55);
    REQUIRE(counts[GGML_OP_IM2COL] == 2 && counts[GGML_OP_UNARY] == 28);
    REQUIRE(counts[GGML_OP_UPSCALE] == (w == 48 && h == 48 ? 0 : 1));
    Workspace work(std::max(w,h));
    upload(raw, pixels, work.stream);
    upload(ggml_graph_get_tensor(graph,"positions"), positions, work.stream);
    int fences = 0;
    for (int i = 0; i < nodes; ++i) {
        auto *node = ggml_graph_node(graph,i);
        evaluate(node, w, h, work);
        // Bound queued image work during text batch shape changes. A
        // device-wide synchronization here would also wait for text.
        if (node->op == GGML_OP_FLASH_ATTN_EXT || !std::strncmp(node->name, "layer_out-", 10)) {
            CUDA(cudaStreamSynchronize(work.stream));
            ++fences;
        }
    }
    REQUIRE(fences == projector_fences);
    return n;
}
