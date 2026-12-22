// Loader tests compile the real route.cpp and substitute only the GPU
// executor and its dependencies. No CUDA software or model is loaded.
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

using cudaError_t = int;
using cudaStream_t = int;
constexpr int cudaSuccess = 0;
constexpr unsigned cudaStreamNonBlocking = 1;
extern "C" cudaError_t cudaStreamCreateWithFlags(cudaStream_t *, unsigned);

struct ggml_backend_cuda_context {
    int route = 0;
};

#if defined(STOCK)
extern "C" int invoke_stream(unsigned flags) {
    int id = 0;
    return cudaStreamCreateWithFlags(&id, flags) ? 99 : id;
}
extern "C" bool ggml_backend_is_cuda() { return false; }
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &ctx, ggml_tensor *) { ctx.route = 1; }
extern "C" void p1_sealkv_attention(ggml_backend_cuda_context &, ggml_tensor *) __attribute__((weak));
extern "C" int invoke_flash(ggml_tensor *t, bool packed) {
    ggml_backend_cuda_context ctx;
    if (packed && p1_sealkv_attention) p1_sealkv_attention(ctx, t);
    else ggml_cuda_flash_attn_ext(ctx, t);
    return ctx.route;
}
#elif defined(SEAL)
extern "C" void p1_sealkv_indirect_rows() {}
extern "C" void p1_sealkv_attention(ggml_backend_cuda_context &ctx, ggml_tensor *) { ctx.route = 2; }
#elif defined(CPU)
unsigned short ggml_table_gelu_f16[65536];
#elif defined(BASE)
extern "C" cudaError_t cudaStreamCreateWithFlags(cudaStream_t *id, unsigned flags) {
    *id = 10 + int(flags);
    return cudaSuccess;
}
extern "C" ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t, ggml_cgraph *) {
    return GGML_STATUS_FAILED;
}
#elif defined(MTMD)
extern "C" ggml_status mtmd_batch_encode() {
    return ggml_backend_sched_graph_compute(nullptr, nullptr);
}
#elif defined(EXECUTOR)
cudaError_t cudaDeviceGetStreamPriorityRange(int *low, int *high) {
    *low = 0;
    *high = std::getenv("NO_PRIORITY") ? 0 : -5;
    return cudaSuccess;
}
cudaError_t cudaStreamCreateWithPriority(cudaStream_t *id, unsigned flags, int priority) {
    *id = priority;
    return flags != cudaStreamNonBlocking;
}
#include "priority.cuh"
int p1_qwen3vl_cuda(ggml_backend_sched_t, ggml_cgraph *) {
    if (std::getenv("UNSUPPORTED_MEDIA")) return 0;
    return std::getenv("BAD_SIZE") ? 65 : 64;
}
#else
extern "C" int invoke_stream(unsigned);
extern "C" int invoke_flash(ggml_tensor *, bool);
extern "C" ggml_status mtmd_batch_encode();
int main() {
    ggml_tensor t{};
    t.ne[0] = std::getenv("BAD_FLASH") ? 72 : 256;
    setenv("UNSUPPORTED_MEDIA", "1", 1);
    if (mtmd_batch_encode() != GGML_STATUS_FAILED) return 5;
    unsetenv("UNSUPPORTED_MEDIA");
    for (int i = 0; i < 2; ++i) {
        int id = 0;
        if (cudaStreamCreateWithFlags(&id, cudaStreamNonBlocking) || id != 11 ||
            invoke_stream(0) != 10 || invoke_stream(cudaStreamNonBlocking) != -5)
            return 4;
        if (invoke_flash(&t, true) != 2 || invoke_flash(&t, false) != 1 ||
            ggml_backend_sched_graph_compute(nullptr, nullptr) != GGML_STATUS_FAILED)
            return 2;
        if (mtmd_batch_encode() != GGML_STATUS_SUCCESS)
            return 3;
    }
    std::puts("PASS");
}
#endif
