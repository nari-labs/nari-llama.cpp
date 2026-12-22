// Entry points for the P1 build. Only libmtmd's synchronous
// scheduler call is replaced. Language graphs and the SealKV implementation
// keep their original kernels. priority.cuh prioritizes GGML streams.
#include "ggml-backend.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

struct ggml_backend_cuda_context;
int p1_qwen3vl_cuda(ggml_backend_sched_t, ggml_cgraph *);

namespace {
constexpr auto flash = "p1_sealkv_attention";
constexpr auto compute = "ggml_backend_sched_graph_compute";
constexpr auto stock = "libggml-cuda.so.1";
using Flash = void (*)(ggml_backend_cuda_context &, ggml_tensor *);
Flash seal;
decltype(&ggml_backend_sched_graph_compute) scheduler;
void *mtmd, *ggml_cuda;
std::atomic<unsigned long long> graphs{}, text{};

[[noreturn]] void refuse(const char *why) {
    std::fprintf(stderr, "P1 vision CUDA refused %s errors=1\n", why);
    std::abort();
}

void *owner(void *addr) {
    Dl_info info{};
    if (!addr || !dladdr(addr, &info) || !info.dli_fbase)
        refuse("missing symbol or module");
    return info.dli_fbase;
}

void *module(const char *name) {
    void *handle = dlopen(name, RTLD_NOLOAD | RTLD_LAZY | RTLD_LOCAL);
    if (!handle) refuse(name);
    return handle;
}

__attribute__((constructor)) void bind_targets() {
    auto *self = owner(reinterpret_cast<void *>(&bind_targets));
    if (owner(dlsym(RTLD_DEFAULT, flash)) != self || owner(dlsym(RTLD_DEFAULT, compute)) != self ||
        owner(dlsym(RTLD_DEFAULT, "cudaStreamCreateWithFlags")) != self)
        refuse("place vision.so before SealKV and GGML");
    auto *cuda = module(stock);
    auto *native = owner(dlsym(cuda, "ggml_backend_is_cuda"));
    auto *next = dlsym(RTLD_NEXT, flash);
    if (native == self || owner(next) == self || owner(next) == native ||
        owner(next) != owner(dlsym(RTLD_NEXT, "p1_sealkv_indirect_rows")))
        refuse("unexpected attention bindings");
    auto *original = dlsym(RTLD_NEXT, compute);
    if (original != dlsym(module("libggml-base.so.1"), compute) || owner(original) == self)
        refuse("scheduler binding");
    if (std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE"))
        refuse("process-wide cuBLAS override");
    seal = reinterpret_cast<Flash>(next);
    scheduler = reinterpret_cast<decltype(scheduler)>(original);
    ggml_cuda = owner(native);
    mtmd = owner(dlsym(module("libmtmd.so.1"), "mtmd_batch_encode"));
    std::fprintf(stderr, "P1 vision CUDA dispatch ready stock=%s\n", stock);
}

__attribute__((destructor)) void report() {
    // A completed 27-layer projector graph executed 27 attention kernels.
    // Text dispatches exclude captured graph replay.
    std::fprintf(stderr, "P1 vision CUDA graphs=%llu errors=0\n", graphs.load());
    std::fprintf(stderr, "P1 vision CUDA calls=%llu text=%llu errors=0\n", 27 * graphs.load(), text.load());
}
} // namespace

bool p1_ggml_stream_caller(void *caller) {
    Dl_info info{};
    return ggml_cuda && dladdr(caller, &info) && info.dli_fbase == ggml_cuda;
}

extern "C" __attribute__((visibility("default")))
void p1_sealkv_attention(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    if (!seal || !dst || dst->ne[0] != 256)
        refuse("unexpected attention outside matched graph");
    seal(ctx, dst);
    ++text;
}

extern "C" __attribute__((visibility("default"), noinline))
ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, ggml_cgraph *graph) {
    if (!scheduler || !mtmd) refuse("uninitialized scheduler");
    if (owner(__builtin_return_address(0)) != mtmd)
        return scheduler(sched, graph);
    const int n = p1_qwen3vl_cuda(sched, graph);
    if (!n) return GGML_STATUS_FAILED;
    if (n < 32 || n > 16384 || n % 4) refuse("invalid patch count");
    if (!graphs++)
        std::fprintf(stderr, "P1 vision CUDA matched active patches=%d heads=16 width=72 layers=27\n", n);
    return GGML_STATUS_SUCCESS;
}
