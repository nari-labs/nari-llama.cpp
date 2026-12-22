// Included after the CUDA runtime API or its CPU-only test double.
#pragma once

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

bool p1_ggml_stream_caller(void *caller);
constexpr int projector_fences = 2 * 27;

#ifndef __CUDA_ARCH__
// CUDA stream priority is a scheduling hint for pending blocks. Restrict it
// to direct nonblocking calls from the GGML CUDA library. The projector
// creates its own low-priority stream with cudaStreamCreateWithPriority.
extern "C" __attribute__((visibility("default"), noinline))
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *stream, unsigned flags) {
    static const auto original = reinterpret_cast<decltype(&cudaStreamCreateWithFlags)>(
        dlsym(RTLD_NEXT, "cudaStreamCreateWithFlags"));
    if (!original) {
        std::fprintf(stderr, "P1 vision CUDA refused missing stream creator errors=1\n");
        std::abort();
    }
    if (flags != cudaStreamNonBlocking || !p1_ggml_stream_caller(__builtin_return_address(0)))
        return original(stream, flags);

    int low, high;
    const auto status = cudaDeviceGetStreamPriorityRange(&low, &high);
    if (status != cudaSuccess) return status;
    if (high >= low) {
        std::fprintf(stderr, "P1 vision CUDA refused no priority range errors=1\n");
        std::abort();
    }
    const auto created = cudaStreamCreateWithPriority(stream, flags, high);
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (created == cudaSuccess && !reported.test_and_set())
        std::fprintf(stderr, "P1 vision CUDA streams text_priority=%d projector_priority=%d fences=%d\n",
                     high, low, projector_fences);
    return created;
}
#endif
