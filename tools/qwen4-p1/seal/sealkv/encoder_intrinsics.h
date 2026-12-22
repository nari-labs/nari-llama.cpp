
// A row occupies one 32-lane subgroup on both Hopper and gfx1201.
#if defined(__HIP_PLATFORM_AMD__)
constexpr unsigned long long ROW_MASK = 0xffffffffull;
#else
constexpr unsigned ROW_MASK = 0xffffffffu;
#endif

__device__ __forceinline__ __half2 row_min2(__half2 a, __half2 b) {
#if defined(__HIP_PLATFORM_AMD__)
    return __halves2half2(__hmin(__low2half(a), __low2half(b)),
                          __hmin(__high2half(a), __high2half(b)));
#else
    return __hmin2(a, b);
#endif
}

__device__ __forceinline__ unsigned row_lt_mask(__half2 a, __half2 b) {
#if defined(__HIP_PLATFORM_AMD__)
    return (__hlt(__low2half(a), __low2half(b)) ? 0xffffu : 0u) |
           (__hlt(__high2half(a), __high2half(b)) ? 0xffff0000u : 0u);
#else
    return __hlt2_mask(a, b);
#endif
}

__device__ __forceinline__ __nv_bfloat16 row_bf16(float x) {
#if defined(__HIP_PLATFORM_AMD__)
    return __float2bfloat16(x);
#else
    return __float2bfloat16_rn(x);
#endif
}

__device__ __forceinline__ __half row_scale_half(float x, float scale) {
#if defined(__HIP_PLATFORM_AMD__)
    // gfx12 can fuse the multiply and narrowing conversion. The codec
    // rounds to FP32 before narrowing, including exact FP16 midpoints.
    float product;
    asm("v_mul_f32 %0, %1, %2" : "=v"(product) : "v"(x), "v"(scale));
    return __float2half_rn(product);
#else
    return __float2half_rn(x * scale);
#endif
}
