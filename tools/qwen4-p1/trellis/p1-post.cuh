struct P1Side {
    float *y;
    const float *post;
    int n, first;
};
struct P1Sides {
    P1Side side[8];
    int count = 0, total = 0;
    void add(float *y, int n, const float *post, int block) {
        side[count++] = {y, post, n, total};
        total += n / block;
    }
};
template <int B, int T>
__global__ __launch_bounds__(T) void p1_post(const __grid_constant__ P1Sides group, float norm) {
    int m = 0;
#pragma unroll
    for (int i = 1; i < 8; ++i)
        if (i < group.count && blockIdx.x >= group.side[i].first)
            m = i;
    const auto &p = group.side[m];
    const int base = B * (blockIdx.x - p.first);
    float *y = p.y + blockIdx.y * p.n + base;
    const float *post = p.post + base;
    __shared__ float tile[B / 32][33];
    float pv[B / T];
#pragma unroll
    for (int i = 0; i < B / T; ++i)
        pv[i] = post[threadIdx.x + i * T];
    tq::rht_row_stages<B, T>(y, nullptr, (const float *)nullptr, 0, tile);
#pragma unroll
    for (int i = 0; i < B / T; ++i) {
        const int k = threadIdx.x + i * T;
        y[k] = tile[k / 32][threadIdx.x % 32] * norm * pv[i];
    }
}
static bool p1_supported(int b) { return b == 512 || b == 1024 || b == 2048 || b == 4096; }
static void p1_apply(const P1Sides &group, int block, int rows, cudaStream_t stream) {
    const float norm = static_cast<float>(std::pow(static_cast<double>(block), -0.5));
    const dim3 grid(group.total, rows);
#define P1_APPLY(B, T)                                                                                                 \
    case B:                                                                                                            \
        p1_post<B, T><<<grid, T, 0, stream>>>(group, norm);                                                            \
        break
    switch (block) {
        P1_APPLY(512, 256);
        P1_APPLY(1024, 256);
        P1_APPLY(2048, 512);
        P1_APPLY(4096, 1024);
    }
#undef P1_APPLY
    CUDA_CHECK(cudaGetLastError());
}
