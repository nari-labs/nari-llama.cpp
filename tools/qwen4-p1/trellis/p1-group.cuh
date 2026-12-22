// Matrix group members share the same 2048-component input, with independent pre-scales.
__global__ void p1_prepare_group(const float * x, const __grid_constant__ PrepMulti p, int* counters, int count,
                                 int64_t stride) {
    constexpr int B = 2048, threads = 512;
    const int m = blockIdx.x;
    const int row = blockIdx.y;
    if (row == 0) clear_counters(counters, count);
    __shared__ float tile[B/32][33];
    tq::rht_row_stages<B, threads>(x + row*stride, nullptr, p.pre[m], 0, tile);
    const int lane = threadIdx.x % 32;
    const int w = threadIdx.x / 32;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = tile[4*w+i][lane] * 0.02209708691207961f;
    prep_block<float>(v,row,w,1,nullptr,0,p.s16[m],p.xf[m],p.xs[m]);
}
