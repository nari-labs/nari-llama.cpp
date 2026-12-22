#pragma once
// Shared geometry used by both CUDA staging and the host tests.
#ifdef __CUDACC__
#define TAIL_HD __host__ __device__
#else
#define TAIL_HD
#endif
namespace p1_seal::tail {
constexpr int vectors_per_row = 64; // 512 BF16 values = 64 uint4 vectors
constexpr int cursor_vectors = 2;   // Four uint64_t counters
constexpr int limit = 255;
constexpr int stride = limit * vectors_per_row + cursor_vectors;
constexpr int ring_rows = 128 + 512;
TAIL_HD constexpr int low(int n) {
    // The first new query sees n + 1 rows. Round up to the next 32-row tile
    // before subtracting the 256-row aperture. Rows 0..127 never leave the
    // permanent prefix. At most 255 older rows remain mutable in the ring.
    int p = ((n + 32) & ~31) - 256;
    if (p < 128)
        p = 128;
    return p < n ? p : n;
}
TAIL_HD constexpr int vectors(int n) {
    return (n - low(n)) * vectors_per_row + cursor_vectors;
}
TAIL_HD constexpr int source(int n, int i) {
    int row = i / vectors_per_row;
    if (row == n - low(n))
        return vectors_per_row * ring_rows + i % vectors_per_row;
    return vectors_per_row * (128 + (low(n) + row) % 512) + i % vectors_per_row;
}
TAIL_HD constexpr bool allowed(int p, int rows, bool pooled) {
    // The QSA padding scatter writes only the pooled half of non-reps.
    return p >= rows || (pooled && p % 4 != 3);
}
} // namespace p1_seal::tail
#undef TAIL_HD
