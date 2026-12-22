// A router view can have wider strides than its eight selected experts.
__device__ __forceinline__ int p1_slot_id(const int32_t *ids, int slot, int64_t stride) {
    return ids[(slot / 8) * stride + slot % 8];
}

// A valid list starts at its lowest slot. A descending pair (255, 254)
// is impossible even if all 256 slots are in use. Four 255s are valid.
constexpr uint32_t P1_FOLLOWER = 0xfffffeffu;

// One warp finds up to P1_TWIN slots using the same expert. Group members
// share the packed decode but have independent input rows, scales, and outputs.
// Position 4 is unused padding in each slot's first prepared scale record
// (only 0, 8 and 2:3 are live).
__device__ __forceinline__ void p1_partners(const int32_t *ids, int u, int expert, float *xs, int64_t stride = 8) {
    if (gridDim.y <= 8 || blockIdx.x != 0) return;
    const int lane = threadIdx.x % 32;
    if (P1_SLOT_LIMIT > 64 && gridDim.y > 64) {
        // Verification only. Count earlier matches to identify each group
        // leader, then fill the remaining bytes with its next members.
        uint32_t packed = u * 0x01010101u;
        int rank = 0, count = 1;
        for (int base = 0; base < gridDim.y; base += 32) {
            const int v = base + lane;
            uint32_t mask = __ballot_sync(0xffffffffu, v < gridDim.y && p1_slot_id(ids, v, stride) == expert);
            if (lane != 0) continue;
            if (base + 32 <= u) {
                rank += __popc(mask);
                continue;
            }
            if (base <= u) {
                const uint32_t self = 1u << (u % 32);
                rank += __popc(mask & (self - 1));
                mask &= ~(self | (self - 1));
            }
            while (mask && count < P1_TWIN) {
                const uint32_t member = base + __ffs(mask) - 1;
                packed ^= (member ^ u) << (8 * count++);
                mask &= mask - 1;
            }
        }
        if (lane == 0) reinterpret_cast<uint32_t*>(xs)[4] = rank % P1_TWIN ? P1_FOLLOWER : packed;
        return;
    }
    const uint32_t lo = __ballot_sync(0xffffffffu, lane < gridDim.y && p1_slot_id(ids, lane, stride) == expert);
    const uint32_t hi = __ballot_sync(0xffffffffu, lane + 32 < gridDim.y && p1_slot_id(ids, lane + 32, stride) == expert);
    if (lane != 0) return;
    const uint64_t same = (uint64_t(hi) << 32) | lo;
    const uint64_t before = (1ull << u) - 1;
    uint64_t later = same & ~(before | (1ull << u));
    uint32_t packed = u;
#pragma unroll
    for (int i = 1; i < P1_TWIN; ++i) {
        const uint32_t member = later ? __ffsll(later) - 1 : u;
        packed |= member << (i * 8);
        later &= later - 1;
    }
    if (__popcll(same & before) % P1_TWIN != 0) packed = P1_FOLLOWER;
    reinterpret_cast<uint32_t*>(xs)[4] = packed;
}
