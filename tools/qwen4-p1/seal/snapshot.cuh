#pragma once

namespace p1_seal::checkpoint {
// This guard runs on replay as well as initial capture. A live checkpoint can
// lose an immutable row only if this build's linear-append contract is broken.
// A device trap suppresses the following scatter instead of returning stale KV.
__global__ void check_qsa(const int64_t *ids, int n, int cap, int slots, bool pooled, Scratch *s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int64_t index = ids[i];
    if (index < 0 || index >= int64_t(cap) * slots)
        __trap();
    int id = index / cap, p = index % cap;
    if (!tail::allowed(p, s->saved_rows[id], pooled))
        __trap();
}

static void guard_qsa(ggml_tensor *dst) {
    if (dst->ne[0] == 128)
        register_pool(dst);
    auto *ids = dst->src[1];
    require(ids && ids->type == GGML_TYPE_I64 && ggml_is_contiguous(ids) && ids->ne[0] == ggml_nelements(ids) &&
                ids->ne[0] > 0 && ids->ne[0] <= capacity * snapshots.slots && ids->ne[0] == dst->src[0]->ne[1],
            "unsupported QSA scatter indices");
    int n = ids->ne[0];
    check_qsa<<<(n + 127) / 128, 128, 0, stream>>>(static_cast<const int64_t *>(ids->data), n, capacity,
                                                   snapshots.slots, dst->ne[0] == 128, work);
    CUDA_CHECK(cudaGetLastError());
}

struct Rings {
    uint4 *base[2 * nlayers];
};
constexpr size_t snapshot_bytes = 2 * nlayers * tail::stride * sizeof(uint4);
static_assert(snapshot_bytes == 5223040 && tail::ring_rows == ring_rows);
__global__ void inspect(Rings rings, int current, int id, int floor, Scratch *s) {
    int i = threadIdx.x;
    if (i >= 2 * nlayers)
        return;
    auto *c = reinterpret_cast<const Counter *>(rings.base[i] + tail::vectors_per_row * tail::ring_rows);
    if (s->saved_rows[id] != floor || c[0] != current || c[2] != current || c[1] != c[3] || c[1] >= c[0] ||
        c[0] - c[1] > 128)
        atomicExch(s->stats + 3, 1ULL);
}

template <bool verify> __global__ void move_tail(Rings rings, uint4 *data, int rows, bool save, Scratch *s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tail::vectors(rows))
        return;
    int r = blockIdx.y;
    uint4 *saved = data + r * tail::stride + i;
    uint4 *live = rings.base[r] + tail::source(rows, i);
    if constexpr (verify) {
        uint4 x = *live, y = *saved;
        if (x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w)
            atomicExch(s->stats + 3, 1ULL);
    } else if (save) {
        *saved = *live;
    } else {
        *live = *saved;
    }
}

static void ok_stream() {
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    require(status == cudaStreamCaptureStatusNone, "cannot checkpoint during graph capture");
}
static void protect(int id, int rows) {
    ok_stream();
    CUDA_CHECK(cudaMemcpyAsync(work->saved_rows + id, &rows, sizeof(rows), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    snapshots.slot[id].protected_rows = rows;
}
static void check_status() {
    CUDA_CHECK(cudaGetLastError());
    Counter errors;
    CUDA_CHECK(cudaMemcpyAsync(&errors, work->stats + 3, sizeof(errors), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(!errors, "tail verification, cursor, or prior SealKV error");
}
// Snapshot the mutable raw ring suffix and cursors for all 20 K/V rings.
// Complete 16-row compressed blocks and 4-row QSA pools are immutable until
// invalidation. An incomplete block is regenerated on the next closure.
static void transfer(int id, bool saving, int current) {
    auto &s = snapshots;
    auto &cp = s.slot[id];
    ok_stream();
    require(cp.rows > 0 && current >= cp.rows && current <= capacity && tail::vectors(cp.rows) <= tail::stride &&
                (saving ? current == cp.rows : cp.rows == cp.protected_rows),
            "bad checkpoint extent");
    Rings rings{};
    int count = 0;
    for (const auto &a : s.all) {
        if (a.kind == 2)
            continue;
        Cache cache(a.base + id * a.bytes, capacity);
        require(count < 2 * nlayers && uintptr_t(cache.ring) % 16 == 0, "unexpected compact ring");
        rings.base[count++] = reinterpret_cast<uint4 *>(cache.ring);
    }
    require(count == 2 * nlayers, "missing K/V rings");
    // On restore, next() has synchronized the prior graph and restored only
    // recurrent state. All 20 attention cursors must still name current.
    inspect<<<1, 32, 0, stream>>>(rings, current, id, cp.protected_rows, work);
    check_status();
    if (saving && !cp.device)
        CUDA_CHECK(cudaMalloc(&cp.device, snapshot_bytes));
    require(cp.device, "missing tail snapshot");
    auto *saved = reinterpret_cast<uint4 *>(cp.device);
    dim3 grid((tail::vectors(cp.rows) + 255) / 256, 2 * nlayers);
    move_tail<false><<<grid, 256, 0, stream>>>(rings, saved, cp.rows, saving, work);
    move_tail<true><<<grid, 256, 0, stream>>>(rings, saved, cp.rows, saving, work);
    inspect<<<1, 32, 0, stream>>>(rings, cp.rows, id, cp.protected_rows, work);
    check_status();
    if (saving)
        protect(id, cp.rows);
}

} // namespace p1_seal::checkpoint
