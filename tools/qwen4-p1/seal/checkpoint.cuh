// Compact append-only checkpoints. One in-memory partial checkpoint per
// non-unified slot, one worker thread and one CUDA device per llama_context.
// P1 uses compact SoA storage: ordinary row serializers cannot save the tail.
#pragma once

#include <llama.h>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <atomic>

namespace p1_seal {
namespace checkpoint {
constexpr int nlayers = 10;
constexpr int nslabs = 3 * nlayers;
struct Allocation {
    uint8_t *base;
    size_t bytes;
    int kind; // 0/1 = compact SealKV buffers, 2 = raw and pooled QSA Q4_0
    int layer;
};
// The server stores a partial native checkpoint in a host blob. The ticket
// binds that exact blob and its recurrent payload to this slot's device tail.
// A second save supersedes the ticket, even when the allocator reuses a pointer.
struct Checkpoint {
    uint8_t *device;
    uint64_t identity;
    const uint8_t *blob;
    std::vector<uint8_t> recurrent;
    int rows, protected_rows;
    bool pending;
};
struct State {
    llama_context *owner;
    llama_memory_t memory;
    int slots, count, saves, restores;
    Allocation all[nslabs];
    bool pooled[40];
    Checkpoint slot[max_streams];
};
static thread_local State snapshots{};
static std::atomic<uint64_t> serial{1};
static bool enabled() {
    static const bool value = [] {
        const char *arg = std::getenv("P1_SEAL_REWIND");
        if (!arg)
            return false;
        GGML_ASSERT(!strcmp(arg, "1"));
        return true;
    }();
    return value;
}
static void require(bool ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "P1 SealKV rewind saves=%d restores=%d errors=1\n", snapshots.saves, snapshots.restores);
        GGML_ABORT("P1 SealKV refused checkpoint: %s", what);
    }
}

// Cache pointers refer to full, fixed per-layer allocations. Views used for
// gapped batches need not start at slot zero, so never register those views.
static void register_cache(ggml_tensor *dst) {
    if (!enabled() || dst->type != GGML_TYPE_Q4_0 || (dst->ne[0] != 512 && dst->ne[0] != 256))
        return;
    const auto *base = dst->view_src;
    require(base && dst->view_offs == 0 && base->data && base->data == dst->data && base->type == GGML_TYPE_Q4_0 &&
                base->ne[0] == dst->ne[0] && base->ne[1] == capacity && base->ne[2] >= 1 &&
                base->ne[2] <= max_streams && base->ne[3] == 1 && dst->ne[1] == capacity * base->ne[2] &&
                dst->ne[2] == 1 && dst->ne[3] == 1 && ggml_is_contiguous(dst) && ggml_is_contiguous(base),
            "not full contiguous slot backing");
    int kind = -1, layer = -1, consumed = 0;
    const char *prefix[] = {"cache_k_l%d%n", "cache_v_l%d%n", "cache_idx_k_l%d%n"};
    for (int j = 0; j < 3; j++) {
        if (sscanf(base->name, prefix[j], &layer, &consumed) == 1 && !base->name[consumed]) {
            kind = j;
            break;
        }
    }
    auto &s = snapshots;
    size_t bytes = size_t(capacity) * (kind == 2 ? 144 : 288);
    require(kind >= 0 && layer >= 0 && layer < 40 && (kind == 2) == (dst->ne[0] == 256) && base->nb[2] == bytes &&
                ggml_nbytes(base) == bytes * base->ne[2] && (!s.slots || s.slots == base->ne[2]),
            "unexpected layer, capacity, or shape");
    s.slots = base->ne[2];
    auto addr = static_cast<uint8_t *>(base->data);
    for (int i = 0; i < s.count; i++) {
        auto &a = s.all[i];
        if (a.layer == layer && a.kind == kind) {
            require(a.base == addr && a.bytes == bytes, "slot allocation changed");
            return;
        }
        uintptr_t x = reinterpret_cast<uintptr_t>(addr), y = reinterpret_cast<uintptr_t>(a.base);
        require(x < y ? y - x >= s.slots * bytes : x - y >= s.slots * a.bytes, "overlapping caches");
    }
    require(s.count < nslabs, "too many cache slabs");
    s.all[s.count++] = {addr, bytes, kind, layer};
}

static int position(llama_context *ctx, int id) {
    static auto get_mem = reinterpret_cast<decltype(&llama_get_memory)>(dlsym(RTLD_NEXT, "llama_get_memory"));
    static auto pmin =
        reinterpret_cast<decltype(&llama_memory_seq_pos_min)>(dlsym(RTLD_NEXT, "llama_memory_seq_pos_min"));
    static auto pmax =
        reinterpret_cast<decltype(&llama_memory_seq_pos_max)>(dlsym(RTLD_NEXT, "llama_memory_seq_pos_max"));
    auto &s = snapshots;
    require(ctx && work && stream && get_mem && pmin && pmax && s.count == nslabs && id >= 0 &&
                id < s.slots,
            "expected one live P1 context and 30 slabs");
    auto mem = get_mem(ctx);
    require(mem && (!s.owner || (s.owner == ctx && s.memory == mem)), "context changed");
    s.owner = ctx;
    s.memory = mem;
    int layers[40] = {};
    for (const auto &a : s.all)
        layers[a.layer] |= 1 << a.kind;
    for (int i = 0; i < 40; i++)
        require(!layers[i] || (layers[i] == 7 && s.pooled[i]), "incomplete K/V/QSA layer set");
    int last = pmax(mem, id);
    require(last >= 0 && last < capacity && pmin(mem, id) == last, "missing or ambiguous recurrent position");
    return last + 1;
}

static void register_pool(ggml_tensor *dst) {
    const auto *base = dst->view_src;
    auto &s = snapshots;
    require(base && base->ne[0] == 256 && base->ne[1] == capacity && base->ne[2] == s.slots && base->ne[3] == 1 &&
                base->data && dst->type == GGML_TYPE_Q4_0 && dst->ne[0] == 128 && dst->ne[1] == s.slots * capacity &&
                dst->ne[2] == 1 && dst->ne[3] == 1 && dst->view_offs == 72 && dst->nb[1] == 144 &&
                static_cast<uint8_t *>(base->data) + 72 == dst->data,
            "unexpected QSA pooled layout");
    for (int i = 0; i < s.count; i++) {
        const auto &a = s.all[i];
        if (a.base == base->data && a.kind == 2) {
            s.pooled[a.layer] = true;
            return;
        }
    }
    require(false, "unregistered QSA pool");
}

// Device operations are separate so a CPU test can substitute a stateful
// transport without changing the host checkpoint code.
static void protect(int id, int rows);
static void transfer(int id, bool saving, int current);

// A trim below the saved prefix, including a modality change or full reset,
// must release the write guards for this slot before it can be reused.
static void invalidate(llama_memory_t mem, int id, int p0) {
    auto &s = snapshots;
    if (!s.owner || mem != s.memory)
        return;
    for (int i = 0; i < s.slots; i++) {
        if (id >= 0 && id != i)
            continue;
        auto &cp = s.slot[i];
        if (cp.identity && p0 < cp.rows) {
            require(!cp.pending, "slot reset during checkpoint restore");
            cp.identity = 0;
            protect(i, 0);
        }
    }
}
static void finish(llama_context *ctx) {
    if (!enabled())
        return;
    auto &s = snapshots;
    require(!s.owner || s.owner == ctx, "wrong context at cleanup");
    for (auto &cp : s.slot) {
        require(!cp.pending, "restored checkpoint did not receive a matching suffix removal");
        if (cp.device)
            CUDA_CHECK(cudaFree(cp.device));
    }
    fprintf(stderr, "P1 SealKV rewind saves=%d restores=%d errors=0\n", s.saves, s.restores);
    s = State{};
}
} // namespace checkpoint
} // namespace p1_seal

extern "C" size_t llama_state_seq_get_size_ext(llama_context *ctx, int id, llama_state_seq_flags flags) {
    using namespace p1_seal::checkpoint;
    static auto next =
        reinterpret_cast<decltype(&llama_state_seq_get_size_ext)>(dlsym(RTLD_NEXT, "llama_state_seq_get_size_ext"));
    GGML_ASSERT(next);
    size_t n = next(ctx, id, flags);
    if (!enabled() || !n || flags == 0)
        return n;
    require(flags == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY && n <= SIZE_MAX - sizeof(uint64_t),
            "unsupported checkpoint mode");
    return n + sizeof(uint64_t);
}

extern "C" size_t llama_state_seq_get_data_ext(llama_context *ctx, uint8_t *dst, size_t n, int id,
                                               llama_state_seq_flags flags) {
    using namespace p1_seal::checkpoint;
    static auto next =
        reinterpret_cast<decltype(&llama_state_seq_get_data_ext)>(dlsym(RTLD_NEXT, "llama_state_seq_get_data_ext"));
    GGML_ASSERT(next);
    if (!enabled())
        return next(ctx, dst, n, id, flags);
    require(flags == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY && dst && n > sizeof(uint64_t),
            "partial host checkpoint required");
    size_t payload = n - sizeof(uint64_t);
    require(next(ctx, dst, payload, id, flags) == payload, "native save failed");
    int rows = position(ctx, id);
    auto &cp = snapshots.slot[id];
    require(!cp.pending, "save before suffix removal");
    cp.identity = serial.fetch_add(1);
    require(cp.identity != 0, "checkpoint ID exhausted");
    cp.rows = rows;
    cp.blob = dst;
    cp.recurrent.assign(dst, dst + payload);
    memcpy(dst + payload, &cp.identity, sizeof(cp.identity));
    transfer(id, true, rows);
    snapshots.saves++;
    fprintf(stderr, "P1 SealKV saved slot=%d rows=%d checkpoint=%llu\n", id, rows, (unsigned long long)cp.identity);
    return n;
}

extern "C" size_t llama_state_seq_set_data_ext(llama_context *ctx, const uint8_t *src, size_t n, int id,
                                               llama_state_seq_flags flags) {
    using namespace p1_seal::checkpoint;
    static auto next =
        reinterpret_cast<decltype(&llama_state_seq_set_data_ext)>(dlsym(RTLD_NEXT, "llama_state_seq_set_data_ext"));
    GGML_ASSERT(next);
    if (!enabled())
        return next(ctx, src, n, id, flags);
    require(flags == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY && src && n > sizeof(uint64_t),
            "partial host checkpoint required");
    int current = position(ctx, id);
    auto &cp = snapshots.slot[id];
    size_t payload = n - sizeof(uint64_t);
    uint64_t identity;
    memcpy(&identity, src + payload, sizeof(identity));
    require(!cp.pending && cp.identity && cp.identity == identity && cp.blob == src && cp.rows <= current &&
                cp.recurrent.size() == payload && !memcmp(src, cp.recurrent.data(), payload),
            "stale or foreign checkpoint");
    require(next(ctx, src, payload, id, flags) == payload, "native recurrent restore failed");
    require(position(ctx, id) == cp.rows, "restored recurrent extent mismatch");
    transfer(id, false, current);
    cp.pending = true;
    snapshots.restores++;
    fprintf(stderr, "P1 SealKV restored slot=%d rows=%d checkpoint=%llu from=%d\n", id, cp.rows,
            (unsigned long long)cp.identity, current);
    return n;
}

// A partial restore changes the recurrent state but leaves the live attention
// cursor past the checkpoint. Require the matching native suffix removal
// before the next graph, even when a different slot is active.
extern "C" bool llama_memory_seq_rm(llama_memory_t mem, int id, int p0, int p1) {
    using namespace p1_seal::checkpoint;
    static auto next = reinterpret_cast<decltype(&llama_memory_seq_rm)>(dlsym(RTLD_NEXT, "llama_memory_seq_rm"));
    GGML_ASSERT(next);
    auto &s = snapshots;
    if (!enabled() || !s.owner || s.memory != mem)
        return next(mem, id, p0, p1);
    for (int i = 0; i < s.slots; i++)
        if (s.slot[i].pending && (id < 0 || id == i))
            require(id == i && p0 == s.slot[i].rows && p1 < 0, "checkpoint did not cover reused prefix");
    bool ok = next(mem, id, p0, p1);
    if (ok) {
        invalidate(mem, id, p0);
        if (id >= 0 && id < s.slots && s.slot[id].pending) {
            s.slot[id].pending = false;
            require(position(s.owner, id) == s.slot[id].rows, "suffix removal invalidated recurrent state");
        }
    }
    return ok;
}
extern "C" void llama_memory_clear(llama_memory_t mem, bool data) {
    using namespace p1_seal::checkpoint;
    static auto next = reinterpret_cast<decltype(&llama_memory_clear)>(dlsym(RTLD_NEXT, "llama_memory_clear"));
    GGML_ASSERT(next);
    if (enabled())
        invalidate(mem, -1, 0);
    next(mem, data);
}

// Full-context edits would invalidate the saved prefix.
#define REWIND_UNSUPPORTED(name, args, call)                                                                           \
    extern "C" void name args {                                                                                        \
        using namespace p1_seal::checkpoint;                                                                            \
        static auto next = reinterpret_cast<decltype(&name)>(dlsym(RTLD_NEXT, #name));                                 \
        require(!enabled(), "sequence migration or position edits unsupported");                                       \
        GGML_ASSERT(next);                                                                                             \
        next call;                                                                                                     \
    }
REWIND_UNSUPPORTED(llama_memory_seq_cp, (llama_memory_t m, int a, int b, int p, int q), (m, a, b, p, q))
REWIND_UNSUPPORTED(llama_memory_seq_add, (llama_memory_t m, int a, int p, int q, int d), (m, a, p, q, d))
REWIND_UNSUPPORTED(llama_memory_seq_div, (llama_memory_t m, int a, int p, int q, int d), (m, a, p, q, d))
REWIND_UNSUPPORTED(llama_memory_seq_keep, (llama_memory_t m, int a), (m, a))
#undef REWIND_UNSUPPORTED
