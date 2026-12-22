// Offline checkpoint state test. Use real GGML views with test addresses,
// simulated native recurrent bytes, and no CUDA runtime.
#include <llama.h>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <cassert>
#include <cstdio>
#ifdef NDEBUG
#error "Build the checkpoint test with assertions enabled"
#endif
namespace p1_seal {
constexpr int max_streams = 8;
static bool stream = true, work = true;
constexpr int capacity = 262144;
} // namespace p1_seal
struct llama_memory_i {
    int pos[8];
};
struct llama_context {
    llama_memory_i mem;
};
static llama_memory_t get_mem(const llama_context *ctx) {
    return const_cast<llama_memory_t>(&ctx->mem);
}
static int pos(llama_memory_t mem, int id) {
    return mem->pos[id];
}
static size_t size(llama_context *, int, uint32_t) {
    return 32;
}
static size_t save(llama_context *ctx, uint8_t *dst, size_t n, int id, uint32_t) {
    assert(n == 32);
    memset(dst, id, n);
    memcpy(dst, &ctx->mem.pos[id], 4);
    return n;
}
static size_t restore(llama_context *ctx, const uint8_t *src, size_t n, int id, uint32_t) {
    assert(n == 32);
    memcpy(&ctx->mem.pos[id], src, 4);
    return n;
}
static bool trim(llama_memory_t mem, int id, int p, int q) {
    if (id >= 0 && q < 0)
        mem->pos[id] = std::min(mem->pos[id], p - 1);
    return true;
}
static void clear(llama_memory_t, bool) {}
static void *fake(const char *s) {
    if (!strcmp(s, "llama_get_memory"))
        return (void *)&get_mem;
    if (!strcmp(s, "llama_memory_seq_pos_min") || !strcmp(s, "llama_memory_seq_pos_max"))
        return (void *)&pos;
    if (!strcmp(s, "llama_state_seq_get_size_ext"))
        return (void *)&size;
    if (!strcmp(s, "llama_state_seq_get_data_ext"))
        return (void *)&save;
    if (!strcmp(s, "llama_state_seq_set_data_ext"))
        return (void *)&restore;
    if (!strcmp(s, "llama_memory_seq_rm"))
        return (void *)&trim;
    if (!strcmp(s, "llama_memory_clear"))
        return (void *)&clear;
    return nullptr;
}
#define CUDA_CHECK(x) ((void)0)
#undef GGML_ABORT
#define GGML_ABORT(fmt, msg) throw std::runtime_error(msg)
#define dlsym(scope, name) fake(name)
#include "checkpoint.cuh"
#undef dlsym

namespace p1_seal::checkpoint {
static int device_transfers = 0;
static void protect(int id, int rows) {
    snapshots.slot[id].protected_rows = rows;
}
static void transfer(int id, bool saving, int current) {
    auto &cp = snapshots.slot[id];
    require(id >= 0 && current >= cp.rows && (saving || (cp.identity && cp.rows == cp.protected_rows)),
            "invalid mock copy");
    if (saving)
        protect(id, cp.rows);
    device_transfers++;
}
} // namespace p1_seal::checkpoint

using namespace p1_seal;
using namespace p1_seal::checkpoint;
static int rejected = 0;
template <typename F> void fails(F fn) {
    try {
        fn();
    } catch (const std::runtime_error &e) {
        fprintf(stderr, "expected rejection: %s\n", e.what());
        rejected++;
        return;
    }
    throw std::logic_error("missing rejection");
}
int main() {
    setenv("P1_SEAL_REWIND", "1", 1);
    llama_context ctx{}, other{};
    for (int i = 0; i < 8; i++)
        ctx.mem.pos[i] = 8191 + i;
    auto scope = ggml_init({1024 * 1024, nullptr, true});
    for (int layer = 3; layer < 40; layer += 4)
        for (int kind = 0; kind < 3; kind++) {
            int cols = kind == 2 ? 256 : 512;
            auto base = ggml_new_tensor_3d(scope, GGML_TYPE_Q4_0, cols, capacity, 8);
            ggml_format_name(base, "cache_%s_l%d", kind == 0 ? "k" : kind == 1 ? "v" : "idx_k", layer);
            base->data = (void *)(0x800000000ull + (layer * 3 + kind) * 0x40000000ull);
            auto a = ggml_reshape_2d(scope, base, cols, capacity * 8);
            auto b = ggml_new_tensor_2d(scope, GGML_TYPE_F32, cols, 128);
            auto ids = ggml_new_tensor_1d(scope, GGML_TYPE_I64, 128);
            auto dst = ggml_set_rows(scope, a, b, ids);
            register_cache(dst);
            register_cache(dst);
            if (kind == 2) {
                auto half = ggml_view_2d(scope, base, 128, capacity * 8, 144, 72);
                auto embd = ggml_new_tensor_2d(scope, GGML_TYPE_F32, 128, 128);
                auto pooled = ggml_set_rows(scope, half, embd, ids);
                register_pool(pooled);
                if (layer == 3) {
                    auto wrong = ggml_view_2d(scope, base, 128, capacity * 8, 144, 0);
                    auto edit = ggml_set_rows(scope, wrong, embd, ids);
                    fails([&] { register_pool(edit); });
                }
            }
        }
    assert(snapshots.count == 30);
    snapshots.pooled[3] = false;
    fails([&] { position(&ctx, 0); });
    snapshots.pooled[3] = true;
    ggml_free(scope);
    for (int i = 0; i < 1000; i++)
        assert(llama_state_seq_get_size_ext(&ctx, i % 8, 1) == 40);
    assert(!device_transfers);
    uint8_t data[8][40] = {}, newblob[40] = {};
    for (int i = 0; i < 8; i++) {
        assert(llama_state_seq_get_data_ext(&ctx, data[i], 40, i, 1) == 40);
        ctx.mem.pos[i] += 2048;
    }
    for (int i : {1, 5, 7, 0, 3, 4, 2, 6}) {
        assert(llama_state_seq_set_data_ext(&ctx, data[i], 40, i, 1) == 40);
        assert(ctx.mem.pos[i] == 8191 + i);
        if (!i)
            fails([&] { llama_memory_seq_rm(&ctx.mem, i, 8191, -1); });
        assert(llama_memory_seq_rm(&ctx.mem, i, 8192 + i, -1));
    }
    assert(snapshots.saves == 8 && snapshots.restores == 8 && device_transfers == 16);
    auto apply = [&](int id) { return llama_state_seq_set_data_ext(&ctx, data[0], 40, id, 1); };
    fails([&] { apply(3); });
    data[0][1] ^= 1;
    fails([&] { apply(0); });
    data[0][1] ^= 1;
    data[0][33] ^= 1;
    fails([&] { apply(0); });
    data[0][33] ^= 1;
    fails([&] { llama_state_seq_set_data_ext(&other, data[0], 40, 0, 1); });
    fails([&] { llama_state_seq_set_data_ext(&ctx, data[0], 40, 0, 0); });
    fails([&] { llama_memory_seq_cp(&ctx.mem, 0, 1, -1, -1); });
    assert(llama_state_seq_get_data_ext(&ctx, newblob, 40, 0, 1) == 40);
    fails([&] { apply(0); });
    snapshots.slot[0].protected_rows++;
    fails([&] { llama_state_seq_set_data_ext(&ctx, newblob, 40, 0, 1); });
    snapshots.slot[0].protected_rows--;
    assert(llama_memory_seq_rm(&ctx.mem, 0, 0, -1));
    assert(!snapshots.slot[0].protected_rows);
    for (int i = 1; i < 8; i++)
        assert(snapshots.slot[i].protected_rows == 8192 + i);
    ctx.mem.pos[0] = 10000;
    fails([&] { llama_state_seq_set_data_ext(&ctx, newblob, 40, 0, 1); });
    llama_memory_clear(&ctx.mem, true);
    for (auto &cp : snapshots.slot)
        assert(!cp.protected_rows);
    fails([&] { llama_state_seq_set_data_ext(&ctx, data[1], 40, 1, 1); });
    // Refill all slots, then discard one gapped subset. A new branch at the
    // same position must not accept a stale ticket. The other slots survive.
    for (int i = 0; i < 8; i++) {
        ctx.mem.pos[i] = 8191 + i;
        assert(llama_state_seq_get_data_ext(&ctx, data[i], 40, i, 1) == 40);
        ctx.mem.pos[i] += 512;
    }
    for (int i : {0, 2, 5}) {
        assert(llama_memory_seq_rm(&ctx.mem, i, 0, -1));
        ctx.mem.pos[i] = 8191 + i;
        fails([&] { llama_state_seq_set_data_ext(&ctx, data[i], 40, i, 1); });
        assert(!snapshots.slot[i].protected_rows);
    }
    for (int i : {1, 3, 4, 6, 7}) {
        assert(llama_state_seq_set_data_ext(&ctx, data[i], 40, i, 1) == 40);
        assert(llama_memory_seq_rm(&ctx.mem, i, 8192 + i, -1));
        assert(snapshots.slot[i].protected_rows == 8192 + i);
    }
    assert(llama_memory_seq_rm(&ctx.mem, -1, 0, -1));
    for (const auto &cp : snapshots.slot)
        assert(!cp.identity && !cp.protected_rows && !cp.pending);
    finish(&ctx);
    printf("PASS 30 slabs, 10 pooled views, 1000 size probes, 13 restores, gapped resets and %d rejections\n",
           rejected);
}
