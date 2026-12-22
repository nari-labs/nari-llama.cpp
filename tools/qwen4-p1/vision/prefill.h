#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace p1_prefill {
constexpr int rows = 128;
constexpr int capacity = 8;

// A scheduled turn runs either the normal set of decoders or a single
// prompt owner. Never append a 128-row prompt to a partially full batch.
// The hybrid equal-split allocator may otherwise peel a leading row into
// an equal-length group containing one token from each neighboring slot.
struct Turn {
    enum Kind { native, decode, prefill } kind = native;
    int slot = -1;

    bool prompt() const { return kind == prefill; }
    bool decode_only() const { return kind == decode; }
    bool accepts(int id) const { return !prompt() || id == slot; }
    int limit(int native_limit) const { return prompt() ? std::min(native_limit, rows) : native_limit; }
};

// All state lives on the existing server context thread. Only slot numbers
// and a bounded turn debt survive an iteration, never tasks or cache data.
struct Policy {
    int decodes = 0;
    int owed = 0;
    int next = 0;
    uint64_t prompt_turns = 0, decode_turns = 0, waiting_turns = 0;
    uint64_t bypass = 0;

    static int parse(const char * value) {
        if (!value) return 0;
        if (value[0] < '1' || value[0] > '4' || value[1]) return -1;
        return value[0] - '0';
    }
    bool configure(const char * value) {
        const int n = parse(value);
        if (n < 0) return false;
        decodes = n;
        owed = next = 0;
        return true;
    }

    // ready is the subset of pending whose worker, if any, has finished.
    // A decoder turn while waiting on the worker satisfies one unit of debt.
    Turn choose(bool safe, bool have_decode, uint32_t pending, uint32_t ready, bool bulk) {
        if (!decodes || !safe || !have_decode || !pending) {
            if (decodes && !safe) ++bypass;
            owed = 0;
            return {};
        }
        if (owed || !ready) {
            if (owed) --owed;
            if (!ready) ++waiting_turns;
            ++decode_turns;
            return {Turn::decode, -1};
        }
        if (!bulk) return {}; // leave short co-batches alone
        for (int i = 0; i < capacity; ++i) {
            const int id = (next + i) % capacity;
            if (!(ready & pending & (1u << id))) continue;
            next = (id + 1) % capacity;
            owed = decodes;
            ++prompt_turns;
            return {Turn::prefill, id};
        }
        return {};
    }

    void report() const {
        if (decodes)
            std::fprintf(stderr, "P1 prefill prompts=%llu decodes=%llu waiting=%llu bypass=%llu\n",
                (unsigned long long)prompt_turns, (unsigned long long)decode_turns,
                (unsigned long long)waiting_turns, (unsigned long long)bypass);
    }
};
} // namespace p1_prefill
