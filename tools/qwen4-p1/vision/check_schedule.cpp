#include "prefill.h"

#include <array>
#include <bitset>
#include <cassert>
#include <unordered_map>
#include <utility>
#include <vector>

// Minimal CPU state for the pinned hybrid allocator's actual split_equal body.
// Inputs are uncoupled, topologically ordered rows with immutable slot IDs.
using llama_seq_id = int32_t;
using idx_vec_t = std::vector<int32_t>;
using seq_set_t = std::bitset<8>;
struct llama_ubatch { idx_vec_t rows; uint32_t n_seqs; };
struct llama_batch_allocr {
    struct { int32_t n_tokens = 0; std::vector<std::array<int32_t, 1>> seq_id; } batch;
    std::vector<bool> used;
    std::vector<seq_set_t> seq_set;
    std::unordered_map<seq_set_t, idx_vec_t> seq_set_map;
    int n_used = 0;
    bool has_cpl = false;
    void append(int slot, int n) {
        for (int j=0; j<n; ++j) {
            batch.seq_id.push_back({slot});
            seq_set.emplace_back(1u << slot);
            seq_set_map[seq_set.back()].push_back(batch.n_tokens++);
            used.push_back(false);
        }
    }
    llama_ubatch ubatch_add(const idx_vec_t & idx, uint32_t n, bool equal) {
        assert(equal && n && idx.size() % n == 0 && idx.size() <= 128);
        return {idx, n};
    }
    llama_ubatch split_equal(uint32_t, bool, uint32_t);
};
#define LLAMA_LOG_ERROR(...) assert(false)
#define GGML_ASSERT(...) assert(__VA_ARGS__)
#include "split.inc"
using namespace p1_prefill;

static std::vector<int> physical(int slot, int n, unsigned gen=0) {
    llama_batch_allocr b;
    for (int i=0; i<capacity; ++i) if ((1u<<i) & gen) b.append(i,1);
    b.append(slot,n);
    std::vector<int> widths;
    std::vector<bool> seen(b.batch.n_tokens);
    int position=0;
    while (true) {
        auto ub = b.split_equal(rows,true,0);
        if (ub.rows.empty()) break;
        int count=0;
        for (auto ix : ub.rows) {
            assert(ix>=0 && ix<b.batch.n_tokens && !seen[ix]);
            seen[ix]=true;
            if (b.batch.seq_id[ix][0] == slot) {
                assert(ix==position+__builtin_popcount(gen));
                ++position;
                ++count;
            }
        }
        if (count) widths.push_back(count);
    }
    assert(position==n && b.n_used==b.batch.n_tokens);
    return widths;
}

static void splitter_checks() {
    // Five simultaneous decoders plus a 1019-row prefill. A leading row
    // shares a microbatch with four neighboring one-row streams.
    auto mixed = physical(4,1019,0x2f);
    assert(mixed.front()==1 && mixed.back()==122 && mixed.size()==9);
    auto naive = physical(4,128,0x2f);
    assert((naive == std::vector<int>{1,127}));
    assert((physical(4,128)==std::vector<int>{128}));
    for (int slot=0; slot<8; ++slot) {
        for (int n : {1,2,4,7,8,15,16,17,63,64,65,127,128,129,132,255,256,511,512,1023,1024}) {
            std::vector<int> expected;
            for (int i=0; i<n; i+=128) {
                const auto segment=physical(slot,std::min(128,n-i));
                assert(segment.size()==1);
                expected.push_back(segment[0]);
            }
            assert(expected==physical(slot,n));
        }
    }
}

static void prompt_edges() {
    // Native checkpoint offsets remain relative to n_batch=1024. Verify
    // the physical partition of text-only calls at checkpoint barriers.
    auto model=[](int n, int budget) {
        std::vector<int> widths, boundaries;
        for (int p=0; p<n;) {
            int start=p;
            while (p<n && p-start<budget) {
                ++p;
                if (n-p==132 || n-p==4) break;
            }
            for (int i=start; i<p; i+=128) widths.push_back(std::min(128,p-i));
            if (n<p+128 && start>1) boundaries.push_back(start);
        }
        return std::make_pair(widths,boundaries);
    };
    for (int n=1;n<=8192;++n) assert(model(n,128)==model(n,1024));
    for (int n : {16384,65536,111371,131072,188054,262144}) assert(model(n,128)==model(n,1024));
}

static void schedule_checks() {
    for (const char * bad : {"","0","5","-1","01","1 ","true","02","100000"}) assert(Policy::parse(bad)<0);
    assert(Policy::parse(nullptr)==0);
    Policy p;
    assert(p.choose(true,true,1,1,true).kind==Turn::native);
    for (int d=1; d<=4; ++d) {
        char arg[2]={char('0'+d),0};
        for (unsigned mask=1; mask<255; ++mask) {
            assert(p.configure(arg));
            assert(p.choose(false,true,mask,mask,true).kind==Turn::native);
            assert(p.choose(true,false,mask,mask,true).kind==Turn::native);
            assert(p.choose(true,true,mask,mask,false).kind==Turn::native);
            int hits[capacity]={};
            for (int round=0;round<2*__builtin_popcount(mask);++round) {
                const Turn t=p.choose(true,true,mask,mask,true);
                assert(t.prompt() && (mask & (1u<<t.slot)) && t.limit(1024)==128);
                for (int i=0; i<8; ++i) assert(t.accepts(i)==(i==t.slot));
                ++hits[t.slot];
                for (int j=0;j<d;++j) assert(p.choose(true,true,mask,mask,true).decode_only());
            }
            for (int i=0;i<8;++i) assert(hits[i]==((mask>>i & 1) ? 2 : 0));
        }
        assert(p.configure(arg));
        // A paused encoder never holds a turn. A cancelled job has no
        // cursor reference and its replacement on that slot can enter.
        assert(p.choose(true,true,0x81,0,true).decode_only());
        assert(p.choose(true,true,0x81,0x80,true).slot==7);
        for (int i=0;i<d;++i) assert(p.choose(true,true,1,0,true).decode_only());
        assert(p.choose(true,true,1,1,true).slot==0);
        assert(p.choose(true,true,0,0,false).kind==Turn::native);
        assert(p.choose(true,true,0x80,0x80,true).slot==7);
        assert(p.choose(true,false,1,1,true).kind==Turn::native);
        assert(!p.owed);
        // Long prefill and changing readiness with a continuously eligible
        // peer. Upper bound on turns between grants under contention.
        unsigned state=29;
        int gap=0;
        for (int k=0;k<100000;++k) {
            state=state*1664525u+1013904223u;
            unsigned ready=(state>>25)|1;
            auto t=p.choose(true,true,0x7f,ready,true);
            assert(t.decode_only() || (t.prompt() && ((ready>>t.slot)&1)));
            ++gap;
            assert(gap<=7*(1+d));
            if (t.slot==0) gap=0;
        }
    }
}
int main() {
    splitter_checks();
    prompt_edges();
    schedule_checks();
    std::puts("PASS native split_equal, 8 slots, 254 masks x 4 policies, 400000 dynamic turns, cancellation, 8198 checkpoint lengths");
}
