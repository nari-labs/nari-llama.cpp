// No GPU, weights or live requests. Substitute transport and inspect every
// M-RoPE position, data offset and physical slot passed to the native decoder.
#include "slice.h"
#include <cassert>
#include <future>
#include <vector>

struct server_task { int id; };
struct mtmd_batch { const server_task * task; int output = -1; };
static std::promise<void> started, release;
static std::vector<int> calls;
static const auto main_thread = std::this_thread::get_id();
static std::thread::id worker;

void mtmd_batch_free(mtmd_batch * b) { delete b; }
int32_t mtmd_batch_encode(mtmd_batch * b) {
    assert(std::this_thread::get_id() != main_thread);
    if (calls.empty()) worker = std::this_thread::get_id();
    assert(worker == std::this_thread::get_id());
    calls.push_back(b->task->id);
    if (b->task->id == 1) {
        started.set_value();
        release.get_future().wait();
    }
    if (b->task->id == 3) return -1;
    if (b->task->id == 4) throw std::runtime_error("expected");
    b->output = b->task->id;
    return 0;
}

static void check_queue() {
    using namespace p1_vision;
    std::weak_ptr<const server_task> abandoned;
    {
        Encoder encoder;
        auto submit = [&](int n) {
            auto task = std::make_shared<const server_task>(server_task{n});
            return encoder.submit(task, mtmd::batch_ptr(new mtmd_batch{task.get()}));
        };
        auto running = submit(1);
        started.get_future().wait();
        abandoned = running->owner;
        running.reset(); // Nonblocking release. The running worker retains the input.
        assert(!abandoned.expired());
        for (int i = 0; i < 100; ++i) submit(2).reset(); // expired work is never executed
        auto failed = submit(3), threw = submit(4), reused = submit(5);
        assert(!reused->ready);
        release.set_value();
        while (!reused->ready.load(std::memory_order_acquire)) std::this_thread::yield();
        assert(abandoned.expired());
        for (auto * slot : { &failed, &threw }) {
            auto request = (*slot)->owner;
            try {
                encoder.take(*slot, request);
                assert(false);
            } catch (const std::runtime_error &) {}
            assert(!*slot);
        }
        try {
            encoder.take(reused, std::make_shared<const server_task>(server_task{5}));
            assert(false);
        } catch (const std::logic_error &) {}
        auto request = reused->owner;
        assert(encoder.take(reused, request)->output == 5 && !reused);
        assert((calls == std::vector<int>{1, 3, 4, 5}));
    }
}

struct mtmd_image_tokens {};
struct llama_batch_ext { int n = 0; };
static constexpr size_t width = 7;
static float data[2808 * width];
static size_t cursor;
static int32_t n_calls;
const llama_model * llama_get_model(const llama_context *) { return nullptr; }
int32_t llama_model_n_embd_inp(const llama_model *) { return width; }
llama_batch_ext * llama_batch_ext_init(llama_context *) { return new llama_batch_ext; }
void llama_batch_ext_free(llama_batch_ext * b) { delete b; }
mtmd_decoder_pos mtmd_image_tokens_get_decoder_pos(const mtmd_image_tokens *, llama_pos base, size_t i) {
    assert(base == 175 && i == cursor);
    return {175, uint32_t(175 + i % 54), uint32_t(175 + i / 54), 0};
}
int32_t llama_batch_ext_add_embd(llama_batch_ext * b, llama_seq_id seq, llama_embd e) {
    assert(seq == 7 && e.data == data + cursor * width && e.n_rows == 1 && e.n_embd == width);
    return b->n++;
}
bool llama_batch_ext_set_pos(llama_batch_ext * b, int32_t idx, const llama_pos * p) {
    assert(idx == b->n - 1 && p[0] == 175 && p[3] == 0);
    assert(p[1] == 175 + int(cursor / 54) && p[2] == 175 + int(cursor % 54));
    ++cursor;
    return true;
}
int32_t llama_process(llama_context *, llama_process_type type, llama_batch_ext * b) {
    assert(type == LLAMA_PROCESS_TYPE_DECODE && std::this_thread::get_id() == main_thread);
    assert(b->n == (cursor == 2808 ? 120 : 128));
    ++n_calls;
    return 0;
}
int main() {
    check_queue();
    mtmd_image_tokens image;
    for (size_t offset = 0; offset < 2808; offset += p1_vision::rows) {
        auto n = std::min(p1_vision::rows, 2808 - offset);
        assert(!p1_vision::decode_slice(nullptr, 7, &image, data, 175, offset, n));
    }
    assert(cursor == 2808 && n_calls == 22);
    assert(p1_vision::decode_slice(nullptr, 7, &image, data, 175, 0, 129) == -1);
    puts("PASS worker ownership, FIFO, cancellation, failure recovery, 2808 M-RoPE rows in 22 slices");
}
