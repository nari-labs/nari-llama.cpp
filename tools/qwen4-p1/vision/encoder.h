#pragma once

#include "mtmd.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

struct server_task;

namespace p1_vision {
constexpr size_t rows = 128;

// mtmd_batch owns its output but borrows every input chunk. The immutable
// request must live until the worker returns, even after a disconnect and
// immediate reuse of the physical slot. No server_slot crosses threads.
struct Job {
    std::shared_ptr<const server_task> owner;
    mtmd::batch_ptr batch;
    std::atomic<bool> ready{false};
    int result = -1;
    Job(std::shared_ptr<const server_task> task, mtmd::batch_ptr input)
        : owner(std::move(task)), batch(std::move(input)) {}
};

class Encoder {
    // Only running work takes a strong reference. Dropping the slot's handle
    // cancels queued work without a join or waiting behind another session.
    std::deque<std::weak_ptr<Job>> pending;
    std::mutex mutex;
    std::condition_variable work;
    bool stopping = false;
    size_t submitted = 0, completed = 0, failed = 0, worker_errors = 0;
    std::thread worker;

    void run() {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                work.wait(lock, [&] { return stopping || !pending.empty(); });
                if (stopping) return;
                job = pending.front().lock();
                pending.pop_front();
            }
            if (!job) continue;
            try {
                job->result = mtmd_batch_encode(job->batch.get());
            } catch (...) {
                job->result = -1;
            }
            if (job->result != 0) ++worker_errors;
            job->ready.store(true, std::memory_order_release);
        }
    }

public:
    // These counters and the round-robin cursor belong to the server thread.
    size_t slices = 0, decode_errors = 0, next_slot = 0;

    Encoder() : worker(&Encoder::run, this) {
        std::fprintf(stderr, "P1 vision async ready workers=1 rows=%zu\n", rows);
    }
    ~Encoder() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            pending.clear();
        }
        work.notify_one();
        worker.join();
        // Completed counts successful handoffs. Cancelled includes outstanding
        // work discarded on shutdown. Report even failures of discarded jobs.
        std::fprintf(stderr, "P1 vision async submitted=%zu completed=%zu cancelled=%zu slices=%zu errors=%zu\n",
                     submitted, completed, submitted - completed - failed, slices, worker_errors + decode_errors);
    }

    std::shared_ptr<Job> submit(std::shared_ptr<const server_task> owner, mtmd::batch_ptr input) {
        if (!owner || !input) throw std::invalid_argument("missing P1 vision batch or owner");
        auto job = std::make_shared<Job>(std::move(owner), std::move(input));
        {
            std::lock_guard<std::mutex> lock(mutex);
            pending.erase(std::remove_if(pending.begin(), pending.end(),
                                         [](const auto & j) { return j.expired(); }), pending.end());
            if (pending.size() >= 8) throw std::runtime_error("P1 vision queue overflow");
            pending.push_back(job);
            ++submitted;
        }
        work.notify_one();
        return job;
    }

    // Only the server thread calls take, after polling ready with acquire.
    mtmd::batch_ptr take(std::shared_ptr<Job> & job, const std::shared_ptr<const server_task> & owner) {
        if (!job || !job->ready.load(std::memory_order_acquire) || owner != job->owner)
            throw std::logic_error("P1 vision handoff mismatch");
        auto done = std::move(job);
        if (done->result != 0) {
            ++failed;
            throw std::runtime_error("P1 vision encoder failed");
        }
        ++completed;
        return std::move(done->batch);
    }
};
} // namespace p1_vision
