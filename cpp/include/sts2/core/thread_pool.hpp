#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #include <immintrin.h>
  #define STS2_CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define STS2_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
  #define STS2_CPU_PAUSE() std::this_thread::yield()
#endif

namespace sts2 {

// Ultra-low-latency hybrid spin-then-sleep C++20 thread pool.
// - Zero heap allocations / zero std::function overhead per parallel_for call.
// - Short spin window (~20us) keeps back-to-back RL batch dispatches sub-2us,
//   then cleanly falls back to condition_variable sleep (0% idle CPU).
// - Respects STS2_NUM_THREADS env var (default: min(hw, 32) on Linux, min(hw, 24) on Windows).
// - Cleanly stops & joins on POSIX exit (prevents glibc pthread_cond_destroy deadlock),
//   detaches on Windows DllMain exit.
class FastThreadPool {
public:
    using FnPtr = void (*)(void*, int, int);

    int n_threads = 1;
    std::vector<std::thread> workers;

    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<int> next_idx{0};
    alignas(64) std::atomic<int> pending{0};
    alignas(64) std::atomic<int> sleepers{0};
    alignas(64) std::atomic<bool> stop{false};

    FnPtr job_fn = nullptr;
    void* job_ctx = nullptr;
    int total_n = 0;
    int grain = 16;

    std::mutex dispatch_mtx;
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;

    static constexpr int kSpinIters = 2500;

    explicit FastThreadPool(int default_max_threads = 32) {
        unsigned hw = std::thread::hardware_concurrency();
        int cap = default_max_threads;
        if (const char* env = std::getenv("STS2_NUM_THREADS")) {
            int parsed = std::atoi(env);
            if (parsed >= 1 && parsed <= 128) cap = parsed;
        }
        int detected = static_cast<int>(hw > 0 ? hw : 8);
        n_threads = std::max(1, std::min(detected, cap));
        if (n_threads <= 1) return;

        workers.reserve(static_cast<size_t>(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    ~FastThreadPool() {
#ifdef _WIN32
        stop.store(true, std::memory_order_release);
        for (auto& w : workers) {
            if (w.joinable()) w.detach();
        }
#else
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop.store(true, std::memory_order_release);
            epoch.fetch_add(1, std::memory_order_release);
        }
        cv_start.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
#endif
    }

    void worker_loop() noexcept {
        uint64_t local_epoch = 0;
        for (;;) {
            // Fast spin phase for hot RL batch loops
            uint64_t cur = epoch.load(std::memory_order_acquire);
            if (cur == local_epoch) {
                for (int sp = 0; sp < kSpinIters; ++sp) {
                    STS2_CPU_PAUSE();
                    cur = epoch.load(std::memory_order_acquire);
                    if (cur != local_epoch) break;
                }
            }
            if (cur == local_epoch) {
                std::unique_lock<std::mutex> lk(mtx);
                sleepers.fetch_add(1, std::memory_order_seq_cst);
                cv_start.wait(lk, [&]() {
                    return stop.load(std::memory_order_acquire) ||
                           epoch.load(std::memory_order_seq_cst) != local_epoch;
                });
                sleepers.fetch_sub(1, std::memory_order_seq_cst);
                cur = epoch.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire)) return;
            local_epoch = cur;

            FnPtr fn = job_fn;
            void* ctx = job_ctx;
            const int n = total_n;
            const int g = grain;

            for (;;) {
                const int s = next_idx.fetch_add(g, std::memory_order_relaxed);
                if (s >= n) break;
                fn(ctx, s, std::min(n, s + g));
            }

            if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mtx);
                cv_done.notify_one();
            }
        }
    }

    template <typename F>
    void parallel_for(int n, int min_total, F&& fn, int min_grain = 16, int max_grain = 64) noexcept {
        if (n < min_total || n_threads <= 1) {
            fn(0, n);
            return;
        }
        std::lock_guard<std::mutex> dlk(dispatch_mtx);
        int g = std::clamp(n / (n_threads * 4), min_grain, max_grain);
        // Align grain to 16 when >= 16 to minimize false sharing on byte arrays
        if (g >= 16) g = (g + 15) & ~15;

        auto trampoline = [](void* p, int s, int e) {
            (*static_cast<F*>(p))(s, e);
        };
        job_fn = trampoline;
        job_ctx = static_cast<void*>(&fn);
        total_n = n;
        grain = g;
        next_idx.store(0, std::memory_order_relaxed);
        pending.store(n_threads - 1, std::memory_order_release);

        // Dekker-safe wakeup: publish epoch FIRST (seq_cst), then check sleepers (seq_cst).
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(mtx);
            }
            cv_start.notify_all();
        }

        // Main thread participates in work stealing
        for (;;) {
            const int s = next_idx.fetch_add(g, std::memory_order_relaxed);
            if (s >= n) break;
            fn(s, std::min(n, s + g));
        }

        // Spin briefly for workers to finish, else sleep on cv_done
        for (int sp = 0; sp < kSpinIters; ++sp) {
            if (pending.load(std::memory_order_acquire) == 0) return;
            STS2_CPU_PAUSE();
        }
        if (pending.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return pending.load(std::memory_order_acquire) == 0; });
        }
    }
};

} // namespace sts2
