// A small persistent thread pool with one operation: run fn(i) for i in [0, n), items handed out in
// adaptive batches. In WebAssembly (single-threaded build) it runs inline.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>

#ifndef __EMSCRIPTEN__
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#endif

namespace jpo {

class ThreadPool {
 public:
#ifdef __EMSCRIPTEN__
  explicit ThreadPool(int) {}
  int size() const { return 1; }
  template <class Fn>
  void parallel_for(size_t n, Fn&& fn) {
    for (size_t i = 0; i < n; ++i) fn(i);
  }
#else
  explicit ThreadPool(int threads) {
    int n = threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
    if (n < 1) n = 1;
    size_ = n;
    for (int i = 1; i < n; ++i) workers_.emplace_back([this] { worker(); });
  }
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      ++generation_;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  int size() const { return size_; }

  template <class Fn>
  void parallel_for(size_t n, Fn&& fn) {
    if (n == 0) return;
    if (n == 1 || workers_.empty()) {
      for (size_t i = 0; i < n; ++i) fn(i);
      return;
    }
    auto invoke = [](void* ctx, size_t lo, size_t hi) {
      auto& f = *static_cast<typename std::remove_reference<Fn>::type*>(ctx);
      for (size_t i = lo; i < hi; ++i) f(i);
    };
    dispatch(n, &fn, invoke);
  }

 private:
  void dispatch(size_t n, void* ctx, void (*invoke)(void*, size_t, size_t)) {
    const size_t n_workers = workers_.size();
    const size_t chunk = std::max<size_t>(1, n / (static_cast<size_t>(size_) * 4));
    {
      std::lock_guard<std::mutex> lock(mu_);
      ctx_ = ctx;
      invoke_ = invoke;
      n_ = n;
      chunk_ = chunk;
      next_.store(0, std::memory_order_relaxed);
      pending_.store(n_workers, std::memory_order_relaxed);
      ++generation_;
    }
    cv_.notify_all();
    drain();
    if (pending_.load(std::memory_order_acquire) != 0) {
      std::unique_lock<std::mutex> lock(mu_);
      done_.wait(lock, [this] { return pending_.load(std::memory_order_acquire) == 0; });
    }
    ctx_ = nullptr;
    invoke_ = nullptr;
  }

  void drain() {
    const size_t n = n_;
    const size_t chunk = chunk_;
    void* const ctx = ctx_;
    auto const invoke = invoke_;
    for (;;) {
      const size_t lo = next_.fetch_add(chunk, std::memory_order_relaxed);
      if (lo >= n) break;
      const size_t hi = std::min(lo + chunk, n);
      invoke(ctx, lo, hi);
    }
  }

  void worker() {
    size_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return generation_ != seen; });
        seen = generation_;
        if (stop_) return;
      }
      drain();
      if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(mu_);
        done_.notify_one();
      }
    }
  }

  int size_ = 1;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_, done_;
  void* ctx_ = nullptr;
  void (*invoke_)(void*, size_t, size_t) = nullptr;
  size_t n_ = 0;
  size_t chunk_ = 1;
  alignas(64) std::atomic<size_t> next_{0};
  alignas(64) std::atomic<size_t> pending_{0};
  size_t generation_ = 0;
  bool stop_ = false;
#endif
};

}  // namespace jpo
