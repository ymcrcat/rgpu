// Optional Glimmer profile. Only for a single primary context, with CUDA
// runtime allocations and no other allocator managing these addresses.
#pragma once
#include <cuda.h>
#include <map>
#include <mutex>
#include <tuple>

namespace rgpu {
class MuseArena {
  using Key = std::tuple<uint64_t, uint64_t, uint64_t>; // pool, stream, capture
  struct Block {
    size_t bytes;
    Key key;
  };
  std::mutex mu;
  std::map<CUdeviceptr, Block> live, idle;
  CUdeviceptr weights = 0, scratch = 0;
  size_t available = 0, remaining = 0, reserved = 0;
  uint64_t serial = 0, capture = 0;
  static constexpr size_t slab = 1ull << 30;

 public:
  // Immutable model weights. Avoid reusing addresses still held by graphs.
  CUdeviceptr weight(size_t bytes) {
    if (!bytes || bytes > slab) return 0;
    std::lock_guard<std::mutex> lock(mu);
    if (capture) return 0;
    const size_t n = (bytes + 511) & ~size_t(511);
    if (available < n) {
      CUdeviceptr base;
      if (reserved >= 24 * slab || cuMemAlloc(&base, slab) != CUDA_SUCCESS) return 0;
      reserved += slab;
      weights = base;
      available = slab;
    }
    auto d = weights;
    weights += n;
    available -= n;
    live[d] = {n, {}};
    return d;
  }

  // Reuse only within the same stream order. A new graph capture gets a
  // private generation, so replay never aliases a subsequent eager allocation.
  CUdeviceptr take(size_t bytes, uint64_t pool, uint64_t stream) {
    if (!pool || !bytes || bytes > 2 * slab) return 0;
    std::lock_guard<std::mutex> lock(mu);
    if (!scratch) {
      if (capture || cuMemAlloc(&scratch, 4 * slab) != CUDA_SUCCESS) {
        scratch = 0;
        return 0;
      }
      remaining = 4 * slab;
    }
    Key key{pool, stream, capture};
    const size_t n = (bytes + 511) & ~size_t(511);
    CUdeviceptr d;
    auto best = idle.end();
    for (auto i = idle.begin(); i != idle.end(); ++i) {
      auto& b = i->second;
      if (b.key == key && b.bytes >= n &&
          (best == idle.end() || b.bytes < best->second.bytes)) best = i;
    }
    if (best != idle.end()) {
      d = best->first;
      if (best->second.bytes > n) idle[d + n] = {best->second.bytes - n, key};
      idle.erase(best);
    } else {
      if (n > remaining) return 0;
      d = scratch;
      scratch += n;
      remaining -= n;
    }
    live[d] = {n, key};
    return d;
  }

  bool release(CUdeviceptr d, uint64_t stream, bool ordered) {
    std::lock_guard<std::mutex> lock(mu);
    auto i = live.find(d);
    if (i == live.end()) return false;
    Block b = i->second;
    live.erase(i);
    auto [pool, original, gen] = b.key;
    if (!ordered || !pool || stream != original || gen != capture) return true;
    auto next = idle.lower_bound(d);
    if (next != idle.end() && d + b.bytes == next->first && b.key == next->second.key) {
      b.bytes += next->second.bytes;
      next = idle.erase(next);
    }
    if (next != idle.begin()) {
      auto prev = std::prev(next);
      if (prev->first + prev->second.bytes == d && prev->second.key == b.key) {
        prev->second.bytes += b.bytes;
        return true;
      }
    }
    idle[d] = b;
    return true;
  }

  void set_capture(bool active) {
    std::lock_guard<std::mutex> lock(mu);
    capture = active ? ++serial : 0;
  }
  bool capturing() {
    std::lock_guard<std::mutex> lock(mu);
    return capture != 0;
  }
  void reset() {
    std::lock_guard<std::mutex> lock(mu);
    live.clear();
    idle.clear();
    weights = scratch = available = remaining = reserved = capture = 0;
  }
};

inline MuseArena& muse_arena() {
  static auto* arena = new MuseArena();
  return *arena;
}
}  // namespace rgpu
