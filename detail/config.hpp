// qdist: in-place k-way quantile distribution sort
// detail/config.hpp: tuning constants. Every value here is the outcome of a sweep, and
// every one is overridable with -D so it can be re-derived on different hardware.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

namespace qdist::config {

// Ranges at or below this size are finished by insertion sort. 48 measures fastest at
// n=2e6 (2.14x, against 1.97x at 32 and 1.79x at 16). Below this the sampling and
// classifier setup cost exceeds the sort itself; above it the quadratic term bites.
#ifndef QDIST_BASE_CASE
#define QDIST_BASE_CASE 48
#endif
inline constexpr std::size_t kBaseCaseSize = QDIST_BASE_CASE;

// Maximum buckets per level, k. Must be a power of two so the splitter tree is perfect
// and the descent is a fixed log2(k) steps with no bounds checks.
//
// The sweep across k in {64, 128, 256, 512} is flat at 2.2-2.35x, which is the useful
// negative result: doubling k halves the pass count and buys nothing, so the kernel is
// not pass-bound. 128 is the smallest k reaching that plateau, so it wins on footprint.
#ifndef QDIST_LOG_BUCKETS
#define QDIST_LOG_BUCKETS 7
#endif
inline constexpr std::size_t kLogBuckets = QDIST_LOG_BUCKETS;
inline constexpr std::size_t kMaxBuckets = std::size_t{1} << kLogBuckets;

// With equality buckets active there are 2k-1 destination buckets: even indices hold
// strict ranges, odd indices hold runs equal to a splitter and need no recursion.
inline constexpr std::size_t kMaxDestBuckets = 2 * kMaxBuckets - 1;

// Block size answers to two independent constraints, which a single byte budget would
// conflate.
//
//   * Upper bound, in bytes. Only the tail cache line of each buffer is hot, since the
//     rest is written once and read once at flush, i.e. pure streaming. The resident
//     working set is therefore kMaxDestBuckets * 64 B = 16 KiB regardless of B, so this
//     budget governs TLB reach and flush granularity rather than L2 residency.
//   * Lower bound, in elements. A block is the unit of the phase-2 permutation and costs
//     one classifier descent to identify its owner, plus loop overhead. Below roughly 64
//     elements that bookkeeping stops amortising. A byte budget alone violates this for
//     wide value types: at 512 B a 40-byte struct receives B=8 and measures 0.93x.
#ifndef QDIST_BLOCK_BYTES
#define QDIST_BLOCK_BYTES 512
#endif
inline constexpr std::size_t kBlockBytes = QDIST_BLOCK_BYTES;
#ifndef QDIST_MIN_BLOCK
#define QDIST_MIN_BLOCK 64
#endif
inline constexpr std::size_t kMinBlockElements = QDIST_MIN_BLOCK;

// Elements per block for a given value type, clamped to a power of two so block
// index arithmetic is a shift.
template <class T>
inline constexpr std::size_t block_size() {
    constexpr std::size_t raw = kBlockBytes / sizeof(T);
    constexpr std::size_t floored = raw < 2 ? 2 : std::bit_floor(raw);
    return floored < kMinBlockElements ? kMinBlockElements : (floored > 512 ? 512 : floored);
}

// Oversampling factor numerator/denominator: alpha = kOversampleNum * log2(n) / kOversampleDen.
// The Chernoff bound on order statistics needs alpha = Theta(eps^-2 log(n/delta)) to hold
// every bucket at (1+eps)n/k; 0.2*log2(n) is the standard practical setting.
#ifndef QDIST_OVERSAMPLE_NUM
#define QDIST_OVERSAMPLE_NUM 1
#endif
inline constexpr std::size_t kOversampleNum = QDIST_OVERSAMPLE_NUM;
inline constexpr std::size_t kOversampleDen = 5;

// Evenly spaced probes used to decide whether the presortedness guard is worth running.
// The guard is gated on all of them being monotone, so this doubles as the false-positive
// rate control: 1/(kMonotonicProbes-1)! on a random permutation.
inline constexpr std::size_t kMonotonicProbes = 48;

// Number of classifier descents kept in flight simultaneously. A descent is a chain of
// kLogBuckets dependent L1 loads, so throughput is latency-bound unless several
// independent chains overlap. 6 measures fastest at 2.16x. At 4 there are too few chains
// to cover the latency (1.92x); at 12 and above the index array spills to stack (1.88x).
#ifndef QDIST_UNROLL
#define QDIST_UNROLL 6
#endif
inline constexpr std::size_t kClassifyUnroll = QDIST_UNROLL;

}  // namespace qdist::config
