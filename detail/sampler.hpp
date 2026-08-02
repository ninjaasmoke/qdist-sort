// qdist: in-place k-way quantile distribution sort
// detail/sampler.hpp: oversampled quantile splitter selection.
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>

#include "classifier.hpp"
#include "config.hpp"
#include "raw_array.hpp"

namespace qdist::detail {

inline std::uint64_t next_random(std::uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline constexpr std::size_t floor_log2(std::size_t x) {
    return x <= 1 ? 0 : static_cast<std::size_t>(std::bit_width(x) - 1);
}

// Selects splitters as empirical quantiles of an oversampled random sample.
//
// Drawing s = alpha*k samples and taking every alpha-th order statistic as a splitter
// bounds every bucket at (1+eps)*n/k with probability 1-delta, provided the
// oversampling factor alpha = Theta(eps^-2 * log(n/delta)). That bound is the entire
// justification for recursing log_k(n) times instead of log2(n).
//
// Duplicate splitters are evidence of heavy keys; they are removed, the bucket count
// is reduced to the next power of two that the surviving distinct values can support,
// and equality buckets are switched on so those keys are extracted in one pass and
// never recursed into.
//
// Returns false when no usable splitter exists, in which case the caller must fall back.
template <class It, class Comp, class T = typename std::iterator_traits<It>::value_type>
bool build_classifier(It first, It last, Comp comp, Classifier<T>& classifier,
                      RawArray<T>& scratch, std::uint64_t& rng_state) {
    const std::size_t n = static_cast<std::size_t>(last - first);

    // Level planning.
    //
    // The range must be resolved from n elements down to kBaseCaseSize, which is
    // bits = log2(n / base) bits of ordering information, and one level with k buckets
    // supplies log2(k) of them. Taking the maximum k at every level is the obvious
    // greedy choice and it is wrong: it leaves whatever bits remain to a final
    // undersized level. At n=2e6 with base=32 that yields k = 128, 128, 2, 2, meaning
    // two full levels followed by two 2-way splits whose pivot is drawn from a sample
    // of two, which is a degenerate quicksort with no balance guarantee at all.
    //
    // Instead, fix the level count first and then spread the bits evenly:
    //
    //     levels = ceil(bits / log2(kmax))        (minimum possible, so no pass wasted)
    //     log_k  = ceil(bits / levels)            (spread evenly across those levels)
    //
    // The pass count matches the greedy plan in the best case and beats it when greedy
    // overshoots. Every level gets a sample large enough for the Chernoff bound to bite,
    // and the leaves land in the base case by construction rather than by accident.
    const std::size_t bits = floor_log2(n / config::kBaseCaseSize) + 1;
    const std::size_t levels = (bits + config::kLogBuckets - 1) / config::kLogBuckets;
    std::size_t log_target = levels == 0 ? 1 : (bits + levels - 1) / levels;
    if (log_target < 1) log_target = 1;
    if (log_target > config::kLogBuckets) log_target = config::kLogBuckets;

    // alpha is the oversampling factor. It must not fall to 1: with alpha=1 the
    // splitters are raw order statistics of a k-sample and bucket balance has no
    // concentration bound, which is exactly the failure the level plan above avoids.
    const std::size_t alpha =
        std::max<std::size_t>(2, floor_log2(n) * config::kOversampleNum / config::kOversampleDen);

    std::size_t bucket_target = std::size_t{1} << log_target;
    std::size_t sample_size = alpha * bucket_target;
    while (sample_size > n / 2 && log_target > 1) {
        --log_target;
        bucket_target >>= 1;
        sample_size = alpha * bucket_target;
    }
    if (sample_size > n) sample_size = n;
    if (sample_size < 2) return false;

    // Partial Fisher-Yates: pull a uniform sample without replacement to the front.
    for (std::size_t i = 0; i < sample_size; ++i) {
        const std::size_t j = i + static_cast<std::size_t>(next_random(rng_state) % (n - i));
        if (j != i) std::iter_swap(first + static_cast<std::ptrdiff_t>(i),
                                   first + static_cast<std::ptrdiff_t>(j));
    }
    std::sort(first, first + static_cast<std::ptrdiff_t>(sample_size), comp);

    const std::size_t stride = std::max<std::size_t>(1, sample_size / bucket_target);

    // Collect the candidate quantiles, dropping duplicates as we go. The candidates are
    // already ascending, so a single comparison against the previous kept value suffices.
    std::size_t distinct = 0;
    for (std::size_t i = 0; i + 1 < bucket_target; ++i) {
        const std::size_t idx = std::min(sample_size - 1, (i + 1) * stride - 1);
        const T& value = *(first + static_cast<std::ptrdiff_t>(idx));
        if (distinct == 0 || comp(scratch.data()[distinct - 1], value)) {
            raw_construct(scratch.data() + distinct, value);
            ++distinct;
        }
    }
    if (distinct == 0) return false;

    std::size_t bucket_count = std::bit_floor(distinct + 1);
    if (bucket_count < 2) bucket_count = 2;
    if (bucket_count > config::kMaxBuckets) bucket_count = config::kMaxBuckets;

    // Re-spread the surviving distinct values evenly over the reduced bucket count.
    // bucket_count-1 <= distinct guarantees these indices are strictly increasing and
    // stay within [0, distinct).
    for (std::size_t i = 0; i + 1 < bucket_count; ++i) {
        const std::size_t src = (i + 1) * distinct / bucket_count;
        if (src != i) scratch.data()[i] = std::move(scratch.data()[src]);
    }

    // Fewer distinct values than requested means duplicates dominate; a two-bucket split
    // cannot guarantee progress on its own either. Both cases want equality buckets.
    const bool equal_buckets = distinct + 1 < bucket_target || bucket_count <= 2;

    classifier.build(scratch.data(), bucket_count, floor_log2(bucket_count), equal_buckets);

    for (std::size_t i = 0; i < distinct; ++i) raw_destroy(scratch.data() + i);
    return true;
}

}  // namespace qdist::detail
