// qdist: in-place k-way quantile distribution sort
// detail/classifier.hpp: implicit Eytzinger splitter tree, branchless descent.
#pragma once

#include <cassert>
#include <cstddef>

#include "config.hpp"
#include "raw_array.hpp"

namespace qdist::detail {

// k-1 splitters held as a perfect binary search tree in level-order (Eytzinger) layout,
// nodes 1..k-1. Because k is a power of two the tree is perfect, so classification is
// exactly log2(k) iterations of
//
//     i = 2*i + (comp(tree[i], x) ? 1 : 0)
//
// with no bounds check and no branch: the compiler emits cmp/setb/lea. This is the point
// of the whole design. A Hoare partition mispredicts on roughly half its comparisons at
// 15 to 20 cycles each, whereas here the misprediction term is zero.
//
// Descent bucket j means splitter[j-1] < x <= splitter[j], with splitter[-1] = -inf and
// splitter[k-1] = +inf.
//
// With equality buckets active the result is remapped to 2j + (x == splitter[j]), so odd
// destination buckets hold runs equal to a splitter and are never recursed into.
template <class T>
class Classifier {
  public:
    void allocate() {
        tree_.reset(config::kMaxBuckets);
        sorted_.reset(config::kMaxBuckets);
    }

    ~Classifier() { clear(); }

    void clear() noexcept {
        for (std::size_t i = 1; i < num_buckets_; ++i) raw_destroy(tree_.data() + i);
        for (std::size_t i = 0; i + 1 < num_buckets_; ++i) raw_destroy(sorted_.data() + i);
        num_buckets_ = 0;
    }

    // `splitters` must hold num_buckets-1 strictly increasing values.
    void build(const T* splitters, std::size_t num_buckets, std::size_t log_buckets,
               bool equal_buckets) {
        clear();
        num_buckets_ = num_buckets;
        log_buckets_ = log_buckets;
        equal_buckets_ = equal_buckets;
        for (std::size_t i = 0; i + 1 < num_buckets_; ++i) {
            raw_construct(sorted_.data() + i, splitters[i]);
        }
        std::size_t cursor = 0;
        build_subtree(1, cursor);
        assert(cursor + 1 == num_buckets_);
    }

    std::size_t num_buckets() const noexcept { return num_buckets_; }
    std::size_t log_buckets() const noexcept { return log_buckets_; }
    bool equal_buckets() const noexcept { return equal_buckets_; }

    std::size_t num_dest_buckets() const noexcept {
        return equal_buckets_ ? 2 * num_buckets_ - 1 : num_buckets_;
    }

    // Log is a compile-time copy of log_buckets() so the descent fully unrolls. The
    // switch that selects it is hoisted out of the per-element loop by the caller.
    template <std::size_t Log, class Comp>
    std::size_t classify(const T& x, Comp comp) const {
        const T* tree = tree_.data();
        std::size_t i = 1;
        for (std::size_t level = 0; level < Log; ++level) {
            i = 2 * i + static_cast<std::size_t>(static_cast<bool>(comp(tree[i], x)));
        }
        const std::size_t bucket = i - (std::size_t{1} << Log);
        if (!equal_buckets_) return bucket;
        const bool is_equal =
            bucket + 1 < num_buckets_ && !comp(x, sorted_.data()[bucket]);
        return 2 * bucket + static_cast<std::size_t>(is_equal);
    }

    // Classify U elements with their descents interleaved.
    //
    // A descent is a chain of Log *dependent* loads: tree[i] cannot issue until i is
    // known, and i comes from the comparison against the previous load. One element
    // therefore costs Log * L1_load_latency, roughly 7*5 = 35 cycles of pure latency,
    // with the machine otherwise idle. The descents of distinct elements are mutually
    // independent, so holding U of them in flight fills that latency with useful work.
    // The U index variables live in registers and the u-loop unrolls completely, which
    // makes the instruction-level parallelism explicit rather than leaving the reorder
    // buffer to discover it across loop iterations.
    template <std::size_t Log, std::size_t U, class Comp>
    void classify_batch(const T* const* px, std::size_t* out, Comp comp) const {
        const T* tree = tree_.data();
        std::size_t idx[U];
        for (std::size_t u = 0; u < U; ++u) idx[u] = 1;
        for (std::size_t level = 0; level < Log; ++level) {
            for (std::size_t u = 0; u < U; ++u) {
                idx[u] = 2 * idx[u] +
                         static_cast<std::size_t>(static_cast<bool>(comp(tree[idx[u]], *px[u])));
            }
        }
        for (std::size_t u = 0; u < U; ++u) {
            const std::size_t bucket = idx[u] - (std::size_t{1} << Log);
            if (equal_buckets_) {
                const bool is_equal =
                    bucket + 1 < num_buckets_ && !comp(*px[u], sorted_.data()[bucket]);
                out[u] = 2 * bucket + static_cast<std::size_t>(is_equal);
            } else {
                out[u] = bucket;
            }
        }
    }

    // Runtime-dispatched form, used off the hot path (block ownership queries).
    template <class Comp>
    std::size_t classify_dynamic(const T& x, Comp comp) const {
        const T* tree = tree_.data();
        std::size_t i = 1;
        for (std::size_t level = 0; level < log_buckets_; ++level) {
            i = 2 * i + static_cast<std::size_t>(static_cast<bool>(comp(tree[i], x)));
        }
        const std::size_t bucket = i - num_buckets_;
        if (!equal_buckets_) return bucket;
        const bool is_equal =
            bucket + 1 < num_buckets_ && !comp(x, sorted_.data()[bucket]);
        return 2 * bucket + static_cast<std::size_t>(is_equal);
    }

  private:
    // In-order traversal of the heap-indexed tree visits nodes in ascending key order,
    // so filling in that order from the sorted splitters yields a valid search tree.
    void build_subtree(std::size_t node, std::size_t& cursor) {
        if (node >= num_buckets_) return;
        build_subtree(2 * node, cursor);
        raw_construct(tree_.data() + node, sorted_.data()[cursor]);
        ++cursor;
        build_subtree(2 * node + 1, cursor);
    }

    RawArray<T> tree_;
    RawArray<T> sorted_;
    std::size_t num_buckets_ = 0;
    std::size_t log_buckets_ = 0;
    bool equal_buckets_ = false;
};

}  // namespace qdist::detail
