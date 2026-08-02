// qdist: in-place k-way quantile distribution sort
// detail/block_permute.hpp: classification buffers and the in-place block permutation.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <type_traits>
#include <utility>

#include "classifier.hpp"
#include "config.hpp"
#include "raw_array.hpp"

namespace qdist::detail {

#ifdef QDIST_INSTRUMENT
struct Counters {
    std::uint64_t levels = 0;
    std::uint64_t elements_classified = 0;
    std::uint64_t block_swaps = 0;
};
inline Counters& counters() {
    static thread_local Counters c;
    return c;
}
#endif

// All auxiliary state for one top-level sort call: O(k*B) buffers plus O(k) counters.
// Allocated once and reused by every subtask, so recursion adds nothing but the task
// stack itself.
template <class T>
struct Storage {
    static constexpr std::size_t kBlock = config::block_size<T>();

    Storage() {
        buffers.reset(config::kMaxDestBuckets * kBlock);
        splitters.reset(config::kMaxBuckets);
        classifier.allocate();
    }

    RawArray<T> buffers;
    RawArray<T> splitters;
    Classifier<T> classifier;
    std::array<std::size_t, config::kMaxDestBuckets> buffer_count{};
    std::array<std::size_t, config::kMaxDestBuckets> bucket_size{};
    std::array<std::size_t, config::kMaxDestBuckets> block_count{};
    std::array<std::size_t, config::kMaxDestBuckets> block_cursor{};
    std::array<std::size_t, config::kMaxDestBuckets + 1> bucket_start{};
    std::array<std::size_t, config::kMaxDestBuckets + 1> block_start{};
    std::uint64_t rng_state = 0x243F6A8885A308D3ULL;
};

// Relocate `count` elements rightwards to a possibly overlapping destination.
template <class It>
void move_right(It src_first, std::size_t count, It dst_first) {
    using V = typename std::iterator_traits<It>::value_type;
    if (count == 0 || src_first == dst_first) return;
    if constexpr (std::is_trivially_copyable_v<V> && std::contiguous_iterator<It>) {
        std::memmove(static_cast<void*>(std::to_address(dst_first)),
                     static_cast<const void*>(std::to_address(src_first)),
                     count * sizeof(V));
    } else {
        std::move_backward(src_first, src_first + static_cast<std::ptrdiff_t>(count),
                           dst_first + static_cast<std::ptrdiff_t>(count));
    }
}

// Drain `count` elements out of a classification buffer into the array. The buffer and
// the destination never overlap, so this is a straight copy. For a trivially copyable
// type with a compile-time constant count it collapses to a handful of vector moves
// instead of `count` separate load/store pairs.
template <class T, class It>
inline void drain_buffer(T* src, std::size_t count, It dst) {
    if (count == 0) return;
    if constexpr (std::is_trivially_copyable_v<T> && std::contiguous_iterator<It>) {
        std::memcpy(static_cast<void*>(std::to_address(dst)), static_cast<const void*>(src),
                    count * sizeof(T));
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            *dst = std::move(src[i]);
            raw_destroy(src + i);
            ++dst;
        }
    }
}

// One distribution level. Log is the compile-time bucket exponent so the classifier
// descent unrolls; the caller hoists the dispatch out of the element loop.
//
// Phase 1  scan and buffer      elements are appended to one of k buffers of B slots.
//                               A full buffer is flushed to a write cursor. A flush of
//                               B elements can only follow B reads, so
//                               write_cursor <= read_cursor holds and no unread element
//                               is ever overwritten. This is what makes it in-place.
// Phase 2  group blocks         the flushed prefix holds whole single-bucket blocks in
//                               arbitrary order. An in-place swap permutation groups
//                               them by bucket. A block's bucket is recovered by
//                               re-classifying its first element, so no per-block
//                               ownership table is stored.
// Phase 3  expand and fill      shift each bucket's block run right into its final
//                               region, highest bucket first, then append the residual
//                               buffer contents.
template <std::size_t Log, class It, class Comp, class T>
void partition_level(It first, It last, Comp comp, Storage<T>& st) {
    constexpr std::size_t kBlock = Storage<T>::kBlock;
    const std::size_t num_dest = st.classifier.num_dest_buckets();
    const std::size_t n = static_cast<std::size_t>(last - first);

    T* const buffers = st.buffers.data();
    std::fill_n(st.buffer_count.begin(), num_dest, std::size_t{0});
    std::fill_n(st.block_count.begin(), num_dest, std::size_t{0});

    // --- Phase 1: classify into block buffers, flushing full blocks in place ---
    //
    // Elements are consumed in batches of U so their classifier descents interleave.
    // The in-place invariant survives batching: after appending the j-th element of a
    // batch, total appends = base+j+1 and total flushed = kBlock * flushes <= appends,
    // so `write` never reaches base+j+1 and the not-yet-consumed tail of the batch is
    // untouched. Only the residual buffer occupancy and the flush count are maintained
    // per element. Bucket sizes are reconstructed from them afterwards, which keeps one
    // load-modify-store out of the innermost loop.
    constexpr std::size_t U = config::kClassifyUnroll;
    It write = first;
    It read = first;
    It batch_end = last - static_cast<std::ptrdiff_t>(n % U);
    std::size_t ids[U];
    const T* px[U];

    while (read != batch_end) {
        for (std::size_t u = 0; u < U; ++u) {
            px[u] = std::addressof(*(read + static_cast<std::ptrdiff_t>(u)));
        }
        st.classifier.template classify_batch<Log, U>(px, ids, comp);
        for (std::size_t u = 0; u < U; ++u) {
            const std::size_t bucket = ids[u];
            T* const slot = buffers + bucket * kBlock;
            std::size_t c = st.buffer_count[bucket];
            raw_construct(slot + c, std::move(*(read + static_cast<std::ptrdiff_t>(u))));
            ++c;
            if (c == kBlock) {
                assert(static_cast<std::size_t>(write - first) + kBlock <=
                       static_cast<std::size_t>(read - first) + u + 1);
                drain_buffer(slot, kBlock, write);
                write += static_cast<std::ptrdiff_t>(kBlock);
                ++st.block_count[bucket];
                c = 0;
            }
            st.buffer_count[bucket] = c;
        }
        read += static_cast<std::ptrdiff_t>(U);
    }
    for (; read != last; ++read) {
        const std::size_t bucket = st.classifier.template classify<Log>(*read, comp);
        T* const slot = buffers + bucket * kBlock;
        std::size_t c = st.buffer_count[bucket];
        raw_construct(slot + c, std::move(*read));
        ++c;
        if (c == kBlock) {
            drain_buffer(slot, kBlock, write);
            write += static_cast<std::ptrdiff_t>(kBlock);
            ++st.block_count[bucket];
            c = 0;
        }
        st.buffer_count[bucket] = c;
    }

    const std::size_t num_blocks = static_cast<std::size_t>(write - first) / kBlock;
#ifdef QDIST_INSTRUMENT
    ++counters().levels;
    counters().elements_classified += n;
#endif

    st.block_start[0] = 0;
    st.bucket_start[0] = 0;
    for (std::size_t b = 0; b < num_dest; ++b) {
        st.bucket_size[b] = st.block_count[b] * kBlock + st.buffer_count[b];
        st.block_start[b + 1] = st.block_start[b] + st.block_count[b];
        st.bucket_start[b + 1] = st.bucket_start[b] + st.bucket_size[b];
    }
    assert(st.block_start[num_dest] == num_blocks);
    assert(st.bucket_start[num_dest] == n);
    (void)num_blocks;
    (void)n;

    // --- Phase 2: group the flushed blocks by bucket ---
    // Every swap places at least one block permanently, so this terminates in at most
    // num_blocks swaps and moves each element O(1) times.
    for (std::size_t b = 0; b < num_dest; ++b) st.block_cursor[b] = st.block_start[b];
    for (std::size_t b = 0; b < num_dest; ++b) {
        while (st.block_cursor[b] < st.block_start[b + 1]) {
            It block = first + static_cast<std::ptrdiff_t>(st.block_cursor[b] * kBlock);
            const std::size_t owner = st.classifier.classify_dynamic(*block, comp);
            if (owner == b) {
                ++st.block_cursor[b];
                continue;
            }
            std::size_t& target = st.block_cursor[owner];
            while (target < st.block_start[owner + 1] &&
                   st.classifier.classify_dynamic(
                       *(first + static_cast<std::ptrdiff_t>(target * kBlock)), comp) == owner) {
                ++target;
            }
            assert(target < st.block_start[owner + 1]);
            std::swap_ranges(block, block + static_cast<std::ptrdiff_t>(kBlock),
                             first + static_cast<std::ptrdiff_t>(target * kBlock));
            ++target;
#ifdef QDIST_INSTRUMENT
            ++counters().block_swaps;
#endif
        }
    }

    // --- Phase 3: expand block runs into final regions, highest bucket first ---
    // bucket_start[b] = block_start[b]*B + sum of lower remainders >= block_start[b]*B,
    // so every run moves rightwards; descending order keeps sources intact.
    for (std::size_t b = num_dest; b-- > 0;) {
        const std::size_t src = st.block_start[b] * kBlock;
        const std::size_t dst = st.bucket_start[b];
        const std::size_t span = st.block_count[b] * kBlock;
        assert(dst >= src);
        move_right(first + static_cast<std::ptrdiff_t>(src), span,
                   first + static_cast<std::ptrdiff_t>(dst));

        T* residual = buffers + b * kBlock;
        drain_buffer(residual, st.buffer_count[b],
                     first + static_cast<std::ptrdiff_t>(dst + span));
        assert(st.bucket_size[b] == span + st.buffer_count[b]);
    }
}

template <class It, class Comp, class T, std::size_t... Ls>
void dispatch_partition(std::index_sequence<Ls...>, std::size_t log_buckets, It first, It last,
                        Comp comp, Storage<T>& st) {
    ((Ls + 1 == log_buckets ? (partition_level<Ls + 1>(first, last, comp, st), void()) : void()),
     ...);
}

template <class It, class Comp, class T>
void run_partition(It first, It last, Comp comp, Storage<T>& st) {
    dispatch_partition(std::make_index_sequence<config::kLogBuckets>{},
                       st.classifier.log_buckets(), first, last, comp, st);
}

}  // namespace qdist::detail
