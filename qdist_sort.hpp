// qdist: in-place k-way quantile distribution sort
//
// Splitters are empirical quantiles of an oversampled random sample, so every bucket is
// bounded at (1+eps)*n/k with high probability and recursion depth is log_k(n) rather
// than log2(n). The comparison count is unchanged at n*log2(n). The win comes from about
// log2(k) times fewer streaming passes over memory, a branchless classifier, and
// block-granular moves.
//
// Requires C++20. Value type must be MoveConstructible, MoveAssignable and
// CopyConstructible, since splitters are copied out of the sample.
#pragma once

#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <vector>

#include "detail/base_case.hpp"
#include "detail/block_permute.hpp"
#include "detail/classifier.hpp"
#include "detail/config.hpp"
#include "detail/sampler.hpp"

namespace qdist {

namespace detail {

template <class It>
struct Task {
    It first;
    It last;
    std::size_t depth;
};

template <class It, class Comp, class T>
void sort_loop(It first, It last, Comp comp, Storage<T>& st) {
    std::vector<Task<It>> stack;
    stack.reserve(256);
    stack.push_back({first, last, floor_log2(static_cast<std::size_t>(last - first)) + 4});

    while (!stack.empty()) {
        const Task<It> task = stack.back();
        stack.pop_back();
        const std::size_t n = static_cast<std::size_t>(task.last - task.first);

        if (n <= config::kBaseCaseSize) {
            insertion_sort(task.first, task.last, comp);
            continue;
        }
        if (task.depth == 0) [[unlikely]] {
            heap_sort(task.first, task.last, comp);
            continue;
        }
        if (handle_presorted(task.first, task.last, comp)) continue;
        if (!build_classifier(task.first, task.last, comp, st.classifier, st.splitters,
                              st.rng_state)) [[unlikely]] {
            heap_sort(task.first, task.last, comp);
            continue;
        }

        const std::size_t num_dest = st.classifier.num_dest_buckets();
        const bool equal_buckets = st.classifier.equal_buckets();
        run_partition(task.first, task.last, comp, st);

        for (std::size_t b = 0; b < num_dest; ++b) {
            if (equal_buckets && (b & 1u)) continue;  // run of equal keys: already sorted
            const std::size_t size = st.bucket_size[b];
            if (size <= 1) continue;
            It bucket_first = task.first + static_cast<std::ptrdiff_t>(st.bucket_start[b]);
            if (size == n) [[unlikely]] {  // splitters achieved nothing; bound the damage
                heap_sort(bucket_first, bucket_first + static_cast<std::ptrdiff_t>(size), comp);
                continue;
            }
            stack.push_back({bucket_first, bucket_first + static_cast<std::ptrdiff_t>(size),
                             task.depth - 1});
        }
    }
}

}  // namespace detail

template <std::random_access_iterator It, class Comp = std::less<>>
    requires std::sortable<It, Comp>
void sort(It first, It last, Comp comp = Comp{}) {
    using T = std::iter_value_t<It>;
    const auto n = static_cast<std::size_t>(last - first);
    if (n <= config::kBaseCaseSize) {
        detail::insertion_sort(first, last, comp);
        return;
    }
    detail::Storage<T> storage;
    detail::sort_loop(first, last, comp, storage);
}

template <std::ranges::random_access_range R, class Comp = std::ranges::less,
          class Proj = std::identity>
    requires std::sortable<std::ranges::iterator_t<R>, Comp, Proj>
void sort(R&& range, Comp comp = Comp{}, Proj proj = Proj{}) {
    auto projected = [&comp, &proj](auto&& a, auto&& b) -> bool {
        return std::invoke(comp, std::invoke(proj, a), std::invoke(proj, b));
    };
    qdist::sort(std::ranges::begin(range), std::ranges::end(range), projected);
}

}  // namespace qdist
