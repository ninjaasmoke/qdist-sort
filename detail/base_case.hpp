// qdist: in-place k-way quantile distribution sort
// detail/base_case.hpp: small-range sorts, worst-case fallback, presortedness guard.
#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <utility>

#include "config.hpp"

namespace qdist::detail {

template <class It, class Comp>
void insertion_sort(It first, It last, Comp comp) {
    if (first == last) return;
    for (It cur = first + 1; cur != last; ++cur) {
        It sift = cur;
        It sift_1 = cur - 1;
        if (comp(*sift, *sift_1)) {
            auto tmp = std::move(*sift);
            do {
                *sift-- = std::move(*sift_1);
            } while (sift != first && comp(tmp, *--sift_1));
            *sift = std::move(tmp);
        }
    }
}

// Worst-case guarantee. Reached only when the depth budget is exhausted, which the
// bucket-balance bound makes vanishingly unlikely on non-adversarial input.
template <class It, class Comp>
void heap_sort(It first, It last, Comp comp) {
    std::make_heap(first, last, comp);
    std::sort_heap(first, last, comp);
}

// Insertion sort carrying an explicit displacement budget: the number of element shifts
// it may perform before conceding. Insertion sort costs Theta(n + Inv) where Inv is the
// inversion count, so the budget is a direct cap on Inv. Wasted work on a false positive
// is bounded by exactly that figure.
template <class It, class Comp>
bool partial_insertion_sort(It first, It last, Comp comp, std::size_t budget_limit) {
    if (first == last) return true;
    std::size_t budget = 0;
    for (It cur = first + 1; cur != last; ++cur) {
        if (budget > budget_limit) return false;
        It sift = cur;
        It sift_1 = cur - 1;
        if (comp(*sift, *sift_1)) {
            auto tmp = std::move(*sift);
            do {
                *sift-- = std::move(*sift_1);
            } while (sift != first && comp(tmp, *--sift_1));
            *sift = std::move(tmp);
            budget += static_cast<std::size_t>(cur - sift);
        }
    }
    return true;
}

enum class Trend { kNone, kAscending, kDescending };

// Evenly spaced probe of the range. O(kMonotonicProbes) regardless of n, so it is
// safe to run at every recursion level. An all-equal range reports kAscending, which
// routes it into partial_insertion_sort and completes it in one pass with zero moves.
template <class It, class Comp>
Trend probe_trend(It first, It last, Comp comp) {
    const auto n = static_cast<std::size_t>(last - first);
    const std::size_t probes = n < config::kMonotonicProbes ? n : config::kMonotonicProbes;
    if (probes < 3) return Trend::kNone;
    const std::size_t stride = n / probes;

    bool ascending = true;
    bool descending = true;
    It prev = first;
    for (std::size_t i = 1; i < probes; ++i) {
        It cur = first + static_cast<std::ptrdiff_t>(i * stride);
        if (comp(*cur, *prev)) ascending = false;
        if (comp(*prev, *cur)) descending = false;
        if (!ascending && !descending) return Trend::kNone;
        prev = cur;
    }
    return ascending ? Trend::kAscending : Trend::kDescending;
}

// Cheap adaptation to already-ordered input. Returns true if the range is now sorted.
//
// The O(1) probe is the gate: 48 evenly spaced samples must be monotone before any
// linear work is committed. Getting 47 consecutive ascending samples from a random
// permutation has probability 1/47!, so a false positive is not a practical concern and
// the budget handed to partial_insertion_sort can be generous. Setting it to n admits
// any input with Inv <= n, which is exactly the locally perturbed class, at a cost of
// about 2n operations. A false positive costs one bailed pass.
template <class It, class Comp>
bool handle_presorted(It first, It last, Comp comp) {
    const auto n = static_cast<std::size_t>(last - first);
    switch (probe_trend(first, last, comp)) {
        case Trend::kAscending:
            return partial_insertion_sort(first, last, comp, n);
        case Trend::kDescending: {
            // Verify the whole range is non-increasing before committing to a reverse.
            It p = first;
            while (p + 1 != last && !comp(*p, *(p + 1))) ++p;
            if (p + 1 == last) {
                std::reverse(first, last);
                return true;
            }
            // A long descending prefix is still worth banking: reversing it converts the
            // range into an ascending prefix, which the insertion pass below can extend.
            const auto prefix = static_cast<std::size_t>(p - first) + 1;
            if (prefix > n / 2) {
                std::reverse(first, p + 1);
                return partial_insertion_sort(first, last, comp, n);
            }
            return false;
        }
        case Trend::kNone:
        default:
            return false;
    }
}

}  // namespace qdist::detail
