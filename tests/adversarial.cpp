// Adversarial and worst-case guarantees.
//  1. McIlroy's antiqsort adversary builds a killer input against qdist's own pivot
//     choices, which must still finish inside an O(n log n) comparison envelope.
//  2. Under -DQDIST_INSTRUMENT, reports the measured number of distribution levels to
//     verify the log_k(n) pass claim.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "patterns.hpp"
#include "qdist_sort.hpp"

namespace {

std::size_t g_failures = 0;

void expect(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

// McIlroy, "A Killer Adversary for Quicksort" (1999). Values stay gaseous until the
// sort's comparisons force them to solidify, so the input is built against whatever
// pivots this implementation actually picks.
class Adversary {
  public:
    explicit Adversary(std::size_t n) : n_(n), gas_(n + 1), val_(n, n + 1) {}

    bool operator()(int x, int y) {
        ++comparisons_;
        if (val_[x] == gas_ && val_[y] == gas_) {
            if (x == candidate_) {
                val_[x] = solid_++;
            } else {
                val_[y] = solid_++;
            }
        }
        if (val_[x] == gas_) {
            candidate_ = x;
        } else if (val_[y] == gas_) {
            candidate_ = y;
        }
        return val_[x] < val_[y];
    }

    std::vector<int> killer_input() {
        std::vector<int> indices(n_);
        std::iota(indices.begin(), indices.end(), 0);
        qdist::sort(indices.begin(), indices.end(), std::ref(*this));
        std::vector<int> out(n_);
        for (std::size_t i = 0; i < n_; ++i) out[i] = static_cast<int>(val_[i]);
        return out;
    }

    std::size_t comparisons() const { return comparisons_; }

  private:
    std::size_t n_;
    std::size_t gas_;
    std::size_t solid_ = 0;
    int candidate_ = 0;
    std::size_t comparisons_ = 0;
    std::vector<std::size_t> val_;
};

struct CountingLess {
    std::size_t* counter;
    template <class T>
    bool operator()(const T& a, const T& b) const {
        ++*counter;
        return a < b;
    }
};

void run_adversary(std::size_t n) {
    Adversary adversary(n);
    std::vector<int> killer = adversary.killer_input();

    std::size_t qdist_cmps = 0;
    auto data = killer;
    qdist::sort(data.begin(), data.end(), CountingLess{&qdist_cmps});

    std::size_t std_cmps = 0;
    auto reference = killer;
    std::sort(reference.begin(), reference.end(), CountingLess{&std_cmps});

    const double envelope = 20.0 * static_cast<double>(n) * std::log2(static_cast<double>(n));
    std::printf("adversary n=%zu: qdist=%zu cmps  std::sort=%zu cmps  envelope=%.0f\n", n,
                qdist_cmps, std_cmps, envelope);
    expect(data == reference, "adversarial input sorted correctly");
    expect(static_cast<double>(qdist_cmps) < envelope, "adversarial input within O(n log n)");
}

void run_pass_count() {
#ifdef QDIST_INSTRUMENT
    for (std::size_t n : {std::size_t{100000}, std::size_t{1000000}, std::size_t{10000000}}) {
        auto data = qbench::generate<int>(qbench::Pattern::kRandom, n, 99);
        qdist::detail::counters() = qdist::detail::Counters{};
        qdist::sort(data.begin(), data.end());
        const auto& c = qdist::detail::counters();
        const double amplification =
            static_cast<double>(c.elements_classified) / static_cast<double>(n);
        std::printf(
            "passes n=%9zu: levels=%4llu  element-visits/n=%5.2f  (binary quicksort would "
            "be %.1f)  block-swaps=%llu\n",
            n, static_cast<unsigned long long>(c.levels), amplification,
            std::log2(static_cast<double>(n)),
            static_cast<unsigned long long>(c.block_swaps));
        expect(amplification < std::log2(static_cast<double>(n)) / 2.0,
               "pass count well below binary quicksort");
    }
#else
    std::printf("passes: rebuild with -DQDIST_INSTRUMENT to measure\n");
#endif
}

void run_depth_stress() {
    // Many identical keys interleaved with a few distinct ones: the case that pushes a
    // two-way partitioner into quadratic behaviour.
    for (std::size_t n : {std::size_t{100000}, std::size_t{1000000}}) {
        std::vector<int> data(n);
        for (std::size_t i = 0; i < n; ++i) data[i] = (i % 1000 == 0) ? static_cast<int>(i) : 7;
        auto reference = data;
        qdist::sort(data.begin(), data.end());
        std::sort(reference.begin(), reference.end());
        expect(data == reference, "heavy-duplicate stress sorted correctly");
    }
}

}  // namespace

int main() {
    run_adversary(100000);
    run_adversary(1000000);
    run_depth_stress();
    run_pass_count();
    std::printf("adversarial: %zu failures\n", g_failures);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
