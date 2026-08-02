// Benchmark harness.
// The input copy is made outside the timed region, every configuration is warmed up,
// and results are reported as best-of-N plus MAD over repeats.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "tests/patterns.hpp"
#include "qdist_sort.hpp"

namespace {

constexpr int kRepeats = 9;

struct Stat {
    double best_ns_per_element;
    double mad_ns_per_element;
};

// Reported as the minimum over repeats, not the mean. Interference from other cores,
// frequency scaling and page faults can only ever add time, so the minimum is the
// consistent estimator of the machine's actual throughput, whereas averaging mixes in a
// noise distribution with an unbounded upper tail. The spread column is the median
// absolute deviation, kept as a warning flag: if it is large relative to the minimum
// then the measurement environment is unreliable and the number should not be trusted.
template <class T, class SortFn>
Stat measure(const std::vector<T>& input, SortFn sort_fn) {
    std::vector<double> samples;
    samples.reserve(kRepeats);
    std::vector<T> scratch(input.size());

    for (int i = 0; i < kRepeats + 1; ++i) {
        scratch = input;  // outside the timed region
        const auto t0 = std::chrono::steady_clock::now();
        sort_fn(scratch);
        const auto t1 = std::chrono::steady_clock::now();
        if (i == 0) continue;  // warmup
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        samples.push_back(ns / static_cast<double>(input.size()));
    }
    std::sort(samples.begin(), samples.end());
    const double best = samples.front();
    const double median = samples[samples.size() / 2];
    std::vector<double> deviations;
    deviations.reserve(samples.size());
    for (double s : samples) deviations.push_back(std::fabs(s - median));
    std::sort(deviations.begin(), deviations.end());
    return {best, deviations[deviations.size() / 2]};
}

template <class T>
void run(const char* type_label, std::size_t n, const std::string& pattern_filter) {
    std::printf("\n%s  n=%zu   (ns per element, best-of-9 +/- MAD)\n", type_label, n);
    std::printf("  %-14s %14s %14s %10s\n", "pattern", "std::sort", "qdist::sort", "speedup");
    double worst = 1e9;
    const char* worst_pattern = "";

    for (auto pattern : qbench::kAllPatterns) {
        if (pattern_filter != "all" && pattern_filter != qbench::pattern_name(pattern)) continue;
        const auto input = qbench::generate<T>(pattern, n, 1234);
        const Stat s = measure(input, [](std::vector<T>& v) { std::sort(v.begin(), v.end()); });
        const Stat q = measure(input, [](std::vector<T>& v) { qdist::sort(v.begin(), v.end()); });
        const double speedup = s.best_ns_per_element / q.best_ns_per_element;
        if (speedup < worst) {
            worst = speedup;
            worst_pattern = qbench::pattern_name(pattern);
        }
        std::printf("  %-14s %8.2f+-%-4.2f %8.2f+-%-4.2f %9.2fx\n", qbench::pattern_name(pattern),
                    s.best_ns_per_element, s.mad_ns_per_element, q.best_ns_per_element,
                    q.mad_ns_per_element, speedup);
    }
    std::printf("  worst case: %.2fx on %s\n", worst, worst_pattern);
}

}  // namespace

int main(int argc, char** argv) {
    const std::size_t n = argc > 1 ? static_cast<std::size_t>(std::atoll(argv[1])) : 10000000;
    // Optional arguments restrict the type and pattern matrix, so the development loop
    // can iterate on one cell in seconds instead of minutes.
    const std::string only = argc > 2 ? argv[2] : "all";
    const std::string pat = argc > 3 ? argv[3] : "all";
    const auto want = [&](const char* t) { return only == "all" || only == t; };

    if (want("int")) run<int>("int", n, pat);
    if (want("uint64")) run<std::uint64_t>("uint64", n, pat);
    if (want("double")) run<double>("double", n, pat);
    if (want("string")) run<std::string>("string", n / 10, pat);
    if (want("boxed")) run<qbench::Boxed>("boxed(non-trivial)", n / 10, pat);
    return 0;
}
