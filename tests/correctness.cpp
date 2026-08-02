// Differential correctness suite: every result must equal std::sort's on the same input,
// which simultaneously proves sortedness and multiset preservation.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "patterns.hpp"
#include "qdist_sort.hpp"

namespace {

std::size_t g_checks = 0;
std::size_t g_failures = 0;

void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
}

const std::size_t kSizes[] = {0,   1,   2,   3,   7,    15,   31,   32,   33,   63,
                              64,  65,  127, 128, 129,  255,  256,  257,  511,  512,
                              513, 999, 1024, 1025, 4095, 4096, 4097, 50000, 200000};

template <class T, class Comp>
void check_case(qbench::Pattern pattern, std::size_t n, std::uint64_t seed, Comp comp,
                const char* label) {
    auto input = qbench::generate<T>(pattern, n, seed);
    auto actual = input;
    auto expected = input;

    qdist::sort(actual.begin(), actual.end(), comp);
    std::stable_sort(expected.begin(), expected.end(),
                     [&](const T& a, const T& b) { return comp(a, b); });

    ++g_checks;
    if (actual != expected) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s n=%zu pattern=%s seed=%llu", label, n,
                      qbench::pattern_name(pattern), static_cast<unsigned long long>(seed));
        fail(buf);
    }
}

template <class T>
void run_type(const char* label) {
    for (auto pattern : qbench::kAllPatterns) {
        for (std::size_t n : kSizes) {
            check_case<T>(pattern, n, 0xC0FFEEu + n, std::less<T>{}, label);
        }
    }
    // Reverse ordering exercises the splitter tree with an inverted comparator.
    for (auto pattern : qbench::kAllPatterns) {
        check_case<T>(pattern, 4097, 7, std::greater<T>{}, label);
        check_case<T>(pattern, 50000, 11, std::greater<T>{}, label);
    }
    // Randomised seeds over the boundary sizes, where block and bucket edges interact.
    for (std::uint64_t seed = 0; seed < 60; ++seed) {
        check_case<T>(qbench::Pattern::kRandom, 500 + seed * 37, seed, std::less<T>{}, label);
        check_case<T>(qbench::Pattern::kFewUniques, 500 + seed * 37, seed, std::less<T>{}, label);
    }
}

void run_projection() {
    auto data = qbench::generate<qbench::Boxed>(qbench::Pattern::kRandom, 30000, 5);
    auto actual = data;
    auto expected = data;
    qdist::sort(actual, std::less<int>{}, &qbench::Boxed::key);
    std::stable_sort(expected.begin(), expected.end(),
                     [](const auto& a, const auto& b) { return a.key < b.key; });
    ++g_checks;
    if (actual != expected) fail("range overload with projection");
}

}  // namespace

int main() {
    run_type<int>("int");
    run_type<std::uint64_t>("uint64");
    run_type<double>("double");
    run_type<std::string>("string");
    run_type<qbench::Boxed>("boxed");
    run_projection();

    std::printf("correctness: %zu checks, %zu failures\n", g_checks, g_failures);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
