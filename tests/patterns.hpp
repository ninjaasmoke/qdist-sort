// Shared input generators for tests and benchmarks.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace qbench {

struct Boxed {
    int key = 0;
    std::string pad;

    Boxed() = default;
    explicit Boxed(int k) : key(k), pad(24, static_cast<char>('a' + (k & 15))) {}
    Boxed(const Boxed& o) : key(o.key), pad(o.pad) {}  // suppresses trivial copyability
    Boxed(Boxed&&) noexcept = default;
    Boxed& operator=(const Boxed&) = default;
    Boxed& operator=(Boxed&&) noexcept = default;
    ~Boxed() = default;

    friend bool operator<(const Boxed& a, const Boxed& b) { return a.key < b.key; }
    friend bool operator>(const Boxed& a, const Boxed& b) { return b.key < a.key; }
    friend bool operator==(const Boxed& a, const Boxed& b) {
        return a.key == b.key && a.pad == b.pad;
    }
};

template <class T>
T make_value(std::int64_t x);

template <>
inline int make_value<int>(std::int64_t x) {
    return static_cast<int>(x);
}
template <>
inline std::uint64_t make_value<std::uint64_t>(std::int64_t x) {
    return static_cast<std::uint64_t>(x) * 2654435761ULL;
}
template <>
inline double make_value<double>(std::int64_t x) {
    return static_cast<double>(x) * 0.5 + 1.0;
}
template <>
inline std::string make_value<std::string>(std::int64_t x) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "key-%012lld", static_cast<long long>(x));
    return std::string(buf);
}
template <>
inline Boxed make_value<Boxed>(std::int64_t x) {
    return Boxed(static_cast<int>(x));
}

enum class Pattern {
    kRandom,
    kAscending,
    kDescending,
    kOrganPipe,
    kAllEqual,
    kFewUniques,
    kSawtooth,
    kMostlySorted,
};

inline const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::kRandom: return "random";
        case Pattern::kAscending: return "ascending";
        case Pattern::kDescending: return "descending";
        case Pattern::kOrganPipe: return "organ-pipe";
        case Pattern::kAllEqual: return "all-equal";
        case Pattern::kFewUniques: return "few-uniques";
        case Pattern::kSawtooth: return "sawtooth";
        case Pattern::kMostlySorted: return "mostly-sorted";
    }
    return "?";
}

inline constexpr Pattern kAllPatterns[] = {
    Pattern::kRandom,     Pattern::kAscending,   Pattern::kDescending,  Pattern::kOrganPipe,
    Pattern::kAllEqual,   Pattern::kFewUniques,  Pattern::kSawtooth,    Pattern::kMostlySorted,
};

template <class T>
std::vector<T> generate(Pattern pattern, std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<std::int64_t> keys(n);
    switch (pattern) {
        case Pattern::kRandom:
            for (auto& k : keys) k = static_cast<std::int64_t>(rng() % 1000000007ULL);
            break;
        case Pattern::kAscending:
            std::iota(keys.begin(), keys.end(), 0);
            break;
        case Pattern::kDescending:
            std::iota(keys.begin(), keys.end(), 0);
            std::reverse(keys.begin(), keys.end());
            break;
        case Pattern::kOrganPipe:
            for (std::size_t i = 0; i < n; ++i) {
                keys[i] = static_cast<std::int64_t>(i < n / 2 ? i : n - i);
            }
            break;
        case Pattern::kAllEqual:
            std::fill(keys.begin(), keys.end(), 42);
            break;
        case Pattern::kFewUniques:
            for (auto& k : keys) k = static_cast<std::int64_t>(rng() % 16);
            break;
        case Pattern::kSawtooth:
            for (std::size_t i = 0; i < n; ++i) keys[i] = static_cast<std::int64_t>(i % 128);
            break;
        case Pattern::kMostlySorted:
            std::iota(keys.begin(), keys.end(), 0);
            for (std::size_t i = 0; i + 1 < n; i += 64) {
                std::swap(keys[i], keys[i + rng() % std::min<std::size_t>(64, n - i)]);
            }
            break;
    }
    std::vector<T> out;
    out.reserve(n);
    for (auto k : keys) out.push_back(make_value<T>(k));
    return out;
}

}  // namespace qbench
