// qdist: in-place k-way quantile distribution sort
// detail/raw_array.hpp: aligned uninitialised storage.
#pragma once

#include <cstddef>
#include <new>
#include <type_traits>
#include <utility>

namespace qdist::detail {

// Owns correctly aligned storage for `capacity` objects of T without constructing any.
// The classification buffers need this because a sort must not require its value type
// to be DefaultConstructible, and because aligned operator new is the only way to
// honour alignof(T) above __STDCPP_DEFAULT_NEW_ALIGNMENT__.
template <class T>
class RawArray {
  public:
    RawArray() = default;
    explicit RawArray(std::size_t capacity) { reset(capacity); }
    RawArray(const RawArray&) = delete;
    RawArray& operator=(const RawArray&) = delete;
    ~RawArray() { release(); }

    void reset(std::size_t capacity) {
        release();
        if (capacity == 0) return;
        data_ = static_cast<T*>(
            ::operator new(capacity * sizeof(T), std::align_val_t{alignof(T)}));
        capacity_ = capacity;
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t capacity() const noexcept { return capacity_; }

  private:
    void release() noexcept {
        if (data_ != nullptr) {
            ::operator delete(static_cast<void*>(data_), std::align_val_t{alignof(T)});
        }
        data_ = nullptr;
        capacity_ = 0;
    }

    T* data_ = nullptr;
    std::size_t capacity_ = 0;
};

template <class T, class U>
inline void raw_construct(T* slot, U&& value) {
    ::new (static_cast<void*>(slot)) T(std::forward<U>(value));
}

template <class T>
inline void raw_destroy(T* slot) noexcept {
    if constexpr (!std::is_trivially_destructible_v<T>) slot->~T();
}

}  // namespace qdist::detail
