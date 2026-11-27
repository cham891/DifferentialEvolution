#pragma once

#include <new>        // std::align_val_t, ::operator new[], ::operator delete[]
#include <cstddef>    // std::size_t
#include <algorithm>  // std::fill_n

template <typename T, std::size_t Alignment = 32>
class AlignedBuffer {
private:
    std::size_t size_;
    T* data_;

public:
    explicit AlignedBuffer(std::size_t count)
        : size_(count),
          data_(static_cast<T*>(::operator new[](count * sizeof(T), std::align_val_t{Alignment}))) {}

    AlignedBuffer(std::size_t count, T init_val)
        : AlignedBuffer(count) {
        std::fill_n(data_, size_, init_val);
    }

    ~AlignedBuffer() {
        if (data_ != nullptr) {
            ::operator delete[](data_, std::align_val_t{Alignment});
        }
    }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : size_(other.size_), data_(other.data_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            if (data_ != nullptr) {
                ::operator delete[](data_, std::align_val_t{Alignment});
            }
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    T& operator[](std::size_t i) noexcept { return data_[i]; }
    const T& operator[](std::size_t i) const noexcept { return data_[i]; }
    std::size_t size() const noexcept { return size_; }
};