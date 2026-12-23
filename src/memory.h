// Large blocks of memory on large pages, where the system offers them. Random access is much faster that way.
#pragma once
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(_WIN32)
#include <malloc.h>
inline void* aligned_block(size_t align, size_t bytes) { return _aligned_malloc(bytes, align); }
struct FreeBlock { void operator()(void* p) const { _aligned_free(p); } };
#else
inline void* aligned_block(size_t align, size_t bytes) { return std::aligned_alloc(align, bytes); }
struct FreeBlock { void operator()(void* p) const { std::free(p); } };
#endif
template <class T>
using Block = std::unique_ptr<T, FreeBlock>;

// Zeroed memory for `count` plain objects.
template <class T>
Block<T> allocate_block(size_t count = 1) {
    constexpr size_t PAGE = 2 * 1024 * 1024;
    const size_t bytes = (count * sizeof(T) + PAGE - 1) / PAGE * PAGE;
    void* p = aligned_block(PAGE, bytes);
    if (!p) throw std::bad_alloc();
#if defined(__linux__)
    madvise(p, bytes, MADV_HUGEPAGE);
#endif
    std::memset(p, 0, bytes);
    return Block<T>(static_cast<T*>(p));
}
