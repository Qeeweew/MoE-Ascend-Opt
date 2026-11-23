#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <cstdlib>
#include <limits>
#include <sys/mman.h>
#include <unistd.h>
#include <type_traits>
#include <utility>
#include <vector>

namespace cpu_moe {
// Weight repacking overwrites every element, including padded rows. Skipping
// scalar value-initialization lets the owning NUMA workers first-touch pages
// while packing, instead of having one launcher zero all output buffers first.
// This allocator is deliberately restricted to the packed parameter vectors;
// activation vectors retain ordinary zero-initializing std::allocator behavior.
template<class T>
struct PackedWeightAllocator : std::allocator<T> {
    static_assert(std::is_trivial<T>::value, "packed weight storage must be trivial");
    template<class U> struct rebind { using other = PackedWeightAllocator<U>; };
    PackedWeightAllocator() noexcept = default;
    template<class U> PackedWeightAllocator(const PackedWeightAllocator<U>&) noexcept {}
    T* allocate(std::size_t count) {
        if (count == 0) return nullptr;
        const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
        if (count > (std::numeric_limits<std::size_t>::max() - page + 1) / sizeof(T))
            throw std::bad_alloc();
        const auto bytes = (count * sizeof(T) + page - 1) / page * page;
        void* buffer = nullptr;
        if (::posix_memalign(&buffer, page, bytes) != 0) throw std::bad_alloc();
        // Streaming input frees small buffers between experts. malloc can
        // recycle their already-faulted pages into an output on another NUMA
        // node. A page-exclusive allocation lets us discard that residency
        // without touching allocator metadata or a neighbouring live vector.
        // Repack workers then perform the actual first writes on their node.
        if (::madvise(buffer, bytes, MADV_DONTNEED) != 0) {
            ::free(buffer);
            throw std::bad_alloc();
        }
        return static_cast<T*>(buffer);
    }
    void deallocate(T* buffer, std::size_t) noexcept { ::free(buffer); }
    template<class U> void construct(U* p) { ::new (static_cast<void*>(p)) U; }
    template<class U, class... Args> void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
};
template<class T> using PackedWeightVector = std::vector<T, PackedWeightAllocator<T>>;
}  // namespace cpu_moe
