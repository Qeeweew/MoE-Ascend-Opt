// Registered host allocations are Tensor-owned, including views held by loaders.
#include "common.h"
#include <numaif.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <memory>

namespace dsv41 {
namespace {
struct Mapping {
    void *pointer = nullptr;
    size_t bytes;
    int device;
    bool registered = false, acl_allocation;
    Mapping(size_t n, int dev, bool use_acl) : bytes(n), device(dev), acl_allocation(use_acl) {}
    ~Mapping() {
        if (!pointer)
            return;
        try {
            c10_npu::NPUGuard guard(c10::Device(c10::DeviceType::PrivateUse1, device));
            if (registered) {
                acl_check(aclrtSynchronizeDevice(), "retire host DMA");
                acl_check(aclrtHostUnregister(pointer), "aclrtHostUnregister");
            }
            if (acl_allocation)
                acl_check(aclrtFreeHost(pointer), "aclrtFreeHost");
            else
                TORCH_CHECK(munmap(pointer, bytes) == 0, "munmap: ", strerror(errno));
        } catch (const std::exception &e) {
            // Never unmap still-registered memory after a failed retirement.
            TORCH_WARN("host mapping retirement failed: ", e.what());
        }
    }
};
class HostBuffer : public torch::CustomClassHolder {
    at::Tensor tensor_;

  public:
    HostBuffer(std::vector<int64_t> shape, int64_t device, int64_t node, bool use_acl) {
        TORCH_CHECK(!shape.empty() && device >= 0 && device <= INT16_MAX && node >= -1,
                    "invalid registered host allocation");
        int64_t bytes = 1;
        for (auto extent : shape) {
            TORCH_CHECK(extent > 0 && extent <= INT64_MAX / bytes, "invalid host byte extent");
            bytes *= extent;
        }
        c10_npu::NPUGuard guard(c10::Device(c10::DeviceType::PrivateUse1, device));
        auto mapping = std::make_shared<Mapping>(bytes, device, use_acl);
        if (use_acl) {
            TORCH_CHECK(node == -1, "NUMA policy requires mmap allocation");
            acl_check(aclrtMallocHost(&mapping->pointer, bytes), "aclrtMallocHost");
        } else {
            mapping->pointer =
                mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapping->pointer == MAP_FAILED) {
                mapping->pointer = nullptr;
                TORCH_CHECK(false, "mmap: ", strerror(errno));
            }
        }
        if (node >= 0) {
            constexpr int bits = sizeof(unsigned long) * 8;
            std::vector<unsigned long> mask(node / bits + 1);
            mask[node / bits] = 1UL << (node % bits);
            TORCH_CHECK(
                mbind(mapping->pointer, bytes, MPOL_BIND, mask.data(), mask.size() * bits, 0) == 0,
                "mbind: ", strerror(errno));
            // Fault under the VMA policy before registration, without changing worker affinity.
            memset(mapping->pointer, 0, bytes);
        }
        acl_check(
            aclrtHostRegisterV2(mapping->pointer, bytes, ACL_HOST_REG_MAPPED | ACL_HOST_REG_PINNED),
            "aclrtHostRegisterV2");
        mapping->registered = true;
        tensor_ = at::from_blob(
            mapping->pointer, shape, [mapping](void *) {},
            at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    }
    at::Tensor tensor() const {
        TORCH_CHECK(tensor_.defined(), "host buffer is closed");
        return tensor_;
    }
    void close() {
        tensor_ = at::Tensor();
    }
};
std::vector<int64_t> page_nodes(const at::Tensor &tensor, int64_t count) {
    TORCH_CHECK(tensor.device().is_cpu() && tensor.is_contiguous() && tensor.numel() && count > 0,
                "page query requires a live contiguous CPU tensor");
    int64_t bytes = tensor.numel() * tensor.element_size(), page = sysconf(_SC_PAGESIZE);
    int64_t pages = (bytes + page - 1) / page;
    count = std::min(count, pages);
    std::vector<void *> addresses;
    std::vector<int> status(count);
    for (int64_t i = 0; i < count; ++i)
        addresses.push_back(static_cast<char *>(tensor.data_ptr()) + (pages * i / count) * page);
    TORCH_CHECK(move_pages(0, count, addresses.data(), nullptr, status.data(), 0) == 0,
                "move_pages: ", strerror(errno));
    return std::vector<int64_t>(status.begin(), status.end());
}
int64_t physical_device(int64_t device) {
    int32_t physical = -1;
    acl_check(aclrtGetPhyDevIdByUserDevId(device, &physical), "aclrtGetPhyDevIdByUserDevId");
    return physical;
}
} // namespace
void register_host_memory(torch::Library &m) {
    m.class_<HostBuffer>("HostBuffer")
        .def(torch::init<std::vector<int64_t>, int64_t, int64_t, bool>())
        .def("tensor", &HostBuffer::tensor)
        .def("close", &HostBuffer::close);
    m.def("page_nodes(Tensor tensor, int count) -> int[]", &page_nodes);
    m.def("physical_device(int device) -> int", &physical_device);
}
} // namespace dsv41
