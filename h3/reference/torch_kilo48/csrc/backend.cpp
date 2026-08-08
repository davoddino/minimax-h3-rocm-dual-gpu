#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <Python.h>
#include <fcntl.h>
#include <hsa/hsa_ext_amd.h>
#include <hip/hip_runtime_api.h>
#include <sys/stat.h>
#include <unistd.h>

#include <ATen/Context.h>
#include <ATen/EmptyTensor.h>
#include <ATen/ExpandUtils.h>
#include <ATen/Tensor.h>
#include <ATen/core/enum_tag.h>
#include <ATen/core/grad_mode.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/ops/_fused_sdp_choice.h>
#include <ATen/ops/add.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/as_strided_cpu_dispatch.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/copy.h>
#include <ATen/ops/div.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/fill.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/layer_norm.h>
#include <ATen/ops/mm.h>
#include <ATen/ops/mul.h>
#include <ATen/ops/narrow.h>
#include <ATen/ops/rms_norm.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <ATen/ops/sub.h>
#include <ATen/ops/sum.h>
#include <ATen/ops/transpose.h>
#include <ATen/ops/view_native.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>
#include <c10/core/SymIntArrayRef.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <c10/util/Exception.h>
#include <c10/util/irange.h>
#include <torch/library.h>

#include "kernels.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace kilo48 {

constexpr std::size_t kMinimumAvailableRam = 3ull << 30;
constexpr std::size_t kMinimumFreeVramPerGpu = 3ull << 30;
constexpr std::size_t kBackingChunk = 512ull << 20;
constexpr std::size_t kVmmCacheLimit = 2ull << 30;
constexpr std::size_t kPeerStagingBytes = 64ull << 20;
constexpr std::size_t kMaxHostInputBytes = 1ull << 20;
constexpr auto kVramReleaseGrace = std::chrono::milliseconds(500);
std::atomic<bool> runtime_poisoned{false};
std::mutex vram_reservation_mutex;

struct VramOutOfMemory : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void hip_check(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    const auto message = std::string(operation) + ": " + hipGetErrorString(error);
    if (error == hipErrorOutOfMemory) {
      throw VramOutOfMemory(message);
    }
    throw std::runtime_error(message);
  }
}

#define KILO48_HIP_CHECK(operation) hip_check((operation), #operation)

std::size_t available_ram() {
  std::ifstream meminfo("/proc/meminfo");
  std::string key;
  std::size_t kib = 0;
  std::string unit;
  while (meminfo >> key >> kib >> unit) {
    if (key == "MemAvailable:") {
      return kib << 10;
    }
  }
  return 0;
}

std::size_t read_sysfs_counter(const std::string& path) {
  std::ifstream input(path);
  unsigned long long value = 0;
  TORCH_CHECK(
      input >> value,
      "KILO48 could not read physical VRAM counter ",
      path);
  TORCH_CHECK(
      value <= std::numeric_limits<std::size_t>::max(),
      "KILO48 physical VRAM counter overflows size_t: ",
      path);
  return static_cast<std::size_t>(value);
}

std::size_t physical_vram_free(int device) {
  std::array<char, 32> pci_bus_id{};
  KILO48_HIP_CHECK(hipDeviceGetPCIBusId(
      pci_bus_id.data(), static_cast<int>(pci_bus_id.size()), device));
  const std::string root =
      "/sys/bus/pci/devices/" + std::string(pci_bus_id.data()) + "/";
  const auto total = read_sysfs_counter(root + "mem_info_vram_total");
  const auto used = read_sysfs_counter(root + "mem_info_vram_used");
  TORCH_CHECK(
      used <= total,
      "KILO48 physical VRAM usage exceeds total on GPU ",
      device);
  return total - used;
}

std::size_t round_up(std::size_t value, std::size_t alignment) {
  if (alignment == 0 ||
      value > std::numeric_limits<std::size_t>::max() - alignment + 1) {
    return 0;
  }
  return (value + alignment - 1) / alignment * alignment;
}

std::size_t checked_lcm(std::size_t left, std::size_t right) {
  if (left == 0 || right == 0) {
    return 0;
  }
  const auto divisor = std::gcd(left, right);
  if (left / divisor > std::numeric_limits<std::size_t>::max() / right) {
    return 0;
  }
  return left / divisor * right;
}

struct PhysicalDeviceGuard {
  int original{-1};

  PhysicalDeviceGuard() {
    if (hipGetDevice(&original) != hipSuccess) {
      original = -1;
    }
  }

  ~PhysicalDeviceGuard() {
    if (original >= 0) {
      hipSetDevice(original);
    }
  }
};

struct VmmSegment {
  hipMemGenericAllocationHandle_t handle{};
  std::size_t offset{};
  std::size_t size{};
  int device{};
  bool mapped{};
};

struct OwnerSpans {
  std::array<void*, 2> pointers{};
  std::array<std::size_t, 2> bytes{};
};

void check_owner_local_pointer(
    const void* pointer,
    int device,
    const char* name) {
  hipPointerAttribute_t attributes{};
  KILO48_HIP_CHECK(hipPointerGetAttributes(&attributes, pointer));
  TORCH_CHECK(
      attributes.type == hipMemoryTypeDevice && attributes.isManaged == 0 &&
          attributes.device == device && attributes.devicePointer == pointer,
      name,
      " must be owner-local, non-managed device memory on GPU ",
      device);
}

class Kilo48Allocator;

struct VmmAllocation {
  void* base{};
  std::size_t requested{};
  std::size_t reserved{};
  Kilo48Allocator* owner{};
  std::vector<VmmSegment> segments;

  VmmAllocation() = default;
  VmmAllocation(const VmmAllocation&) = delete;
  VmmAllocation& operator=(const VmmAllocation&) = delete;

  hipError_t cleanup(const char** failed_operation) noexcept {
    PhysicalDeviceGuard physical_guard;
    for (auto segment = segments.rbegin(); segment != segments.rend(); ++segment) {
      if (!segment->mapped && !segment->handle) {
        continue;
      }
      auto error = hipSetDevice(segment->device);
      if (error != hipSuccess) {
        *failed_operation = "hipSetDevice during VMM cleanup";
        return error;
      }
      if (segment->mapped) {
        auto* address = static_cast<std::uint8_t*>(base) + segment->offset;
        error = hipMemUnmap(address, segment->size);
        if (error != hipSuccess) {
          *failed_operation = "hipMemUnmap";
          return error;
        }
        segment->mapped = false;
      }
      if (segment->handle) {
        error = hipMemRelease(segment->handle);
        if (error != hipSuccess) {
          *failed_operation = "hipMemRelease";
          return error;
        }
        segment->handle = {};
      }
    }
    if (base != nullptr && reserved != 0) {
      const auto error = hipMemAddressFree(base, reserved);
      if (error != hipSuccess) {
        *failed_operation = "hipMemAddressFree";
        return error;
      }
      base = nullptr;
    }
    return hipSuccess;
  }

  ~VmmAllocation() {
    const char* operation = nullptr;
    const auto error = cleanup(&operation);
    if (error != hipSuccess) {
      runtime_poisoned.store(true, std::memory_order_release);
      std::fprintf(
          stderr,
          "KILO48 VMM cleanup failed in %s: %s; runtime poisoned\n",
          operation,
          hipGetErrorString(error));
    }
  }
};

hipMemAllocationProp allocation_property(int device) {
  hipMemAllocationProp property{};
  property.type = hipMemAllocationTypePinned;
  property.location.type = hipMemLocationTypeDevice;
  property.location.id = device;
  return property;
}

std::unique_ptr<VmmAllocation> make_vmm_allocation(
    std::size_t requested,
    std::size_t chunk,
    std::size_t granularity,
    bool protect_headroom) {
  TORCH_CHECK(requested != 0, "KILO48 internal zero-byte VMM allocation");
  TORCH_CHECK(chunk != 0 && chunk % granularity == 0, "invalid KILO48 VMM chunk");
  TORCH_CHECK(
      granularity <= std::numeric_limits<std::size_t>::max() / 2,
      "KILO48 VMM granularity overflow");

  const std::size_t pair_size = granularity * 2;
  const std::size_t reserved = round_up(requested, pair_size);
  TORCH_CHECK(reserved != 0, "KILO48 allocation size overflow");
  const std::size_t bytes_per_gpu = reserved / 2;
  PhysicalDeviceGuard physical_guard;
  std::lock_guard<std::mutex> reservation_lock(vram_reservation_mutex);

  if (protect_headroom) {
    for (int device = 0; device < 2; ++device) {
      const auto required = bytes_per_gpu + kMinimumFreeVramPerGpu;
      auto free_bytes = physical_vram_free(device);
      // AMD's sysfs VRAM counter trails hipMemRelease by roughly 100-200 ms.
      const auto deadline = std::chrono::steady_clock::now() +
          kVramReleaseGrace;
      while (free_bytes < required &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        free_bytes = physical_vram_free(device);
      }
      if (free_bytes < required) {
        std::ostringstream message;
        message << "KILO48 GPU " << device << " lacks physical VRAM: needs "
                << bytes_per_gpu << " bytes plus " << kMinimumFreeVramPerGpu
                << " bytes headroom, free " << free_bytes;
        throw VramOutOfMemory(message.str());
      }
    }
  }

  auto allocation = std::make_unique<VmmAllocation>();
  allocation->requested = requested;
  allocation->reserved = reserved;
  const std::size_t segments_per_gpu =
      (bytes_per_gpu + chunk - 1) / chunk;
  allocation->segments.reserve(segments_per_gpu * 2);
  KILO48_HIP_CHECK(
      hipMemAddressReserve(&allocation->base, reserved, granularity, nullptr, 0));

  std::array<hipMemAccessDesc, 2> access{};
  for (int device = 0; device < 2; ++device) {
    access[device].location.type = hipMemLocationTypeDevice;
    access[device].location.id = device;
    access[device].flags = hipMemAccessFlagsProtReadWrite;
    const auto property = allocation_property(device);
    KILO48_HIP_CHECK(hipSetDevice(device));
    for (std::size_t local_offset = 0; local_offset < bytes_per_gpu;) {
      VmmSegment segment;
      segment.offset = static_cast<std::size_t>(device) * bytes_per_gpu + local_offset;
      segment.size = std::min(chunk, bytes_per_gpu - local_offset);
      segment.device = device;
      KILO48_HIP_CHECK(
          hipMemCreate(&segment.handle, segment.size, &property, 0));
      allocation->segments.push_back(segment);
      auto& stored = allocation->segments.back();
      auto* address =
          static_cast<std::uint8_t*>(allocation->base) + stored.offset;
      KILO48_HIP_CHECK(
          hipMemMap(address, stored.size, 0, stored.handle, 0));
      stored.mapped = true;
      local_offset += stored.size;
    }
  }

  for (const auto& segment : allocation->segments) {
    auto* address =
        static_cast<std::uint8_t*>(allocation->base) + segment.offset;
    KILO48_HIP_CHECK(
        hipMemSetAccess(address, segment.size, &access[segment.device], 1));
    for (int location = 0; location < 2; ++location) {
      unsigned long long flags = 0;
      KILO48_HIP_CHECK(
          hipMemGetAccess(&flags, &access[location].location, address));
      const auto expected = location == segment.device
          ? static_cast<unsigned long long>(hipMemAccessFlagsProtReadWrite)
          : static_cast<unsigned long long>(hipMemAccessFlagsProtNone);
      TORCH_CHECK(
          flags == expected,
          "KILO48 local-owner access verification failed at offset ",
          segment.offset,
          " for GPU ",
          location,
          ": got ",
          flags,
          ", expected ",
          expected);
    }
  }
  return allocation;
}

struct RuntimeState {
  bool ready{};
  std::size_t granularity{};
  std::size_t total_memory{};
  std::array<hipStream_t, 2> streams{};
  std::array<hipEvent_t, 2> peer_copy_done{};
  mutable std::mutex peer_staging_mutex;
  mutable std::mutex peer_copy_mutex;
  mutable std::array<void*, 2> peer_staging{};
  mutable std::array<void*, 2> peer_staging_aux{};
  std::string status;

  void ensure_peer_staging() const {
    std::lock_guard<std::mutex> lock(peer_staging_mutex);
    std::lock_guard<std::mutex> reservation_lock(vram_reservation_mutex);
    TORCH_INTERNAL_ASSERT(
        (peer_staging[0] == nullptr) == (peer_staging[1] == nullptr));
    if (peer_staging[0] != nullptr) {
      return;
    }
    std::array<void*, 2> candidate{};
    PhysicalDeviceGuard physical_guard;
    try {
      for (int device = 0; device < 2; ++device) {
        TORCH_CHECK(
            physical_vram_free(device) >=
                kMinimumFreeVramPerGpu + kPeerStagingBytes,
            "KILO48 VRAM lane preserves 3 GiB free on GPU ",
            device);
        KILO48_HIP_CHECK(hipSetDevice(device));
        KILO48_HIP_CHECK(hipMalloc(&candidate[device], kPeerStagingBytes));
        check_owner_local_pointer(
            candidate[device], device, "KILO48 peer staging");
        TORCH_CHECK(
            physical_vram_free(device) >= kMinimumFreeVramPerGpu,
            "KILO48 VRAM lane crossed the 3 GiB floor on GPU ",
            device);
      }
    } catch (...) {
      for (int device = 0; device < 2; ++device) {
        if (candidate[device] != nullptr) {
          hipSetDevice(device);
          hipFree(candidate[device]);
        }
      }
      throw;
    }
    peer_staging = candidate;
  }

  bool try_ensure_peer_staging_aux() const {
    ensure_peer_staging();
    std::lock_guard<std::mutex> lock(peer_staging_mutex);
    std::lock_guard<std::mutex> reservation_lock(vram_reservation_mutex);
    TORCH_INTERNAL_ASSERT(
        (peer_staging_aux[0] == nullptr) ==
        (peer_staging_aux[1] == nullptr));
    if (peer_staging_aux[0] != nullptr) {
      return true;
    }
    for (int device = 0; device < 2; ++device) {
      if (physical_vram_free(device) <
          kMinimumFreeVramPerGpu + kPeerStagingBytes) {
        return false;
      }
    }
    std::array<void*, 2> candidate{};
    PhysicalDeviceGuard physical_guard;
    try {
      for (int device = 0; device < 2; ++device) {
        KILO48_HIP_CHECK(hipSetDevice(device));
        KILO48_HIP_CHECK(hipMalloc(&candidate[device], kPeerStagingBytes));
        check_owner_local_pointer(
            candidate[device], device, "KILO48 duplex peer staging");
        if (physical_vram_free(device) < kMinimumFreeVramPerGpu) {
          throw VramOutOfMemory(
              "KILO48 duplex VRAM lane crossed the 3 GiB floor");
        }
      }
    } catch (const VramOutOfMemory&) {
      for (int device = 0; device < 2; ++device) {
        if (candidate[device] != nullptr) {
          hipSetDevice(device);
          hipFree(candidate[device]);
        }
      }
      return false;
    } catch (...) {
      for (int device = 0; device < 2; ++device) {
        if (candidate[device] != nullptr) {
          hipSetDevice(device);
          hipFree(candidate[device]);
        }
      }
      throw;
    }
    peer_staging_aux = candidate;
    return true;
  }

  void destroy_streams() noexcept {
    PhysicalDeviceGuard physical_guard;
    for (int device = 0; device < 2; ++device) {
      if (streams[device] != nullptr) {
        hipSetDevice(device);
        hipStreamSynchronize(streams[device]);
        if (peer_copy_done[device] != nullptr) {
          hipEventDestroy(peer_copy_done[device]);
          peer_copy_done[device] = nullptr;
        }
        hipStreamDestroy(streams[device]);
        streams[device] = nullptr;
      }
      if (peer_staging[device] != nullptr) {
        hipSetDevice(device);
        hipFree(peer_staging[device]);
        peer_staging[device] = nullptr;
      }
      if (peer_staging_aux[device] != nullptr) {
        hipSetDevice(device);
        hipFree(peer_staging_aux[device]);
        peer_staging_aux[device] = nullptr;
      }
    }
  }

  ~RuntimeState() {
    destroy_streams();
  }
};

std::unique_ptr<RuntimeState> probe_runtime() {
  auto result = std::make_unique<RuntimeState>();
  try {
    const auto ram = available_ram();
    if (ram < kMinimumAvailableRam) {
      throw std::runtime_error(
          "MemAvailable is below the required 3 GiB safety floor");
    }
    PhysicalDeviceGuard physical_guard;
    int device_count = 0;
    KILO48_HIP_CHECK(hipGetDeviceCount(&device_count));
    if (device_count != 2) {
      throw std::runtime_error(
          "expected exactly 2 visible GPUs, found " + std::to_string(device_count));
    }
    TORCH_CHECK(
        at::globalContext().blasPreferredBackend() == at::BlasBackend::Cublas,
        "KILO48 requires TORCH_BLAS_PREFER_HIPBLASLT=0 before process start");
    std::array<std::size_t, 2> granularities{};
    for (int device = 0; device < 2; ++device) {
      int vmm = 0;
      KILO48_HIP_CHECK(hipDeviceGetAttribute(
          &vmm, hipDeviceAttributeVirtualMemoryManagementSupported, device));
      if (!vmm) {
        throw std::runtime_error("GPU " + std::to_string(device) + " lacks HIP VMM");
      }
      const auto property = allocation_property(device);
      KILO48_HIP_CHECK(hipMemGetAllocationGranularity(
          &granularities[device],
          &property,
          hipMemAllocationGranularityMinimum));

      const int peer = 1 - device;
      int can_access = 0;
      int access_supported = 0;
      KILO48_HIP_CHECK(hipDeviceCanAccessPeer(&can_access, device, peer));
      KILO48_HIP_CHECK(hipDeviceGetP2PAttribute(
          &access_supported, hipDevP2PAttrAccessSupported, device, peer));
      if (!can_access || access_supported != 1) {
        throw std::runtime_error(
            "P2P unavailable " + std::to_string(device) + "->" +
            std::to_string(peer));
      }

      KILO48_HIP_CHECK(hipSetDevice(device));
      std::size_t free_bytes = 0;
      std::size_t total_bytes = 0;
      KILO48_HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
      result->total_memory += total_bytes;
    }

    result->granularity = std::lcm(granularities[0], granularities[1]);
    if (result->granularity == 0 || kBackingChunk % result->granularity != 0) {
      throw std::runtime_error(
          "512 MiB backing chunk is incompatible with HIP VMM granularity");
    }

    auto vmm_probe = make_vmm_allocation(
        result->granularity * 2,
        result->granularity,
        result->granularity,
        false);
    constexpr std::array<std::uint32_t, 2> vmm_patterns{
        0x13579bdfu, 0x2468ace0u};
    std::array<void*, 2> vmm_addresses{};
    for (int device = 0; device < 2; ++device) {
      auto* address = static_cast<std::uint8_t*>(vmm_probe->base) +
          static_cast<std::size_t>(device) * result->granularity;
      vmm_addresses[device] = address;
      std::uint32_t observed = 0;
      KILO48_HIP_CHECK(hipSetDevice(device));
      KILO48_HIP_CHECK(hipMemcpy(
          address,
          &vmm_patterns[device],
          sizeof(observed),
          hipMemcpyHostToDevice));
      KILO48_HIP_CHECK(hipMemcpy(
          &observed,
          address,
          sizeof(observed),
          hipMemcpyDeviceToHost));
      TORCH_CHECK(
          observed == vmm_patterns[device],
          "KILO48 VMM owner write verification failed on GPU ",
          device);
    }

    KILO48_HIP_CHECK(hipMemcpyPeer(
        vmm_addresses[1], 1, vmm_addresses[0], 0, sizeof(std::uint32_t)));
    std::uint32_t observed = 0;
    KILO48_HIP_CHECK(hipSetDevice(1));
    KILO48_HIP_CHECK(hipMemcpy(
        &observed,
        vmm_addresses[1],
        sizeof(observed),
        hipMemcpyDeviceToHost));
    TORCH_CHECK(observed == vmm_patterns[0], "KILO48 P2P data check failed 0->1");

    KILO48_HIP_CHECK(hipMemcpy(
        vmm_addresses[1],
        &vmm_patterns[1],
        sizeof(std::uint32_t),
        hipMemcpyHostToDevice));
    KILO48_HIP_CHECK(hipMemcpyPeer(
        vmm_addresses[0], 0, vmm_addresses[1], 1, sizeof(std::uint32_t)));
    observed = 0;
    KILO48_HIP_CHECK(hipSetDevice(0));
    KILO48_HIP_CHECK(hipMemcpy(
        &observed,
        vmm_addresses[0],
        sizeof(observed),
        hipMemcpyDeviceToHost));
    TORCH_CHECK(observed == vmm_patterns[1], "KILO48 P2P data check failed 1->0");
    vmm_probe.reset();

    for (int device = 0; device < 2; ++device) {
      KILO48_HIP_CHECK(hipSetDevice(device));
      KILO48_HIP_CHECK(
          hipStreamCreateWithFlags(&result->streams[device], hipStreamNonBlocking));
      KILO48_HIP_CHECK(hipEventCreateWithFlags(
          &result->peer_copy_done[device], hipEventDisableTiming));
      KILO48_HIP_CHECK(hipStreamQuery(result->streams[device]));
    }

    result->ready = true;
    std::ostringstream status;
    status << "KILO48 ready: 2 GPUs, bidirectional P2P, HIP VMM local-owner, "
           << (result->granularity >> 10) << " KiB granularity, "
           << (kBackingChunk >> 20) << " MiB max chunks, paired HIP stream";
    result->status = status.str();
  } catch (const std::exception& error) {
    result->destroy_streams();
    result->ready = false;
    result->status = std::string("KILO48 unavailable: ") + error.what();
  }
  return result;
}

std::atomic<bool> runtime_initialized{false};
std::atomic<int> runtime_probe_result{0};
std::atomic<pid_t> runtime_init_pid{0};

bool runtime_bad_fork() noexcept {
  return runtime_initialized.load(std::memory_order_acquire) &&
      runtime_init_pid.load(std::memory_order_acquire) != getpid();
}

void check_not_bad_fork() {
  TORCH_CHECK(
      !runtime_bad_fork(),
      "KILO48 cannot use inherited HIP handles after fork; use spawn");
  TORCH_CHECK(
      !runtime_poisoned.load(std::memory_order_acquire),
      "KILO48 runtime is poisoned by a VMM cleanup failure; restart the process");
}

int cheap_logical_device_count() noexcept {
  try {
    if (runtime_bad_fork() ||
        runtime_poisoned.load(std::memory_order_acquire) ||
        runtime_probe_result.load(std::memory_order_acquire) < 0 ||
        available_ram() < kMinimumAvailableRam) {
      return 0;
    }
    int physical_count = 0;
    return hipGetDeviceCount(&physical_count) == hipSuccess && physical_count == 2
        ? 1
        : 0;
  } catch (...) {
    return 0;
  }
}

const RuntimeState& runtime_state() {
  static const RuntimeState* state = [] {
    auto state = probe_runtime();
    if (state->ready) {
      runtime_init_pid.store(getpid(), std::memory_order_release);
      runtime_initialized.store(true, std::memory_order_release);
    }
    runtime_probe_result.store(
        state->ready ? 1 : -1, std::memory_order_release);
    // Process-lifetime by design: PyTorch registries may call the backend
    // during static shutdown, after ordinary function statics are destroyed.
    return state.release();
  }();
  check_not_bad_fork();
  return *state;
}

void check_logical_stream(const c10::Stream& stream) {
  check_not_bad_fork();
  TORCH_CHECK(
      stream.device_type() == c10::DeviceType::PrivateUse1 &&
          stream.device_index() == 0 && stream.id() == 0,
      "KILO48 currently exposes only its default stream");
}

bool query_logical_streams() {
  const auto& runtime = runtime_state();
  TORCH_CHECK(runtime.ready, runtime.status);
  PhysicalDeviceGuard physical_guard;
  for (int device = 0; device < 2; ++device) {
    KILO48_HIP_CHECK(hipSetDevice(device));
    const auto status = hipStreamQuery(runtime.streams[device]);
    if (status == hipErrorNotReady) {
      return false;
    }
    KILO48_HIP_CHECK(status);
  }
  return true;
}

void synchronize_logical_streams() {
  const auto& runtime = runtime_state();
  TORCH_CHECK(runtime.ready, runtime.status);
  PhysicalDeviceGuard physical_guard;
  for (int device = 0; device < 2; ++device) {
    KILO48_HIP_CHECK(hipSetDevice(device));
    KILO48_HIP_CHECK(hipStreamSynchronize(runtime.streams[device]));
  }
}

void check_device(c10::Device device) {
  TORCH_CHECK(device.is_privateuseone(), "expected a KILO48 device, got ", device);
  TORCH_CHECK(
      device.index() == 0 || device.index() == -1,
      "KILO48 exposes only kilo48:0, got index ",
      device.index());
}

class Kilo48Allocator final : public c10::DeviceAllocator {
 public:
  at::DataPtr allocate(size_t nbytes) override {
    const auto device = c10::Device(c10::DeviceType::PrivateUse1, 0);
    const auto& runtime = runtime_state();
    TORCH_CHECK(runtime.ready, runtime.status);
    if (nbytes == 0) {
      return {static_cast<void*>(nullptr), device};
    }
    const auto ram = available_ram();
    TORCH_CHECK(
        ram >= kMinimumAvailableRam,
        "KILO48 refused allocation: MemAvailable is ",
        ram,
        " bytes, below 3 GiB");

    std::unique_ptr<VmmAllocation> allocation;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto cached = cache_.find(nbytes);
      if (cached != cache_.end()) {
        allocation.reset(cached->second);
        TORCH_INTERNAL_ASSERT(cached_reserved_ >= allocation->reserved);
        cached_reserved_ -= allocation->reserved;
        cache_.erase(cached);
        const auto inserted = registry_.emplace(
            reinterpret_cast<std::uintptr_t>(allocation->base), allocation.get());
        TORCH_INTERNAL_ASSERT(inserted.second, "duplicate cached KILO48 address");
        account_activate(*allocation);
      }
    }
    if (!allocation) {
      try {
        allocation = make_vmm_allocation(
            nbytes, kBackingChunk, runtime.granularity, true);
      } catch (const VramOutOfMemory&) {
        bool retry = false;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          retry = !cache_.empty();
          if (retry) {
            ++stats_.num_alloc_retries;
          } else {
            ++stats_.num_ooms;
          }
        }
        if (!retry) {
          throw;
        }
        emptyCache();
        try {
          allocation = make_vmm_allocation(
              nbytes, kBackingChunk, runtime.granularity, true);
        } catch (const VramOutOfMemory&) {
          std::lock_guard<std::mutex> lock(mutex_);
          ++stats_.num_ooms;
          throw;
        }
      }
      allocation->owner = this;
      std::lock_guard<std::mutex> lock(mutex_);
      const auto inserted = registry_.emplace(
          reinterpret_cast<std::uintptr_t>(allocation->base), allocation.get());
      TORCH_INTERNAL_ASSERT(inserted.second, "duplicate KILO48 VMM address");
      account_reserve(*allocation);
      account_activate(*allocation);
    }
    auto* context = allocation.get();
    auto* base = context->base;
    allocation.release();
    return {base, context, &Kilo48Allocator::destroy, device};
  }

  at::DeleterFnPtr raw_deleter() const override {
    return nullptr;
  }

  void copy_data(void*, const void*, std::size_t count) const final {
    if (count != 0) {
      TORCH_CHECK_NOT_IMPLEMENTED(
          false,
          "KILO48 copy is not implemented; CPU fallback is disabled");
    }
  }

  bool initialized() override {
    return runtime_initialized.load(std::memory_order_acquire) &&
        !runtime_bad_fork();
  }

  void emptyCache(c10::MempoolId_t = {0, 0}) override {
    check_not_bad_fork();
    std::vector<std::unique_ptr<VmmAllocation>> cached;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (cache_.empty()) {
        return;
      }
      // ponytail: KILO48 exposes one paired stream. Add per-block events only
      // before supporting a stream pool or concurrent host submission.
      synchronize_logical_streams();
      ++stats_.num_sync_all_streams;
      cached.reserve(cache_.size());
      for (const auto& [_, allocation] : cache_) {
        account_unreserve(*allocation);
        cached.emplace_back(allocation);
      }
      cache_.clear();
      cached_reserved_ = 0;
    }
    bool failed = false;
    std::ostringstream failures;
    for (auto& allocation : cached) {
      const char* operation = nullptr;
      const auto cleanup_error = allocation->cleanup(&operation);
      if (cleanup_error != hipSuccess) {
        runtime_poisoned.store(true, std::memory_order_release);
        failures << (failed ? "; " : "") << operation << ": "
                 << hipGetErrorString(cleanup_error);
        failed = true;
      }
    }
    if (failed) {
      throw std::runtime_error(failures.str());
    }
  }

  void recordStream(const c10::DataPtr&, c10::Stream stream) override {
    check_logical_stream(stream);
  }

  void synchronize_all() {
    synchronize_logical_streams();
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.num_sync_all_streams;
  }

  c10::CachingDeviceAllocator::DeviceStats getDeviceStats(
      c10::DeviceIndex device) override {
    check_not_bad_fork();
    TORCH_CHECK(device == 0, "KILO48 exposes only kilo48:0");
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
  }

  void resetAccumulatedStats(c10::DeviceIndex device) override {
    check_not_bad_fork();
    TORCH_CHECK(device == 0, "KILO48 exposes only kilo48:0");
    std::lock_guard<std::mutex> lock(mutex_);
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(c10::CachingAllocator::StatType::NUM_TYPES);
         ++index) {
      stats_.allocation[index].reset_accumulated();
      stats_.segment[index].reset_accumulated();
      stats_.active[index].reset_accumulated();
      stats_.inactive_split[index].reset_accumulated();
      stats_.allocated_bytes[index].reset_accumulated();
      stats_.reserved_bytes[index].reset_accumulated();
      stats_.active_bytes[index].reset_accumulated();
      stats_.inactive_split_bytes[index].reset_accumulated();
      stats_.requested_bytes[index].reset_accumulated();
    }
    stats_.num_alloc_retries = 0;
    stats_.num_ooms = 0;
    stats_.num_sync_all_streams = 0;
    stats_.num_device_alloc = 0;
    stats_.num_device_free = 0;
  }

  void resetPeakStats(c10::DeviceIndex device) override {
    check_not_bad_fork();
    TORCH_CHECK(device == 0, "KILO48 exposes only kilo48:0");
    std::lock_guard<std::mutex> lock(mutex_);
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(c10::CachingAllocator::StatType::NUM_TYPES);
         ++index) {
      stats_.allocation[index].reset_peak();
      stats_.segment[index].reset_peak();
      stats_.active[index].reset_peak();
      stats_.inactive_split[index].reset_peak();
      stats_.allocated_bytes[index].reset_peak();
      stats_.reserved_bytes[index].reset_peak();
      stats_.active_bytes[index].reset_peak();
      stats_.inactive_split_bytes[index].reset_peak();
      stats_.requested_bytes[index].reset_peak();
    }
    stats_.oversize_allocations.reset_peak();
    stats_.oversize_segments.reset_peak();
  }

  at::Device device_from_ptr(void* pointer) const {
    check_not_bad_fork();
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    std::lock_guard<std::mutex> lock(mutex_);
    auto allocation = registry_.upper_bound(address);
    if (allocation != registry_.begin()) {
      --allocation;
      const auto base = allocation->first;
      if (address >= base && address - base < allocation->second->requested) {
        return {c10::DeviceType::PrivateUse1, 0};
      }
    }
    TORCH_CHECK(false, "pointer is not owned by the KILO48 VMM allocator");
  }

  OwnerSpans full_owner_spans(void* pointer, std::size_t bytes) const {
    check_not_bad_fork();
    if (bytes == 0) {
      TORCH_CHECK(pointer == nullptr, "zero-byte KILO48 tensor has a non-null pointer");
      return {};
    }
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = registry_.find(address);
    TORCH_CHECK(found != registry_.end(), "KILO48 operators require a base allocation");
    const auto& allocation = *found->second;
    TORCH_CHECK(
        bytes == allocation.requested,
        "KILO48 operators require the complete allocation, got ",
        bytes,
        " of ",
        allocation.requested,
        " bytes");
    const auto boundary = allocation.reserved / 2;
    OwnerSpans spans;
    spans.pointers[0] = allocation.base;
    spans.pointers[1] = static_cast<std::uint8_t*>(allocation.base) + boundary;
    spans.bytes[0] = std::min(bytes, boundary);
    spans.bytes[1] = bytes - spans.bytes[0];
    return spans;
  }

  OwnerSpans owner_spans_for_range(
      const void* pointer,
      std::size_t bytes) const {
    check_not_bad_fork();
    TORCH_CHECK(pointer != nullptr && bytes != 0, "KILO48 range must not be empty");
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    TORCH_CHECK(
        begin <= std::numeric_limits<std::uintptr_t>::max() - bytes,
        "KILO48 range overflows");
    const auto end = begin + bytes;
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = registry_.upper_bound(begin);
    TORCH_CHECK(found != registry_.begin(), "KILO48 range is not owned");
    --found;
    const auto& allocation = *found->second;
    const auto allocation_begin = reinterpret_cast<std::uintptr_t>(allocation.base);
    TORCH_CHECK(
        begin >= allocation_begin && end - allocation_begin <= allocation.requested,
        "KILO48 range leaves its allocation");
    const auto owner_boundary = allocation_begin + allocation.reserved / 2;
    const std::array<std::uintptr_t, 2> owner_begin{
        allocation_begin, owner_boundary};
    const std::array<std::uintptr_t, 2> owner_end{
        std::min(owner_boundary, allocation_begin + allocation.requested),
        allocation_begin + allocation.requested};
    OwnerSpans spans;
    for (int device = 0; device < 2; ++device) {
      const auto overlap_begin = std::max(begin, owner_begin[device]);
      const auto overlap_end = std::min(end, owner_end[device]);
      if (overlap_begin < overlap_end) {
        spans.pointers[device] = reinterpret_cast<void*>(overlap_begin);
        spans.bytes[device] = overlap_end - overlap_begin;
      }
    }
    TORCH_INTERNAL_ASSERT(spans.bytes[0] + spans.bytes[1] == bytes);
    return spans;
  }

 private:
  static constexpr std::size_t kAggregate =
      static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE);

  static void destroy(void* context) noexcept {
    auto* allocation = static_cast<VmmAllocation*>(context);
    try {
      TORCH_INTERNAL_ASSERT(allocation->owner, "missing KILO48 allocator owner");
      allocation->owner->release(allocation);
    } catch (const std::exception& error) {
      runtime_poisoned.store(true, std::memory_order_release);
      std::fprintf(
          stderr,
          "KILO48 retained an allocation and poisoned the runtime: %s\n",
          error.what());
    }
  }

  void release(VmmAllocation* allocation) {
    const auto address = reinterpret_cast<std::uintptr_t>(allocation->base);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto erased = registry_.erase(address);
      TORCH_INTERNAL_ASSERT(erased == 1, "missing KILO48 allocation registry entry");
      account_deactivate(*allocation);
      TORCH_INTERNAL_ASSERT(cached_reserved_ <= kVmmCacheLimit);
      if (allocation->reserved <= kVmmCacheLimit - cached_reserved_) {
        cache_.emplace(allocation->requested, allocation);
        cached_reserved_ += allocation->reserved;
        return;
      }
    }
    synchronize_all();
    const char* operation = nullptr;
    const auto cleanup_error = allocation->cleanup(&operation);
    if (cleanup_error != hipSuccess) {
      throw std::runtime_error(
          std::string(operation) + ": " + hipGetErrorString(cleanup_error));
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      account_unreserve(*allocation);
    }
    delete allocation;
  }

  void account_activate(const VmmAllocation& allocation) {
    stats_.allocation[kAggregate].increase(1);
    stats_.active[kAggregate].increase(1);
    stats_.allocated_bytes[kAggregate].increase(allocation.requested);
    stats_.active_bytes[kAggregate].increase(allocation.requested);
    stats_.requested_bytes[kAggregate].increase(allocation.requested);
  }

  void account_reserve(const VmmAllocation& allocation) {
    stats_.segment[kAggregate].increase(allocation.segments.size());
    stats_.reserved_bytes[kAggregate].increase(allocation.reserved);
    stats_.num_device_alloc += allocation.segments.size();
  }

  void account_deactivate(const VmmAllocation& allocation) {
    stats_.allocation[kAggregate].decrease(1);
    stats_.active[kAggregate].decrease(1);
    stats_.allocated_bytes[kAggregate].decrease(allocation.requested);
    stats_.active_bytes[kAggregate].decrease(allocation.requested);
    stats_.requested_bytes[kAggregate].decrease(allocation.requested);
  }

  void account_unreserve(const VmmAllocation& allocation) {
    stats_.segment[kAggregate].decrease(allocation.segments.size());
    stats_.reserved_bytes[kAggregate].decrease(allocation.reserved);
    stats_.num_device_free += allocation.segments.size();
  }

  mutable std::mutex mutex_;
  std::map<std::uintptr_t, VmmAllocation*> registry_;
  std::multimap<std::size_t, VmmAllocation*> cache_;
  std::size_t cached_reserved_{};
  c10::CachingDeviceAllocator::DeviceStats stats_;

  friend struct Kilo48Hooks;
};

Kilo48Allocator* const g_allocator = new Kilo48Allocator();
REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, g_allocator);

struct Kilo48Event {
  std::array<hipEvent_t, 2> events{};
  std::atomic<bool> recorded{false};
  std::atomic<bool> valid{true};
  bool timing{};

  ~Kilo48Event() {
    if (runtime_bad_fork()) {
      return;
    }
    PhysicalDeviceGuard physical_guard;
    for (int device = 0; device < 2; ++device) {
      if (events[device] != nullptr) {
        hipSetDevice(device);
        hipEventSynchronize(events[device]);
        hipEventDestroy(events[device]);
      }
    }
  }
};

struct Kilo48GuardImpl final : c10::impl::DeviceGuardImplInterface {
  c10::DeviceType type() const override {
    return c10::DeviceType::PrivateUse1;
  }

  c10::Device exchangeDevice(c10::Device device) const override {
    check_device(device);
    return {c10::DeviceType::PrivateUse1, 0};
  }

  c10::Device getDevice() const override {
    return {c10::DeviceType::PrivateUse1, 0};
  }

  void setDevice(c10::Device device) const override {
    check_device(device);
  }

  void uncheckedSetDevice(c10::Device) const noexcept override {}

  c10::Stream getStream(c10::Device device) const override {
    check_device(device);
    const auto& runtime = runtime_state();
    TORCH_CHECK(runtime.ready, runtime.status);
    return c10::Stream(c10::Stream::DEFAULT, {type(), 0});
  }

  c10::Stream getDefaultStream(c10::Device device) const override {
    return getStream(device);
  }

  c10::Stream getStreamFromGlobalPool(c10::Device, bool) const override {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "KILO48 stream pool is not implemented");
  }

  c10::Stream getNewStream(c10::Device, int) const override {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "KILO48 new streams are not implemented");
  }

  c10::Stream exchangeStream(c10::Stream stream) const override {
    check_logical_stream(stream);
    return stream;
  }

  void* getStreamNativeHandle(c10::Stream stream) const override {
    check_logical_stream(stream);
    TORCH_CHECK_NOT_IMPLEMENTED(
        false, "KILO48 has a paired stream and no single native handle");
  }

  c10::DeviceIndex deviceCount() const noexcept override {
    return cheap_logical_device_count();
  }

  bool queryStream(const c10::Stream& stream) const override {
    check_logical_stream(stream);
    return query_logical_streams();
  }

  void synchronizeStream(const c10::Stream& stream) const override {
    check_logical_stream(stream);
    g_allocator->synchronize_all();
  }

  void synchronizeDevice(c10::DeviceIndex device) const override {
    TORCH_CHECK(device == 0, "KILO48 exposes only kilo48:0");
    g_allocator->synchronize_all();
  }

  void destroyEvent(void* event, c10::DeviceIndex) const noexcept override {
    delete static_cast<Kilo48Event*>(event);
  }

  void record(
      void** event,
      const c10::Stream& stream,
      c10::DeviceIndex device,
      c10::EventFlag flag) const override {
    TORCH_CHECK(
        device == -1 || device == 0,
        "KILO48 exposes only kilo48:0");
    check_logical_stream(stream);
    TORCH_CHECK(flag != c10::EventFlag::INVALID, "invalid KILO48 event flag");
    if (*event == nullptr) {
      auto created = std::make_unique<Kilo48Event>();
      created->timing = flag == c10::EventFlag::BACKEND_DEFAULT;
      const unsigned int hip_flags =
          created->timing ? hipEventDefault : hipEventDisableTiming;
      PhysicalDeviceGuard physical_guard;
      for (int physical = 0; physical < 2; ++physical) {
        KILO48_HIP_CHECK(hipSetDevice(physical));
        KILO48_HIP_CHECK(
            hipEventCreateWithFlags(&created->events[physical], hip_flags));
      }
      *event = created.release();
    }
    auto* pair = static_cast<Kilo48Event*>(*event);
    TORCH_CHECK(pair->valid.load(std::memory_order_acquire), "KILO48 event is poisoned");
    TORCH_CHECK(
        pair->timing == (flag == c10::EventFlag::BACKEND_DEFAULT),
        "KILO48 event timing flag changed after creation");
    const auto& runtime = runtime_state();
    TORCH_CHECK(runtime.ready, runtime.status);
    pair->valid.store(false, std::memory_order_release);
    PhysicalDeviceGuard physical_guard;
    for (int physical = 0; physical < 2; ++physical) {
      KILO48_HIP_CHECK(hipSetDevice(physical));
      KILO48_HIP_CHECK(
          hipEventRecord(pair->events[physical], runtime.streams[physical]));
    }
    pair->recorded.store(true, std::memory_order_release);
    pair->valid.store(true, std::memory_order_release);
  }

  void block(void* event, const c10::Stream& stream) const override {
    check_logical_stream(stream);
    if (event == nullptr) {
      return;
    }
    auto* pair = static_cast<Kilo48Event*>(event);
    TORCH_CHECK(pair->valid.load(std::memory_order_acquire), "KILO48 event is poisoned");
    if (!pair->recorded.load(std::memory_order_acquire)) {
      return;
    }
    const auto& runtime = runtime_state();
    TORCH_CHECK(runtime.ready, runtime.status);
    PhysicalDeviceGuard physical_guard;
    for (int physical = 0; physical < 2; ++physical) {
      KILO48_HIP_CHECK(hipSetDevice(physical));
      KILO48_HIP_CHECK(hipStreamWaitEvent(
          runtime.streams[physical], pair->events[physical], 0));
    }
  }

  bool queryEvent(void* event) const override {
    check_not_bad_fork();
    if (event == nullptr) {
      return true;
    }
    auto* pair = static_cast<Kilo48Event*>(event);
    TORCH_CHECK(pair->valid.load(std::memory_order_acquire), "KILO48 event is poisoned");
    if (!pair->recorded.load(std::memory_order_acquire)) {
      return true;
    }
    PhysicalDeviceGuard physical_guard;
    for (int physical = 0; physical < 2; ++physical) {
      KILO48_HIP_CHECK(hipSetDevice(physical));
      const auto status = hipEventQuery(pair->events[physical]);
      if (status == hipErrorNotReady) {
        return false;
      }
      KILO48_HIP_CHECK(status);
    }
    return true;
  }

  void synchronizeEvent(void* event) const override {
    check_not_bad_fork();
    if (event == nullptr) {
      return;
    }
    auto* pair = static_cast<Kilo48Event*>(event);
    TORCH_CHECK(pair->valid.load(std::memory_order_acquire), "KILO48 event is poisoned");
    if (!pair->recorded.load(std::memory_order_acquire)) {
      return;
    }
    PhysicalDeviceGuard physical_guard;
    for (int physical = 0; physical < 2; ++physical) {
      KILO48_HIP_CHECK(hipSetDevice(physical));
      KILO48_HIP_CHECK(hipEventSynchronize(pair->events[physical]));
    }
  }

  double elapsedTime(
      void* first,
      void* second,
      c10::DeviceIndex device) const override {
    check_not_bad_fork();
    TORCH_CHECK(
        device == -1 || device == 0,
        "KILO48 exposes only kilo48:0");
    TORCH_CHECK(first != nullptr && second != nullptr, "unrecorded KILO48 event");
    auto* begin = static_cast<Kilo48Event*>(first);
    auto* end = static_cast<Kilo48Event*>(second);
    TORCH_CHECK(
        begin->valid.load(std::memory_order_acquire) &&
            end->valid.load(std::memory_order_acquire),
        "KILO48 event is poisoned");
    TORCH_CHECK(begin->timing && end->timing, "KILO48 events have timing disabled");
    TORCH_CHECK(
        begin->recorded.load(std::memory_order_acquire) &&
            end->recorded.load(std::memory_order_acquire),
        "unrecorded KILO48 event");
    PhysicalDeviceGuard physical_guard;
    float elapsed = 0.0f;
    for (int physical = 0; physical < 2; ++physical) {
      float current = 0.0f;
      KILO48_HIP_CHECK(hipSetDevice(physical));
      KILO48_HIP_CHECK(hipEventElapsedTime(
          &current, begin->events[physical], end->events[physical]));
      elapsed = std::max(elapsed, current);
    }
    return elapsed;
  }

  void recordDataPtrOnStream(
      const c10::DataPtr& data,
      const c10::Stream& stream) const override {
    g_allocator->recordStream(data, stream);
  }
};

C10_REGISTER_GUARD_IMPL(PrivateUse1, Kilo48GuardImpl);

struct Kilo48Hooks final : at::PrivateUse1HooksInterface {
  bool isBuilt() const override {
    return true;
  }

  bool isAvailable() const override {
    return cheap_logical_device_count() == 1;
  }

  c10::DeviceIndex deviceCount() const override {
    return cheap_logical_device_count();
  }

  void setCurrentDevice(c10::DeviceIndex device) const override {
    check_not_bad_fork();
    TORCH_CHECK(device == 0, "KILO48 exposes only kilo48:0");
  }

  c10::DeviceIndex getCurrentDevice() const override {
    check_not_bad_fork();
    return 0;
  }

  c10::DeviceIndex exchangeDevice(c10::DeviceIndex device) const override {
    setCurrentDevice(device);
    return 0;
  }

  c10::DeviceIndex maybeExchangeDevice(c10::DeviceIndex device) const override {
    return exchangeDevice(device);
  }

  bool hasPrimaryContext(c10::DeviceIndex device) const override {
    return device == 0 && runtime_initialized.load(std::memory_order_acquire) &&
        !runtime_bad_fork();
  }

  void init() const override {
    const auto& runtime = runtime_state();
    TORCH_CHECK(runtime.ready, runtime.status);
  }

  const at::Generator& getDefaultGenerator(
      c10::DeviceIndex device = -1) const override {
    TORCH_CHECK(device == -1 || device == 0, "KILO48 exposes only kilo48:0");
    TORCH_CHECK_NOT_IMPLEMENTED(false, "KILO48 RNG is not implemented");
  }

  at::Generator getNewGenerator(c10::DeviceIndex device = -1) const override {
    TORCH_CHECK(device == -1 || device == 0, "KILO48 exposes only kilo48:0");
    TORCH_CHECK_NOT_IMPLEMENTED(false, "KILO48 RNG is not implemented");
  }

  at::Device getDeviceFromPtr(void* data) const override {
    return g_allocator->device_from_ptr(data);
  }

  bool isPinnedPtr(const void*) const override {
    return false;
  }

  at::Allocator* getPinnedMemoryAllocator() const override {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "KILO48 does not permit pinned-host fallback");
  }

  void resizePrivateUse1Bytes(const c10::Storage&, size_t) const override {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "KILO48 storage resize is not implemented");
  }
};

const bool g_hooks_registered = [] {
  at::RegisterPrivateUse1HooksInterface(new Kilo48Hooks());
  return true;
}();

at::Tensor empty_memory_format(
    c10::IntArrayRef size,
    std::optional<c10::ScalarType> dtype,
    std::optional<c10::Layout> layout,
    std::optional<c10::Device> device,
    std::optional<bool> pin_memory,
    std::optional<c10::MemoryFormat> memory_format) {
  const auto target = c10::device_or_default(device);
  check_device(target);
  TORCH_CHECK(
      c10::layout_or_default(layout) == c10::Layout::Strided,
      "KILO48 supports only strided layout");
  TORCH_CHECK(!c10::pinned_memory_or_default(pin_memory), "pinned KILO48 memory is invalid");
  const c10::DeviceGuard guard(target);
  constexpr c10::DispatchKeySet keys(c10::DispatchKey::PrivateUse1);
  return at::detail::empty_generic(
      size,
      at::GetAllocator(at::kPrivateUse1),
      keys,
      c10::dtype_or_default(dtype),
      memory_format);
}

at::Tensor empty_strided(
    c10::IntArrayRef size,
    c10::IntArrayRef stride,
    std::optional<c10::ScalarType> dtype,
    std::optional<c10::Layout> layout,
    std::optional<c10::Device> device,
    std::optional<bool> pin_memory) {
  const auto target = c10::device_or_default(device);
  check_device(target);
  TORCH_CHECK(
      c10::layout_or_default(layout) == c10::Layout::Strided,
      "KILO48 supports only strided layout");
  TORCH_CHECK(!c10::pinned_memory_or_default(pin_memory), "pinned KILO48 memory is invalid");
  const c10::DeviceGuard guard(target);
  constexpr c10::DispatchKeySet keys(c10::DispatchKey::PrivateUse1);
  return at::detail::empty_strided_generic(
      size, stride, at::GetAllocator(at::kPrivateUse1), keys, c10::dtype_or_default(dtype));
}

void validate_kilo_storage(const at::Tensor& tensor) {
  check_device(tensor.device());
  TORCH_CHECK(
      tensor.layout() == c10::Layout::Strided,
      "KILO48 views require strided layout");
  TORCH_CHECK(tensor.has_storage(), "KILO48 view tensor has no storage");
  const auto& storage = tensor.storage();
  (void)g_allocator->full_owner_spans(
      storage.data_ptr().get(), storage.nbytes());
}

at::Tensor as_strided_view(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride,
    std::optional<c10::SymInt> storage_offset) {
  validate_kilo_storage(self);
  return at::cpu::as_strided_symint(self, size, stride, storage_offset);
}

at::Tensor view_tensor(
    const at::Tensor& self,
    c10::SymIntArrayRef size) {
  validate_kilo_storage(self);
  return at::native::view(self, C10_AS_INTARRAYREF_SLOW(size));
}

at::Tensor reshape_alias(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride) {
  return as_strided_view(
      self, size, stride, self.sym_storage_offset());
}

bool supported_owner_dtype(c10::ScalarType dtype) {
  return dtype == at::kHalf || dtype == at::kBFloat16 || dtype == at::kFloat;
}

int kernel_dtype(c10::ScalarType dtype) {
  switch (dtype) {
    case at::kHalf:
      return KILO48_KERNEL_F16;
    case at::kBFloat16:
      return KILO48_KERNEL_BF16;
    case at::kFloat:
      return KILO48_KERNEL_F32;
    default:
      TORCH_INTERNAL_ASSERT(false);
  }
}

void check_inference_only(
    const at::Tensor& tensor,
    const std::string& name) {
  TORCH_CHECK(
      !tensor.requires_grad() || !at::GradMode::is_enabled(),
      name,
      " requires inference_mode/no_grad because KILO48 autograd is not implemented");
}

OwnerSpans checked_owner_spans(
    const at::Tensor& tensor,
    const std::string& name) {
  check_device(tensor.device());
  TORCH_CHECK(tensor.layout() == c10::Layout::Strided, name, " must have strided layout");
  TORCH_CHECK(
      supported_owner_dtype(tensor.scalar_type()),
      name,
      " must have float16, bfloat16, or float32 dtype");
  TORCH_CHECK(
      tensor.is_contiguous(c10::MemoryFormat::Contiguous),
      name,
      " must be contiguous");
  TORCH_CHECK(tensor.storage_offset() == 0, name, " must have zero storage offset");
  TORCH_CHECK(!tensor.is_conj() && !tensor.is_neg(), name, " has unsupported value bits");
  check_inference_only(tensor, name);
  const auto spans = g_allocator->full_owner_spans(tensor.data_ptr(), tensor.nbytes());
  const auto element_size = static_cast<std::size_t>(tensor.element_size());
  for (int device = 0; device < 2; ++device) {
    TORCH_INTERNAL_ASSERT(spans.bytes[device] % element_size == 0);
    if (spans.bytes[device] != 0) {
      TORCH_INTERNAL_ASSERT(spans.pointers[device] != nullptr);
      TORCH_INTERNAL_ASSERT(
          reinterpret_cast<std::uintptr_t>(spans.pointers[device]) %
              element_size ==
          0);
    }
  }
  return spans;
}

OwnerSpans checked_f32_spans(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.scalar_type() == at::kFloat, name, " must have float32 dtype");
  return checked_owner_spans(tensor, name);
}

at::Tensor physical_owner_view(
    void* pointer,
    std::size_t bytes,
    c10::ScalarType dtype,
    int device) {
  TORCH_INTERNAL_ASSERT(supported_owner_dtype(dtype));
  TORCH_INTERNAL_ASSERT(pointer != nullptr);
  const auto element_size = static_cast<std::size_t>(c10::elementSize(dtype));
  TORCH_INTERNAL_ASSERT(bytes % element_size == 0);
  TORCH_INTERNAL_ASSERT(
      bytes / element_size <=
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()));
  return at::from_blob(
      pointer,
      {static_cast<std::int64_t>(bytes / element_size)},
      at::TensorOptions()
          .dtype(dtype)
          .device(c10::Device(c10::DeviceType::CUDA, device)));
}

at::Tensor physical_f32_view(void* pointer, std::size_t bytes, int device) {
  return physical_owner_view(pointer, bytes, at::kFloat, device);
}

at::Tensor physical_byte_view(
    const void* pointer,
    std::size_t bytes,
    int device) {
  TORCH_INTERNAL_ASSERT(pointer != nullptr && bytes != 0);
  TORCH_CHECK(
      bytes <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()),
      "KILO48 byte view is too large");
  return at::from_blob(
      const_cast<void*>(pointer),
      {static_cast<std::int64_t>(bytes)},
      at::TensorOptions()
          .dtype(at::kByte)
          .device(c10::Device(c10::DeviceType::CUDA, device)));
}

at::Tensor physical_f32_scalar(void* pointer, int device) {
  TORCH_INTERNAL_ASSERT(pointer != nullptr);
  return at::from_blob(
      pointer,
      c10::IntArrayRef{},
      at::TensorOptions()
          .dtype(at::kFloat)
          .device(c10::Device(c10::DeviceType::CUDA, device)));
}

std::size_t checked_matrix_bytes(
    std::int64_t rows,
    std::int64_t columns,
    c10::ScalarType dtype,
    const char* name) {
  TORCH_INTERNAL_ASSERT(supported_owner_dtype(dtype));
  TORCH_CHECK(rows >= 0 && columns >= 0, name, " has a negative dimension");
  const auto unsigned_rows = static_cast<std::size_t>(rows);
  const auto unsigned_columns = static_cast<std::size_t>(columns);
  const auto element_size = static_cast<std::size_t>(c10::elementSize(dtype));
  TORCH_CHECK(
      unsigned_columns <=
          std::numeric_limits<std::size_t>::max() / element_size,
      name,
      " byte size overflows");
  const auto row_bytes = unsigned_columns * element_size;
  TORCH_CHECK(
      unsigned_rows == 0 ||
          row_bytes <= std::numeric_limits<std::size_t>::max() / unsigned_rows,
      name,
      " byte size overflows");
  return unsigned_rows * row_bytes;
}

std::size_t checked_byte_sum(
    std::size_t left,
    std::size_t right,
    const char* name) {
  TORCH_CHECK(
      left <= std::numeric_limits<std::size_t>::max() - right,
      name,
      " byte size overflows");
  return left + right;
}

at::Tensor physical_matrix(
    void* pointer,
    std::int64_t rows,
    std::int64_t columns,
    c10::ScalarType dtype,
    int device) {
  TORCH_INTERNAL_ASSERT(pointer != nullptr);
  TORCH_INTERNAL_ASSERT(rows > 0 && columns > 0);
  return physical_owner_view(
             pointer,
             checked_matrix_bytes(
                 rows, columns, dtype, "KILO48 physical matrix"),
             dtype,
             device)
      .view({rows, columns});
}

at::Tensor paired_scratch(
    std::size_t owner_payload_bytes,
    c10::ScalarType dtype,
    c10::Device device,
    const char* name) {
  TORCH_INTERNAL_ASSERT(supported_owner_dtype(dtype));
  const auto& runtime = runtime_state();
  TORCH_CHECK(owner_payload_bytes != 0, name, " payload must not be empty");
  const auto owner_capacity = round_up(owner_payload_bytes, runtime.granularity);
  TORCH_CHECK(owner_capacity != 0, name, " byte size overflows");
  TORCH_CHECK(
      owner_capacity <= std::numeric_limits<std::size_t>::max() / 2,
      name,
      " paired byte size overflows");
  const auto total_bytes = owner_capacity * 2;
  const auto element_size = static_cast<std::size_t>(c10::elementSize(dtype));
  TORCH_INTERNAL_ASSERT(total_bytes % element_size == 0);
  TORCH_CHECK(
      total_bytes / element_size <=
          static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()),
      name,
      " element count overflows");
  auto scratch = empty_memory_format(
      {static_cast<std::int64_t>(total_bytes / element_size)},
      dtype,
      c10::Layout::Strided,
      device,
      false,
      c10::MemoryFormat::Contiguous);
  const auto spans = checked_owner_spans(scratch, name);
  TORCH_INTERNAL_ASSERT(spans.bytes[0] == owner_capacity);
  TORCH_INTERNAL_ASSERT(spans.bytes[1] == owner_capacity);
  return scratch;
}

void copy_bytes_kernel(
    int device,
    void* destination,
    const void* source,
    std::size_t bytes) {
  if (bytes == 0) {
    return;
  }
  TORCH_INTERNAL_ASSERT(destination != nullptr && source != nullptr);
  const auto& runtime = runtime_state();
  const auto stream = c10::cuda::getStreamFromExternal(
      runtime.streams[device], static_cast<c10::DeviceIndex>(device));
  const c10::cuda::CUDAStreamGuard stream_guard(stream);
  auto physical_destination = physical_byte_view(destination, bytes, device);
  auto physical_source = physical_byte_view(source, bytes, device);
  at::mul_out(physical_destination, physical_source, at::Scalar(1));
}

struct ScopedFd {
  int value{-1};

  explicit ScopedFd(int fd) : value(fd) {}
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  ~ScopedFd() {
    if (value >= 0) {
      close(value);
    }
  }
};

std::string hsa_error(hsa_status_t status) {
  const char* description = nullptr;
  return hsa_status_string(status, &description) == HSA_STATUS_SUCCESS &&
          description != nullptr
      ? description
      : "unknown HSA error";
}

void ensure_hsa_runtime() {
  static std::once_flag once;
  static hsa_status_t status = HSA_STATUS_ERROR;
  std::call_once(once, [] { status = hsa_init(); });
  TORCH_CHECK(
      status == HSA_STATUS_SUCCESS,
      "KILO48 AIS could not initialize HSA: ",
      hsa_error(status),
      " (",
      status,
      ")");
}

std::size_t direct_io_alignment(int fd) {
  const long page_size = sysconf(_SC_PAGESIZE);
  TORCH_CHECK(page_size > 0, "KILO48 AIS could not determine the page size");
  std::size_t alignment = static_cast<std::size_t>(page_size);
#ifdef STATX_DIOALIGN
  struct statx direct_io {};
  if (statx(
          fd,
          "",
          AT_EMPTY_PATH | AT_STATX_DONT_SYNC,
          STATX_DIOALIGN,
          &direct_io) == 0 &&
      (direct_io.stx_mask & STATX_DIOALIGN) != 0) {
    for (const auto candidate : std::array<std::size_t, 2>{
             direct_io.stx_dio_mem_align,
             direct_io.stx_dio_offset_align}) {
      if (candidate != 0) {
        alignment = checked_lcm(alignment, candidate);
        TORCH_CHECK(alignment != 0, "KILO48 direct-I/O alignment overflow");
      }
    }
  }
#endif
  TORCH_CHECK(
      alignment <= kPeerStagingBytes && kPeerStagingBytes % alignment == 0,
      "KILO48 direct-I/O alignment ",
      alignment,
      " is incompatible with the configured VRAM staging buffer");
  return alignment;
}

void check_raw_destination(const at::Tensor& tensor) {
  TORCH_CHECK(
      tensor.is_contiguous(c10::MemoryFormat::Contiguous),
      "KILO48 AIS destination must be contiguous");
  TORCH_CHECK(
      tensor.storage_offset() == 0,
      "KILO48 AIS destination must have zero storage offset");
  TORCH_CHECK(
      !tensor.is_conj() && !tensor.is_neg(),
      "KILO48 AIS destination has unsupported value bits");
  TORCH_CHECK(
      !tensor.requires_grad(),
      "KILO48 AIS destination must not require gradients while loading");
  const auto& storage = tensor.storage();
  TORCH_CHECK(
      tensor.data_ptr() == storage.data_ptr().get() &&
          tensor.nbytes() == storage.nbytes(),
      "KILO48 AIS destination must cover its complete base allocation");
}

OwnerSpans checked_raw_destination(const at::Tensor& tensor) {
  validate_kilo_storage(tensor);
  check_raw_destination(tensor);
  return g_allocator->full_owner_spans(tensor.data_ptr(), tensor.nbytes());
}

OwnerSpans checked_physical_raw_destination(const at::Tensor& tensor) {
  TORCH_CHECK(
      tensor.device().type() == c10::DeviceType::CUDA,
      "KILO48 exact AIS destination must be cuda:0 or cuda:1");
  check_raw_destination(tensor);
  TORCH_CHECK(
      tensor.nbytes() > 0,
      "KILO48 exact AIS destination must not be empty");
  const int device = tensor.get_device();
  TORCH_CHECK(
      device == 0 || device == 1,
      "KILO48 exact AIS destination must be cuda:0 or cuda:1");
  check_owner_local_pointer(
      tensor.data_ptr(), device, "KILO48 exact AIS destination");
  OwnerSpans spans;
  spans.pointers[device] = tensor.data_ptr();
  spans.bytes[device] = tensor.nbytes();
  return spans;
}

struct FileIdentity {
  std::int64_t device{};
  std::int64_t inode{};
  std::int64_t size{};
  std::int64_t mtime_ns{};
};

void check_file_identity(const struct stat& info, const FileIdentity& expected) {
  TORCH_CHECK(
      expected.device >= 0 && expected.inode >= 0 && expected.size >= 0 &&
          expected.mtime_ns >= 0,
      "KILO48 exact AIS source identity must be non-negative");
  TORCH_CHECK(
      static_cast<std::uint64_t>(info.st_dev) ==
              static_cast<std::uint64_t>(expected.device) &&
          static_cast<std::uint64_t>(info.st_ino) ==
              static_cast<std::uint64_t>(expected.inode) &&
          static_cast<std::uint64_t>(info.st_size) ==
              static_cast<std::uint64_t>(expected.size) &&
          info.st_mtim.tv_sec == expected.mtime_ns / 1000000000ll &&
          info.st_mtim.tv_nsec == expected.mtime_ns % 1000000000ll,
      "KILO48 exact AIS source changed after descriptor parsing");
  TORCH_CHECK(
      info.st_blocks >= 0 &&
          static_cast<std::uint64_t>(info.st_blocks) >=
              (static_cast<std::uint64_t>(info.st_size) + 511) / 512,
      "KILO48 exact AIS source must not be sparse");
}

void read_open_file_into_(
    const at::Tensor& destination,
    const OwnerSpans& spans,
    std::uint64_t source_size,
    std::uint64_t source_offset,
    std::size_t alignment,
    hsa_amd_ais_file_handle_t handle) {
  const auto& runtime = runtime_state();
  const auto payload_bytes = static_cast<std::uint64_t>(destination.nbytes());
  std::uint64_t written = 0;
  for (int device = 0; device < 2; ++device) {
    TORCH_INTERNAL_ASSERT(
        spans.bytes[device] == 0 || spans.pointers[device] != nullptr);
    TORCH_CHECK(
        reinterpret_cast<std::uintptr_t>(runtime.peer_staging[device]) %
                alignment ==
            0,
        "KILO48 AIS staging pointer is not direct-I/O aligned on GPU ",
        device);
    for (std::size_t owner_offset = 0; owner_offset < spans.bytes[device];) {
      const auto cursor = source_offset + written;
      const auto aligned_offset = cursor / alignment * alignment;
      const auto prefix = static_cast<std::size_t>(cursor - aligned_offset);
      const auto owner_left = spans.bytes[device] - owner_offset;
      const auto segment_left = kBackingChunk - owner_offset % kBackingChunk;
      const auto staging_left = kPeerStagingBytes - prefix;
      const auto take = std::min({owner_left, segment_left, staging_left});
      TORCH_INTERNAL_ASSERT(take != 0);
      const auto request_bytes = round_up(prefix + take, alignment);
      TORCH_INTERNAL_ASSERT(
          request_bytes != 0 && request_bytes <= kPeerStagingBytes);
      const auto expected = std::min<std::uint64_t>(
          request_bytes, source_size - aligned_offset);
      TORCH_CHECK(
          expected >= prefix + take,
          "KILO48 AIS aligned source window is shorter than its payload");

      KILO48_HIP_CHECK(hipSetDevice(device));
      std::uint64_t copied = std::numeric_limits<std::uint64_t>::max();
      std::int32_t io_status = std::numeric_limits<std::int32_t>::min();
      const auto status = hsa_amd_ais_file_read(
          handle,
          runtime.peer_staging[device],
          request_bytes,
          aligned_offset,
          &copied,
          &io_status);
      TORCH_CHECK(
          status == HSA_STATUS_SUCCESS,
          "KILO48 AIS read failed on GPU ",
          device,
          ": ",
          hsa_error(status),
          " hsa_status=",
          status,
          " io_status=",
          io_status,
          " copied=",
          copied);
      TORCH_CHECK(
          io_status == 0 && copied == expected,
          "KILO48 AIS short or failed read on GPU ",
          device,
          ": io_status=",
          io_status,
          " copied=",
          copied,
          " expected=",
          expected);

      copy_bytes_kernel(
          device,
          static_cast<std::uint8_t*>(spans.pointers[device]) + owner_offset,
          static_cast<std::uint8_t*>(runtime.peer_staging[device]) + prefix,
          take);
      KILO48_HIP_CHECK(hipStreamSynchronize(runtime.streams[device]));
      owner_offset += take;
      written += take;
    }
  }
  TORCH_INTERNAL_ASSERT(written == payload_bytes);
}

at::Tensor read_file_into_(
    at::Tensor destination,
    const OwnerSpans& spans,
    const std::string& path,
    std::int64_t file_offset,
    const std::optional<FileIdentity>& expected_identity,
    int physical_destination) {
  TORCH_CHECK(
      path.find('\0') == std::string::npos,
      "KILO48 AIS path contains an embedded NUL");
  TORCH_CHECK(file_offset >= 0, "KILO48 AIS file offset must be non-negative");

  const int raw_fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  const int open_error = errno;
  TORCH_CHECK(
      raw_fd >= 0,
      "KILO48 AIS could not open ",
      path,
      ": ",
      std::strerror(open_error));
  ScopedFd fd(raw_fd);
  struct stat info {};
  TORCH_CHECK(
      fstat(fd.value, &info) == 0,
      "KILO48 AIS could not stat ",
      path,
      ": ",
      std::strerror(errno));
  TORCH_CHECK(S_ISREG(info.st_mode), "KILO48 AIS source must be a regular file");
  TORCH_CHECK(info.st_size >= 0, "KILO48 AIS source has a negative size");
  if (expected_identity.has_value()) {
    check_file_identity(info, *expected_identity);
  }

  const auto source_size = static_cast<std::uint64_t>(info.st_size);
  const auto source_offset = static_cast<std::uint64_t>(file_offset);
  const auto payload_bytes = static_cast<std::uint64_t>(destination.nbytes());
  TORCH_CHECK(
      source_offset <= source_size && payload_bytes <= source_size - source_offset,
      "KILO48 AIS source range extends past end of file");
  if (payload_bytes == 0) {
    return destination;
  }

  const auto alignment = direct_io_alignment(fd.value);
  const auto& runtime = runtime_state();
  runtime.ensure_peer_staging();
  ensure_hsa_runtime();
  std::lock_guard<std::mutex> io_lock(runtime.peer_copy_mutex);
  PhysicalDeviceGuard physical_guard;
  if (physical_destination >= 0) {
    KILO48_HIP_CHECK(hipSetDevice(physical_destination));
    KILO48_HIP_CHECK(hipStreamSynchronize(
        c10::cuda::getCurrentCUDAStream(physical_destination).stream()));
  }
  synchronize_logical_streams();
  hsa_amd_ais_file_handle_t handle{};
  handle.fd = fd.value;
  read_open_file_into_(
      destination,
      spans,
      source_size,
      source_offset,
      alignment,
      handle);
  if (expected_identity.has_value()) {
    struct stat final_info {};
    TORCH_CHECK(
        fstat(fd.value, &final_info) == 0,
        "KILO48 exact AIS could not restat source: ",
        std::strerror(errno));
    check_file_identity(final_info, *expected_identity);
  }
  return destination;
}

void read_file_exact_many_(
    at::TensorList destinations,
    const std::string& path,
    c10::IntArrayRef file_offsets,
    std::int64_t source_device,
    std::int64_t source_inode,
    std::int64_t source_size,
    std::int64_t source_mtime_ns) {
  TORCH_CHECK(
      !destinations.empty() && destinations.size() == file_offsets.size(),
      "KILO48 exact AIS batch requires one offset per destination");
  TORCH_CHECK(
      destinations.size() <= 16384,
      "KILO48 exact AIS batch exceeds the descriptor limit");
  TORCH_CHECK(
      available_ram() >= kMinimumAvailableRam,
      "KILO48 exact AIS batch requires at least 3 GiB MemAvailable");

  std::vector<OwnerSpans> spans;
  std::vector<std::pair<int, std::uintptr_t>> pointers;
  std::array<bool, 2> used_devices{};
  spans.reserve(destinations.size());
  pointers.reserve(destinations.size());
  const bool logical_destinations =
      destinations.front().device().is_privateuseone();
  TORCH_CHECK(
      logical_destinations || destinations.front().device().is_cuda(),
      "KILO48 exact AIS batch destinations must be all kilo48 or all CUDA");
  for (const auto& destination : destinations) {
    TORCH_CHECK(
        destination.device().is_privateuseone() == logical_destinations &&
            (logical_destinations || destination.device().is_cuda()),
        "KILO48 exact AIS batch destinations must be homogeneous");
    TORCH_CHECK(
        destination.nbytes() > 0,
        "KILO48 exact AIS batch destination must not be empty");
    auto owner = logical_destinations
        ? checked_raw_destination(destination)
        : checked_physical_raw_destination(destination);
    const int device = logical_destinations ? 0 : destination.get_device();
    spans.push_back(owner);
    pointers.emplace_back(
        device, reinterpret_cast<std::uintptr_t>(destination.data_ptr()));
    if (!logical_destinations) {
      used_devices[device] = true;
    }
  }
  std::sort(pointers.begin(), pointers.end());
  TORCH_CHECK(
      std::adjacent_find(pointers.begin(), pointers.end()) == pointers.end(),
      "KILO48 exact AIS batch destinations must be distinct allocations");

  TORCH_CHECK(
      path.find('\0') == std::string::npos,
      "KILO48 AIS path contains an embedded NUL");
  const int raw_fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  const int open_error = errno;
  TORCH_CHECK(
      raw_fd >= 0,
      "KILO48 AIS could not open ",
      path,
      ": ",
      std::strerror(open_error));
  ScopedFd fd(raw_fd);
  struct stat info {};
  TORCH_CHECK(
      fstat(fd.value, &info) == 0,
      "KILO48 AIS could not stat ",
      path,
      ": ",
      std::strerror(errno));
  TORCH_CHECK(S_ISREG(info.st_mode), "KILO48 AIS source must be a regular file");
  TORCH_CHECK(info.st_size >= 0, "KILO48 AIS source has a negative size");
  const FileIdentity identity{
      source_device, source_inode, source_size, source_mtime_ns};
  check_file_identity(info, identity);

  const auto file_size = static_cast<std::uint64_t>(info.st_size);
  for (const auto index : c10::irange(destinations.size())) {
    TORCH_CHECK(
        file_offsets[index] >= 0,
        "KILO48 AIS file offset must be non-negative");
    const auto offset = static_cast<std::uint64_t>(file_offsets[index]);
    const auto bytes = static_cast<std::uint64_t>(destinations[index].nbytes());
    TORCH_CHECK(
        offset <= file_size && bytes <= file_size - offset,
        "KILO48 AIS source range extends past end of file");
  }
  std::vector<std::size_t> order(destinations.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(
      order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
        return file_offsets[left] < file_offsets[right];
      });
  for (int device = 0; device < 2; ++device) {
    TORCH_CHECK(
        physical_vram_free(device) >=
            kMinimumFreeVramPerGpu + kPeerStagingBytes,
        "KILO48 exact AIS batch preserves 3 GiB free on GPU ",
        device);
  }

  const auto alignment = direct_io_alignment(fd.value);
  const auto& runtime = runtime_state();
  runtime.ensure_peer_staging();
  for (int device = 0; device < 2; ++device) {
    TORCH_CHECK(
        physical_vram_free(device) >= kMinimumFreeVramPerGpu,
        "KILO48 exact AIS batch preserves 3 GiB free on GPU ",
        device);
  }
  ensure_hsa_runtime();
  std::lock_guard<std::mutex> io_lock(runtime.peer_copy_mutex);
  PhysicalDeviceGuard physical_guard;
  for (int device = 0; device < 2; ++device) {
    if (!used_devices[device]) {
      continue;
    }
    KILO48_HIP_CHECK(hipSetDevice(device));
    KILO48_HIP_CHECK(hipStreamSynchronize(
        c10::cuda::getCurrentCUDAStream(device).stream()));
  }
  synchronize_logical_streams();
  hsa_amd_ais_file_handle_t handle{};
  handle.fd = fd.value;

  for (const auto index : order) {
    read_open_file_into_(
        destinations[index],
        spans[index],
        file_size,
        static_cast<std::uint64_t>(file_offsets[index]),
        alignment,
        handle);
  }
  struct stat final_info {};
  TORCH_CHECK(
      fstat(fd.value, &final_info) == 0,
      "KILO48 exact AIS batch could not restat source: ",
      std::strerror(errno));
  check_file_identity(final_info, identity);
}

at::Tensor read_file_(
    at::Tensor destination,
    const std::string& path,
    std::int64_t file_offset) {
  return read_file_into_(
      destination,
      checked_raw_destination(destination),
      path,
      file_offset,
      std::nullopt,
      -1);
}

at::Tensor read_file_exact_(
    at::Tensor destination,
    const std::string& path,
    std::int64_t file_offset,
    std::int64_t source_device,
    std::int64_t source_inode,
    std::int64_t source_size,
    std::int64_t source_mtime_ns) {
  return read_file_into_(
      destination,
      checked_physical_raw_destination(destination),
      path,
      file_offset,
      FileIdentity{source_device, source_inode, source_size, source_mtime_ns},
      destination.get_device());
}

void copy_owner_local(
    int device,
    void* destination,
    const void* source,
    std::size_t bytes) {
  copy_bytes_kernel(device, destination, source, bytes);
}

void copy_owner_peer(
    int destination_device,
    void* destination,
    int source_device,
    const void* source,
    std::size_t bytes) {
  if (bytes == 0) {
    return;
  }
  TORCH_INTERNAL_ASSERT(destination_device != source_device);
  TORCH_INTERNAL_ASSERT(destination != nullptr && source != nullptr);
  const auto& runtime = runtime_state();
  runtime.ensure_peer_staging();
  std::lock_guard<std::mutex> copy_lock(runtime.peer_copy_mutex);
  PhysicalDeviceGuard physical_guard;
  for (std::size_t offset = 0; offset < bytes;) {
    const auto chunk = std::min(kPeerStagingBytes, bytes - offset);
    copy_bytes_kernel(
        source_device,
        runtime.peer_staging[source_device],
        static_cast<const std::uint8_t*>(source) + offset,
        chunk);
    KILO48_HIP_CHECK(hipSetDevice(source_device));
    KILO48_HIP_CHECK(hipMemcpyPeerAsync(
        runtime.peer_staging[destination_device],
        destination_device,
        runtime.peer_staging[source_device],
        source_device,
        chunk,
        runtime.streams[source_device]));
    KILO48_HIP_CHECK(hipEventRecord(
        runtime.peer_copy_done[source_device], runtime.streams[source_device]));
    KILO48_HIP_CHECK(hipSetDevice(destination_device));
    KILO48_HIP_CHECK(hipStreamWaitEvent(
        runtime.streams[destination_device],
        runtime.peer_copy_done[source_device],
        0));
    copy_bytes_kernel(
        destination_device,
        static_cast<std::uint8_t*>(destination) + offset,
        runtime.peer_staging[destination_device],
        chunk);
    KILO48_HIP_CHECK(
        hipStreamSynchronize(runtime.streams[destination_device]));
    offset += chunk;
  }
}

void copy_owner_peer_duplex(
    void* destination_on_0,
    const void* source_on_1,
    std::size_t bytes_1_to_0,
    void* destination_on_1,
    const void* source_on_0,
    std::size_t bytes_0_to_1) {
  if (bytes_1_to_0 == 0 || bytes_0_to_1 == 0) {
    copy_owner_peer(0, destination_on_0, 1, source_on_1, bytes_1_to_0);
    copy_owner_peer(1, destination_on_1, 0, source_on_0, bytes_0_to_1);
    return;
  }
  TORCH_INTERNAL_ASSERT(
      destination_on_0 != nullptr && source_on_1 != nullptr &&
      destination_on_1 != nullptr && source_on_0 != nullptr);
  const auto& runtime = runtime_state();
  if (!runtime.try_ensure_peer_staging_aux()) {
    copy_owner_peer(0, destination_on_0, 1, source_on_1, bytes_1_to_0);
    copy_owner_peer(1, destination_on_1, 0, source_on_0, bytes_0_to_1);
    return;
  }
  std::lock_guard<std::mutex> copy_lock(runtime.peer_copy_mutex);
  PhysicalDeviceGuard physical_guard;
  std::array<std::size_t, 2> offsets{};
  const std::array<std::size_t, 2> bytes{bytes_0_to_1, bytes_1_to_0};
  const std::array<const void*, 2> sources{source_on_0, source_on_1};
  const std::array<void*, 2> destinations{destination_on_1, destination_on_0};
  while (offsets[0] < bytes[0] || offsets[1] < bytes[1]) {
    std::array<std::size_t, 2> chunks{};
    for (int source_device = 0; source_device < 2; ++source_device) {
      if (offsets[source_device] == bytes[source_device]) {
        continue;
      }
      const int destination_device = 1 - source_device;
      chunks[source_device] = std::min(
          kPeerStagingBytes, bytes[source_device] - offsets[source_device]);
      copy_bytes_kernel(
          source_device,
          runtime.peer_staging[source_device],
          static_cast<const std::uint8_t*>(sources[source_device]) +
              offsets[source_device],
          chunks[source_device]);
      KILO48_HIP_CHECK(hipSetDevice(source_device));
      KILO48_HIP_CHECK(hipMemcpyPeerAsync(
          runtime.peer_staging_aux[destination_device],
          destination_device,
          runtime.peer_staging[source_device],
          source_device,
          chunks[source_device],
          runtime.streams[source_device]));
      KILO48_HIP_CHECK(hipEventRecord(
          runtime.peer_copy_done[source_device],
          runtime.streams[source_device]));
    }
    for (int destination_device = 0; destination_device < 2;
         ++destination_device) {
      const int source_device = 1 - destination_device;
      if (chunks[source_device] == 0) {
        continue;
      }
      KILO48_HIP_CHECK(hipSetDevice(destination_device));
      KILO48_HIP_CHECK(hipStreamWaitEvent(
          runtime.streams[destination_device],
          runtime.peer_copy_done[source_device],
          0));
      copy_bytes_kernel(
          destination_device,
          static_cast<std::uint8_t*>(destinations[source_device]) +
              offsets[source_device],
          runtime.peer_staging_aux[destination_device],
          chunks[source_device]);
    }
    for (int device = 0; device < 2; ++device) {
      if (chunks[1 - device] != 0) {
        KILO48_HIP_CHECK(hipSetDevice(device));
        KILO48_HIP_CHECK(hipStreamSynchronize(runtime.streams[device]));
      }
    }
    for (int source_device = 0; source_device < 2; ++source_device) {
      offsets[source_device] += chunks[source_device];
    }
  }
}

void replicate_owner_spans(
    const OwnerSpans& source,
    const OwnerSpans& destination,
    std::size_t destination_offset = 0) {
  const auto source_bytes = checked_byte_sum(
      source.bytes[0], source.bytes[1], "KILO48 replicated source");
  for (int device = 0; device < 2; ++device) {
    TORCH_CHECK(
        destination_offset <= destination.bytes[device] &&
            source_bytes <= destination.bytes[device] - destination_offset,
        "KILO48 replicated destination is too small");
  }
  auto* destination_0 =
      static_cast<std::uint8_t*>(destination.pointers[0]) + destination_offset;
  auto* destination_1 =
      static_cast<std::uint8_t*>(destination.pointers[1]) + destination_offset;
  copy_owner_local(0, destination_0, source.pointers[0], source.bytes[0]);
  copy_owner_local(
      1,
      destination_1 + source.bytes[0],
      source.pointers[1],
      source.bytes[1]);
  copy_owner_peer_duplex(
      destination_0 + source.bytes[0],
      source.pointers[1],
      source.bytes[1],
      destination_1,
      source.pointers[0],
      source.bytes[0]);
}

at::Tensor& fill_scalar(at::Tensor& self, const at::Scalar& value) {
  TORCH_CHECK(!value.isSymbolic() && !value.isComplex(), "KILO48 fill requires a real scalar");
  const auto spans = checked_owner_spans(self, "KILO48 fill tensor");
  const auto& runtime = runtime_state();
  for (int device = 0; device < 2; ++device) {
    if (spans.bytes[device] == 0) {
      continue;
    }
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical = physical_owner_view(
        spans.pointers[device],
        spans.bytes[device],
        self.scalar_type(),
        device);
    at::fill_(physical, value);
  }
  return self;
}

at::Tensor& zero(at::Tensor& self) {
  return fill_scalar(self, at::Scalar(0.0f));
}

enum class BinaryOperation { Add, Sub, Mul, Div };

OwnerSpans checked_dense_range(
    const at::Tensor& tensor,
    const std::string& name) {
  check_device(tensor.device());
  TORCH_CHECK(
      supported_owner_dtype(tensor.scalar_type()),
      name,
      " must have float16, bfloat16, or float32 dtype");
  TORCH_CHECK(
      tensor.layout() == c10::Layout::Strided && tensor.is_contiguous(),
      name,
      " must be contiguous in logical order");
  TORCH_CHECK(tensor.numel() > 0, name, " must not be empty");
  TORCH_CHECK(!tensor.is_conj() && !tensor.is_neg(), name, " has unsupported value bits");
  check_inference_only(tensor, name);
  validate_kilo_storage(tensor);
  return g_allocator->owner_spans_for_range(tensor.data_ptr(), tensor.nbytes());
}

bool is_full_dense_tensor(const at::Tensor& tensor) {
  return tensor.layout() == c10::Layout::Strided && tensor.is_contiguous() &&
      tensor.storage_offset() == 0 && tensor.has_storage() &&
      tensor.data_ptr() == tensor.storage().data_ptr().get() &&
      tensor.nbytes() == tensor.storage().nbytes();
}

struct ReplicatedOperand {
  at::Tensor scratch;
  OwnerSpans spans;
  std::size_t bytes{};
  bool contiguous{};
};

ReplicatedOperand replicate_operand(
    const at::Tensor& tensor,
    const std::string& name) {
  check_device(tensor.device());
  TORCH_CHECK(
      supported_owner_dtype(tensor.scalar_type()),
      name,
      " must have float16, bfloat16, or float32 dtype");
  TORCH_CHECK(
      tensor.layout() == c10::Layout::Strided,
      name,
      " must have strided layout");
  TORCH_CHECK(tensor.numel() > 0, name, " must not be empty");
  TORCH_CHECK(!tensor.is_conj() && !tensor.is_neg(), name, " has unsupported value bits");
  check_inference_only(tensor, name);
  validate_kilo_storage(tensor);

  const auto contiguous = tensor.is_contiguous();
  const auto bytes = contiguous ? tensor.nbytes() : tensor.storage().nbytes();
  const auto source = contiguous
      ? g_allocator->owner_spans_for_range(tensor.data_ptr(), tensor.nbytes())
      : g_allocator->full_owner_spans(
            tensor.storage().data_ptr().get(), tensor.storage().nbytes());
  auto scratch = paired_scratch(
      bytes, tensor.scalar_type(), tensor.device(), name.c_str());
  const auto spans = checked_owner_spans(scratch, name);
  replicate_owner_spans(source, spans);
  return {std::move(scratch), spans, bytes, contiguous};
}

at::Tensor physical_operand(
    const ReplicatedOperand& replica,
    const at::Tensor& logical,
    int device) {
  auto storage = physical_owner_view(
      replica.spans.pointers[device],
      replica.bytes,
      logical.scalar_type(),
      device);
  if (replica.contiguous) {
    return storage.view(logical.sizes());
  }
  return at::as_strided(
      storage,
      logical.sizes(),
      logical.strides(),
      logical.storage_offset());
}

at::Tensor physical_binary(
    BinaryOperation operation,
    const at::Tensor& left,
    const at::Tensor& right,
    const at::Scalar& alpha) {
  switch (operation) {
    case BinaryOperation::Add:
      return at::add(left, right, alpha);
    case BinaryOperation::Sub:
      return at::sub(left, right, alpha);
    case BinaryOperation::Mul:
      return at::mul(left, right);
    case BinaryOperation::Div:
      return at::div(left, right);
  }
  TORCH_INTERNAL_ASSERT(false);
}

void physical_binary_out(
    BinaryOperation operation,
    at::Tensor& output,
    const at::Tensor& left,
    const at::Tensor& right,
    const at::Scalar& alpha) {
  switch (operation) {
    case BinaryOperation::Add:
      at::add_out(output, left, right, alpha);
      return;
    case BinaryOperation::Sub:
      at::sub_out(output, left, right, alpha);
      return;
    case BinaryOperation::Mul:
      at::mul_out(output, left, right);
      return;
    case BinaryOperation::Div:
      at::div_out(output, left, right);
      return;
  }
  TORCH_INTERNAL_ASSERT(false);
}

at::Tensor replicated_scalar_tensor(
    const at::Tensor& self,
    const at::Scalar& scalar,
    BinaryOperation operation,
    const at::Scalar& alpha,
    const char* name) {
  synchronize_logical_streams();
  auto replica = replicate_operand(self, name);
  synchronize_logical_streams();

  const auto& runtime = runtime_state();
  std::array<at::Tensor, 2> physical_outputs;
  for (int device = 0; device < 2; ++device) {
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical_input = physical_operand(replica, self, device);
    switch (operation) {
      case BinaryOperation::Add:
        physical_outputs[device] = at::add(physical_input, scalar, alpha);
        break;
      case BinaryOperation::Sub:
        physical_outputs[device] = at::sub(physical_input, scalar, alpha);
        break;
      case BinaryOperation::Mul:
        physical_outputs[device] = at::mul(physical_input, scalar);
        break;
      case BinaryOperation::Div:
        physical_outputs[device] = at::div(physical_input, scalar);
        break;
    }
    TORCH_CHECK(
        physical_outputs[device].storage_offset() == 0 &&
            physical_outputs[device].is_non_overlapping_and_dense(),
        name,
        " produced an unsupported physical layout");
  }
  TORCH_CHECK(
      physical_outputs[0].strides().equals(physical_outputs[1].strides()),
      name,
      " produced inconsistent physical layouts");
  auto output = empty_strided(
      self.sizes(),
      physical_outputs[0].strides(),
      self.scalar_type(),
      c10::Layout::Strided,
      self.device(),
      false);
  validate_kilo_storage(output);
  const auto output_spans = g_allocator->full_owner_spans(
      output.storage().data_ptr().get(), output.storage().nbytes());
  for (int device = 0; device < 2; ++device) {
    if (output_spans.bytes[device] == 0) {
      continue;
    }
    const auto source_offset = device == 0 ? 0 : output_spans.bytes[0];
    copy_bytes_kernel(
        device,
        output_spans.pointers[device],
        static_cast<std::uint8_t*>(physical_outputs[device].data_ptr()) + source_offset,
        output_spans.bytes[device]);
  }
  return output;
}

at::Tensor binary_tensor(
    const at::Tensor& left,
    const at::Tensor& right,
    BinaryOperation operation,
    const char* operation_name,
    const at::Scalar& alpha = at::Scalar(1)) {
  const auto prefix = std::string("KILO48 ") + operation_name;
  const auto left_cpu_scalar =
      left.device().is_cpu() && left.dim() == 0 && left.numel() == 1;
  const auto right_cpu_scalar =
      right.device().is_cpu() && right.dim() == 0 && right.numel() == 1;
  if (left_cpu_scalar || right_cpu_scalar) {
    TORCH_CHECK(
        left_cpu_scalar != right_cpu_scalar,
        prefix,
        " requires one KILO48 tensor");
    if (left_cpu_scalar) {
      TORCH_CHECK(
          operation == BinaryOperation::Add || operation == BinaryOperation::Mul,
          prefix,
          " does not support a scalar left operand");
      TORCH_CHECK(
          operation != BinaryOperation::Add || alpha.toDouble() == 1.0,
          prefix,
          " scalar-left add requires alpha=1");
    }
    const auto& tensor = left_cpu_scalar ? right : left;
    const auto scalar = (left_cpu_scalar ? left : right).item();
    return replicated_scalar_tensor(
        tensor, scalar, operation, alpha, (prefix + " scalar tensor").c_str());
  }

  TORCH_CHECK(
      left.scalar_type() == right.scalar_type(),
      prefix,
      " requires identical dtypes; mixed-dtype promotion is not implemented");
  if (left.sizes().equals(right.sizes()) &&
      is_full_dense_tensor(left) && is_full_dense_tensor(right)) {
    const auto left_spans = checked_owner_spans(left, prefix + " left tensor");
    const auto right_spans = checked_owner_spans(right, prefix + " right tensor");
    auto output = empty_memory_format(
        left.sizes(),
        left.scalar_type(),
        c10::Layout::Strided,
        left.device(),
        false,
        c10::MemoryFormat::Contiguous);
    const auto output_spans = checked_owner_spans(output, prefix + " output tensor");
    TORCH_INTERNAL_ASSERT(left_spans.bytes == right_spans.bytes);
    TORCH_INTERNAL_ASSERT(left_spans.bytes == output_spans.bytes);
    const auto& runtime = runtime_state();
    for (int device = 0; device < 2; ++device) {
      if (left_spans.bytes[device] == 0) {
        continue;
      }
      const auto stream = c10::cuda::getStreamFromExternal(
          runtime.streams[device], static_cast<c10::DeviceIndex>(device));
      const c10::cuda::CUDAStreamGuard stream_guard(stream);
      auto physical_left = physical_owner_view(
          left_spans.pointers[device], left_spans.bytes[device], left.scalar_type(), device);
      auto physical_right = physical_owner_view(
          right_spans.pointers[device], right_spans.bytes[device], right.scalar_type(), device);
      auto physical_output = physical_owner_view(
          output_spans.pointers[device], output_spans.bytes[device], output.scalar_type(), device);
      physical_binary_out(operation, physical_output, physical_left, physical_right, alpha);
    }
    return output;
  }

  const auto output_sizes = at::infer_size_dimvector(left.sizes(), right.sizes());
  synchronize_logical_streams();
  auto left_replica = replicate_operand(left, prefix + " left tensor");
  auto right_replica = replicate_operand(right, prefix + " right tensor");
  synchronize_logical_streams();

  const auto& runtime = runtime_state();
  std::array<at::Tensor, 2> physical_outputs;
  for (int device = 0; device < 2; ++device) {
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    physical_outputs[device] = physical_binary(
        operation,
        physical_operand(left_replica, left, device),
        physical_operand(right_replica, right, device),
        alpha);
    TORCH_CHECK(
        physical_outputs[device].storage_offset() == 0 &&
            physical_outputs[device].is_non_overlapping_and_dense(),
        prefix,
        " produced an unsupported physical layout");
  }
  TORCH_CHECK(
      physical_outputs[0].sizes().equals(output_sizes) &&
          physical_outputs[0].strides().equals(physical_outputs[1].strides()),
      prefix,
      " produced inconsistent physical layouts");
  auto output = empty_strided(
      output_sizes,
      physical_outputs[0].strides(),
      left.scalar_type(),
      c10::Layout::Strided,
      left.device(),
      false);
  validate_kilo_storage(output);
  const auto output_spans = g_allocator->full_owner_spans(
      output.storage().data_ptr().get(), output.storage().nbytes());
  for (int device = 0; device < 2; ++device) {
    if (output_spans.bytes[device] == 0) {
      continue;
    }
    const auto source_offset = device == 0 ? 0 : output_spans.bytes[0];
    copy_bytes_kernel(
        device,
        output_spans.pointers[device],
        static_cast<std::uint8_t*>(physical_outputs[device].data_ptr()) + source_offset,
        output_spans.bytes[device]);
  }
  // ponytail: broadcast/view fallback replicates inputs; shard common B,T,D
  // modulation only if profiling shows this correctness path dominates.
  return output;
}

at::Tensor add_tensor(
    const at::Tensor& left,
    const at::Tensor& right,
    const at::Scalar& alpha) {
  TORCH_CHECK(
      !alpha.isSymbolic() && !alpha.isComplex(),
      "KILO48 add requires a real alpha");
  return binary_tensor(left, right, BinaryOperation::Add, "add", alpha);
}

at::Tensor sub_tensor(
    const at::Tensor& left,
    const at::Tensor& right,
    const at::Scalar& alpha) {
  TORCH_CHECK(
      !alpha.isSymbolic() && !alpha.isComplex(),
      "KILO48 sub requires a real alpha");
  return binary_tensor(left, right, BinaryOperation::Sub, "sub", alpha);
}

at::Tensor mul_tensor(const at::Tensor& left, const at::Tensor& right) {
  return binary_tensor(left, right, BinaryOperation::Mul, "mul");
}

at::Tensor div_tensor(const at::Tensor& left, const at::Tensor& right) {
  return binary_tensor(left, right, BinaryOperation::Div, "div");
}

enum class UnaryOperation { Neg, Sigmoid };

at::Tensor unary_tensor(
    const at::Tensor& self,
    UnaryOperation operation,
    const char* name) {
  synchronize_logical_streams();
  auto replica = replicate_operand(self, name);
  synchronize_logical_streams();

  const auto& runtime = runtime_state();
  std::array<at::Tensor, 2> physical_outputs;
  for (int device = 0; device < 2; ++device) {
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical_input = physical_operand(replica, self, device);
    physical_outputs[device] = operation == UnaryOperation::Neg
        ? at::neg(physical_input)
        : at::sigmoid(physical_input);
    TORCH_CHECK(
        physical_outputs[device].storage_offset() == 0 &&
            physical_outputs[device].is_non_overlapping_and_dense(),
        name,
        " produced an unsupported physical layout");
  }
  TORCH_CHECK(
      physical_outputs[0].strides().equals(physical_outputs[1].strides()),
      name,
      " produced inconsistent physical layouts");
  auto output = empty_strided(
      self.sizes(),
      physical_outputs[0].strides(),
      self.scalar_type(),
      c10::Layout::Strided,
      self.device(),
      false);
  validate_kilo_storage(output);
  const auto output_spans = g_allocator->full_owner_spans(
      output.storage().data_ptr().get(), output.storage().nbytes());
  for (int device = 0; device < 2; ++device) {
    if (output_spans.bytes[device] == 0) {
      continue;
    }
    const auto source_offset = device == 0 ? 0 : output_spans.bytes[0];
    copy_bytes_kernel(
        device,
        output_spans.pointers[device],
        static_cast<std::uint8_t*>(physical_outputs[device].data_ptr()) +
            source_offset,
        output_spans.bytes[device]);
  }
  return output;
}

at::Tensor neg_tensor(const at::Tensor& self) {
  return unary_tensor(self, UnaryOperation::Neg, "KILO48 neg tensor");
}

at::Tensor sigmoid_tensor(const at::Tensor& self) {
  return unary_tensor(self, UnaryOperation::Sigmoid, "KILO48 sigmoid tensor");
}

std::int64_t checked_arange_size(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step) {
  TORCH_CHECK(
      start.isIntegral(false) && end.isIntegral(false) &&
          step.isIntegral(false),
      "KILO48 arange currently requires integer start, end, and step");
  const auto first = start.toLong();
  const auto last = end.toLong();
  const auto stride = step.toLong();
  TORCH_CHECK(stride != 0, "KILO48 arange step must not be zero");
  const auto distance = stride > 0
      ? static_cast<__int128>(last) - first
      : static_cast<__int128>(first) - last;
  const auto magnitude = stride > 0
      ? static_cast<__int128>(stride)
      : -static_cast<__int128>(stride);
  const auto expected = distance <= 0
      ? static_cast<__int128>(0)
      : (distance + magnitude - 1) / magnitude;
  TORCH_CHECK(
      expected <= std::numeric_limits<std::int64_t>::max(),
      "KILO48 arange size overflows int64");
  return static_cast<std::int64_t>(expected);
}

at::Tensor& arange_start_out(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    at::Tensor& out) {
  TORCH_CHECK(
      checked_arange_size(start, end, step) == out.numel(),
      "KILO48 arange output size is inconsistent with its range");
  const auto first = start.toLong();
  const auto stride = step.toLong();

  const auto spans = checked_owner_spans(out, "KILO48 arange output");
  const auto element_size = static_cast<std::size_t>(out.element_size());
  std::size_t offset = 0;
  const auto& runtime = runtime_state();
  for (int device = 0; device < 2; ++device) {
    if (spans.bytes[device] == 0) {
      continue;
    }
    const auto count = spans.bytes[device] / element_size;
    const auto local_first = static_cast<__int128>(first) +
        static_cast<__int128>(stride) * offset;
    const auto local_last = local_first +
        static_cast<__int128>(stride) * count;
    TORCH_CHECK(
        local_first >= std::numeric_limits<std::int64_t>::min() &&
            local_first <= std::numeric_limits<std::int64_t>::max() &&
            local_last >= std::numeric_limits<std::int64_t>::min() &&
            local_last <= std::numeric_limits<std::int64_t>::max(),
        "KILO48 arange owner range overflows int64");
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical = physical_owner_view(
        spans.pointers[device],
        spans.bytes[device],
        out.scalar_type(),
        device);
    at::arange_out(
        physical,
        at::Scalar(static_cast<std::int64_t>(local_first)),
        at::Scalar(static_cast<std::int64_t>(local_last)),
        step);
    offset += count;
  }
  return out;
}

at::Tensor arange_start(
    const at::Scalar& start,
    const at::Scalar& end,
    std::optional<c10::ScalarType> dtype,
    std::optional<c10::Layout> layout,
    std::optional<c10::Device> device,
    std::optional<bool> pin_memory) {
  TORCH_CHECK(dtype.has_value(), "KILO48 arange requires an explicit dtype");
  TORCH_CHECK(
      supported_owner_dtype(*dtype),
      "KILO48 arange supports float16, bfloat16, or float32 dtype");
  TORCH_CHECK(device.has_value(), "KILO48 arange requires an explicit device");
  const auto count = checked_arange_size(start, end, at::Scalar(1));
  auto output = empty_memory_format(
      {count},
      dtype,
      layout,
      device,
      pin_memory,
      c10::MemoryFormat::Contiguous);
  return arange_start_out(start, end, at::Scalar(1), output);
}

at::Tensor arange_start_step(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    std::optional<c10::ScalarType> dtype,
    std::optional<c10::Layout> layout,
    std::optional<c10::Device> device,
    std::optional<bool> pin_memory) {
  TORCH_CHECK(dtype.has_value(), "KILO48 arange requires an explicit dtype");
  TORCH_CHECK(
      supported_owner_dtype(*dtype),
      "KILO48 arange supports float16, bfloat16, or float32 dtype");
  TORCH_CHECK(device.has_value(), "KILO48 arange requires an explicit device");
  const auto count = checked_arange_size(start, end, step);
  auto output = empty_memory_format(
      {count},
      dtype,
      layout,
      device,
      pin_memory,
      c10::MemoryFormat::Contiguous);
  return arange_start_out(start, end, step, output);
}

at::Tensor cat_tensors(
    const at::ITensorListRef& tensors,
    std::int64_t dimension) {
  TORCH_CHECK(!tensors.empty(), "KILO48 cat requires at least one tensor");
  std::vector<at::Tensor> logical_tensors;
  logical_tensors.reserve(tensors.size());
  for (const auto& tensor : tensors) {
    logical_tensors.push_back(tensor);
  }
  const auto dtype = logical_tensors[0].scalar_type();
  const auto device = logical_tensors[0].device();
  std::vector<ReplicatedOperand> replicas;
  replicas.reserve(tensors.size());
  synchronize_logical_streams();
  for (const auto index : c10::irange(tensors.size())) {
    TORCH_CHECK(
        logical_tensors[index].scalar_type() == dtype &&
            logical_tensors[index].device() == device,
        "KILO48 cat requires identical dtypes and devices");
    replicas.push_back(replicate_operand(
        logical_tensors[index],
        "KILO48 cat tensor " + std::to_string(index)));
  }
  synchronize_logical_streams();

  const auto& runtime = runtime_state();
  std::array<at::Tensor, 2> physical_outputs;
  for (int physical_device = 0; physical_device < 2; ++physical_device) {
    std::vector<at::Tensor> inputs;
    inputs.reserve(tensors.size());
    for (const auto index : c10::irange(tensors.size())) {
      inputs.push_back(physical_operand(
          replicas[index], logical_tensors[index], physical_device));
    }
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[physical_device],
        static_cast<c10::DeviceIndex>(physical_device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    physical_outputs[physical_device] = at::cat(inputs, dimension);
    TORCH_CHECK(
        physical_outputs[physical_device].is_contiguous() &&
            physical_outputs[physical_device].scalar_type() == dtype,
        "KILO48 cat produced an unsupported physical output");
  }
  TORCH_CHECK(
      physical_outputs[0].sizes().equals(physical_outputs[1].sizes()),
      "KILO48 cat produced inconsistent physical shapes");
  auto output = empty_memory_format(
      physical_outputs[0].sizes(),
      dtype,
      c10::Layout::Strided,
      device,
      false,
      c10::MemoryFormat::Contiguous);
  const auto output_spans = checked_owner_spans(output, "KILO48 cat output");
  for (int physical_device = 0; physical_device < 2; ++physical_device) {
    if (output_spans.bytes[physical_device] == 0) {
      continue;
    }
    const auto source_offset = physical_device == 0 ? 0 : output_spans.bytes[0];
    copy_bytes_kernel(
        physical_device,
        output_spans.pointers[physical_device],
        static_cast<std::uint8_t*>(
            physical_outputs[physical_device].data_ptr()) + source_offset,
        output_spans.bytes[physical_device]);
  }
  // ponytail: cat replicates small preprocessing inputs; add sharded concat
  // only when a real model concatenates capacity-sized tensors.
  return output;
}

at::Tensor copy_from(
    const at::Tensor& source,
    const at::Tensor& destination,
    bool non_blocking) {
  TORCH_CHECK(!non_blocking, "KILO48 _copy_from does not support non-blocking copy");
  TORCH_CHECK(
      source.sizes().equals(destination.sizes()) && source.numel() > 0,
      "KILO48 _copy_from requires identical nonempty shapes");

  const bool source_cuda = source.device().is_cuda();
  const bool destination_cuda = destination.device().is_cuda();
  const bool source_kilo = source.device().is_privateuseone();
  const bool destination_kilo = destination.device().is_privateuseone();
  if ((source_cuda && destination_kilo) ||
      (source_kilo && destination_cuda)) {
    const auto& logical = destination_kilo ? destination : source;
    const auto& physical = source_cuda ? source : destination;
    TORCH_CHECK(
        source.scalar_type() == destination.scalar_type(),
        "KILO48 physical copy requires identical dtypes");
    const auto logical_spans = checked_owner_spans(
        logical, "KILO48 _copy_from logical tensor");
    TORCH_CHECK(
        is_full_dense_tensor(physical),
        "KILO48 _copy_from physical tensor must own one complete contiguous dense storage");
    TORCH_CHECK(
        !physical.is_conj() && !physical.is_neg(),
        "KILO48 _copy_from physical tensor has unsupported value bits");
    check_inference_only(physical, "KILO48 _copy_from physical tensor");
    const int physical_device = physical.get_device();
    TORCH_CHECK(
        physical_device == 0 || physical_device == 1,
        "KILO48 _copy_from physical tensor must be on CUDA GPU 0 or 1");
    check_owner_local_pointer(
        physical.data_ptr(),
        physical_device,
        "KILO48 _copy_from physical tensor");
    TORCH_INTERNAL_ASSERT(
        logical_spans.bytes[0] + logical_spans.bytes[1] == physical.nbytes());
    TORCH_CHECK(
        available_ram() >= kMinimumAvailableRam,
        "KILO48 physical copy requires at least 3 GiB MemAvailable");

    PhysicalDeviceGuard physical_guard;
    KILO48_HIP_CHECK(hipSetDevice(physical_device));
    KILO48_HIP_CHECK(hipStreamSynchronize(
        c10::cuda::getCurrentCUDAStream(physical_device).stream()));
    synchronize_logical_streams();
    TORCH_CHECK(
        available_ram() >= kMinimumAvailableRam,
        "KILO48 physical copy requires at least 3 GiB MemAvailable");

    std::size_t offset = 0;
    for (int owner = 0; owner < 2; ++owner) {
      const auto bytes = logical_spans.bytes[owner];
      if (bytes == 0) {
        continue;
      }
      auto* physical_pointer =
          static_cast<std::uint8_t*>(physical.data_ptr()) + offset;
      void* copy_destination = destination_kilo
          ? logical_spans.pointers[owner]
          : physical_pointer;
      const void* copy_source = destination_kilo
          ? physical_pointer
          : logical_spans.pointers[owner];
      const int destination_device = destination_kilo ? owner : physical_device;
      const int source_device = destination_kilo ? physical_device : owner;
      if (destination_device == source_device) {
        copy_owner_local(
            destination_device, copy_destination, copy_source, bytes);
      } else {
        copy_owner_peer(
            destination_device,
            copy_destination,
            source_device,
            copy_source,
            bytes);
      }
      offset += bytes;
    }
    TORCH_INTERNAL_ASSERT(offset == physical.nbytes());
    synchronize_logical_streams();
    return destination;
  }

  check_device(destination.device());
  validate_kilo_storage(destination);
  TORCH_CHECK(
      supported_owner_dtype(destination.scalar_type()),
      "KILO48 _copy_from destination must have float16, bfloat16, or float32 dtype");
  TORCH_CHECK(
      destination.is_non_overlapping_and_dense() &&
          destination.storage_offset() == 0 &&
          destination.nbytes() == destination.storage().nbytes(),
      "KILO48 _copy_from destination must be a complete dense storage");
  check_inference_only(destination, "KILO48 _copy_from destination");
  const auto destination_spans = g_allocator->full_owner_spans(
      destination.storage().data_ptr().get(), destination.storage().nbytes());

  if (source.device().is_cpu()) {
    check_inference_only(source, "KILO48 _copy_from source");
    TORCH_CHECK(
        source.scalar_type() == destination.scalar_type() &&
            source.is_contiguous() && destination.is_contiguous() &&
            !source.is_conj() && !source.is_neg(),
        "KILO48 host input requires matching dtype and contiguous dense tensors");
    TORCH_CHECK(
        source.nbytes() <= kMaxHostInputBytes,
        "KILO48 host input exceeds the 1 MiB metadata/input limit");
    const auto& runtime = runtime_state();
    PhysicalDeviceGuard physical_guard;
    std::size_t source_offset = 0;
    for (int device = 0; device < 2; ++device) {
      if (destination_spans.bytes[device] == 0) {
        continue;
      }
      KILO48_HIP_CHECK(hipSetDevice(device));
      KILO48_HIP_CHECK(hipMemcpyWithStream(
          destination_spans.pointers[device],
          static_cast<const std::uint8_t*>(source.data_ptr()) + source_offset,
          destination_spans.bytes[device],
          hipMemcpyHostToDevice,
          runtime.streams[device]));
      source_offset += destination_spans.bytes[device];
    }
    return destination;
  }

  check_device(source.device());
  synchronize_logical_streams();
  auto source_replica = replicate_operand(
      source, "KILO48 _copy_from source");
  synchronize_logical_streams();

  const auto& runtime = runtime_state();
  std::array<at::Tensor, 2> materialized;
  for (int device = 0; device < 2; ++device) {
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    materialized[device] = at::empty_strided(
        destination.sizes(),
        destination.strides(),
        at::TensorOptions()
            .dtype(destination.scalar_type())
            .device(c10::Device(c10::DeviceType::CUDA, device)));
    materialized[device].copy_(
        physical_operand(source_replica, source, device), false);
    TORCH_INTERNAL_ASSERT(
        materialized[device].storage_offset() == 0 &&
        materialized[device].storage().nbytes() == destination.storage().nbytes());
    if (destination_spans.bytes[device] != 0) {
      const auto source_offset = device == 0 ? 0 : destination_spans.bytes[0];
      copy_bytes_kernel(
          device,
          destination_spans.pointers[device],
          static_cast<std::uint8_t*>(
              materialized[device].storage().data_ptr().get()) + source_offset,
          destination_spans.bytes[device]);
    }
  }
  synchronize_logical_streams();
  return destination;
}

at::Tensor& addcmul_inplace(
    at::Tensor& self,
    const at::Tensor& tensor1,
    const at::Tensor& tensor2,
    const at::Scalar& value) {
  TORCH_CHECK(
      !value.isSymbolic() && !value.isComplex(),
      "KILO48 addcmul_ requires a real value");
  TORCH_CHECK(
      self.scalar_type() == tensor1.scalar_type() &&
          self.scalar_type() == tensor2.scalar_type(),
      "KILO48 addcmul_ requires identical dtypes");
  synchronize_logical_streams();
  auto self_replica = replicate_operand(self, "KILO48 addcmul_ self");
  auto first_replica = replicate_operand(tensor1, "KILO48 addcmul_ tensor1");
  auto second_replica = replicate_operand(tensor2, "KILO48 addcmul_ tensor2");
  synchronize_logical_streams();

  const auto& runtime = runtime_state();
  for (int device = 0; device < 2; ++device) {
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    physical_operand(self_replica, self, device)
        .addcmul_(
            physical_operand(first_replica, tensor1, device),
            physical_operand(second_replica, tensor2, device),
            value);
  }

  const auto destination = self_replica.contiguous
      ? g_allocator->owner_spans_for_range(self.data_ptr(), self.nbytes())
      : g_allocator->full_owner_spans(
            self.storage().data_ptr().get(), self.storage().nbytes());
  for (int device = 0; device < 2; ++device) {
    if (destination.bytes[device] == 0) {
      continue;
    }
    const auto source_offset = device == 0 ? 0 : destination.bytes[0];
    copy_owner_local(
        device,
        destination.pointers[device],
        static_cast<std::uint8_t*>(self_replica.spans.pointers[device]) +
            source_offset,
        destination.bytes[device]);
  }
  return self;
}

at::Tensor unary_kernel_tensor(
    const at::Tensor& self,
    int operation,
    const char* name) {
  const auto spans = checked_owner_spans(self, name);
  auto output = empty_memory_format(
      self.sizes(),
      self.scalar_type(),
      c10::Layout::Strided,
      self.device(),
      false,
      c10::MemoryFormat::Contiguous);
  const auto output_spans = checked_owner_spans(output, name);
  TORCH_INTERNAL_ASSERT(spans.bytes == output_spans.bytes);

  const auto& runtime = runtime_state();
  PhysicalDeviceGuard physical_guard;
  for (int device = 0; device < 2; ++device) {
    if (spans.bytes[device] == 0) {
      continue;
    }
    KILO48_HIP_CHECK(hipSetDevice(device));
    KILO48_HIP_CHECK(kilo48_unary_async(
        output_spans.pointers[device],
        spans.pointers[device],
        spans.bytes[device] /
            static_cast<std::size_t>(self.element_size()),
        kernel_dtype(self.scalar_type()),
        operation,
        runtime.streams[device]));
  }
  return output;
}

at::Tensor exp_tensor(const at::Tensor& self) {
  return unary_kernel_tensor(self, KILO48_UNARY_EXP, "KILO48 exp tensor");
}

at::Tensor sin_tensor(const at::Tensor& self) {
  return unary_kernel_tensor(self, KILO48_UNARY_SIN, "KILO48 sin tensor");
}

at::Tensor cos_tensor(const at::Tensor& self) {
  return unary_kernel_tensor(self, KILO48_UNARY_COS, "KILO48 cos tensor");
}

at::Tensor silu_tensor(const at::Tensor& self) {
  return unary_kernel_tensor(self, KILO48_UNARY_SILU, "KILO48 silu tensor");
}

at::Tensor gelu_tensor(
    const at::Tensor& self,
    c10::string_view approximate) {
  TORCH_CHECK(
      approximate == "none" || approximate == "tanh",
      "KILO48 gelu approximate must be 'none' or 'tanh'");
  const auto spans = checked_owner_spans(self, "KILO48 gelu tensor");
  auto output = empty_memory_format(
      self.sizes(),
      self.scalar_type(),
      c10::Layout::Strided,
      self.device(),
      false,
      c10::MemoryFormat::Contiguous);
  const auto output_spans = checked_owner_spans(
      output, "KILO48 gelu output tensor");
  TORCH_INTERNAL_ASSERT(spans.bytes == output_spans.bytes);

  const auto& runtime = runtime_state();
  PhysicalDeviceGuard physical_guard;
  for (int device = 0; device < 2; ++device) {
    if (spans.bytes[device] == 0) {
      continue;
    }
    KILO48_HIP_CHECK(hipSetDevice(device));
    KILO48_HIP_CHECK(kilo48_gelu_async(
        output_spans.pointers[device],
        spans.pointers[device],
        spans.bytes[device] /
            static_cast<std::size_t>(self.element_size()),
        kernel_dtype(self.scalar_type()),
        approximate == "tanh",
        runtime.streams[device]));
  }
  return output;
}

at::Tensor rms_norm_tensor(
    const at::Tensor& input,
    c10::SymIntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    std::optional<double> eps) {
  const auto input_spans = checked_owner_spans(input, "KILO48 RMSNorm input");
  const auto concrete_shape = C10_AS_INTARRAYREF_SLOW(normalized_shape);
  TORCH_CHECK(
      concrete_shape.size() == 1,
      "KILO48 RMSNorm supports exactly one normalized dimension");
  const auto features = concrete_shape[0];
  TORCH_CHECK(
      input.dim() >= 1 && features > 0 && input.size(-1) == features,
      "KILO48 RMSNorm normalized dimension must equal the input's last dimension");
  const auto row_bytes = checked_matrix_bytes(
      1, features, input.scalar_type(), "KILO48 RMSNorm row");
  for (int device = 0; device < 2; ++device) {
    TORCH_CHECK(
        input_spans.bytes[device] % row_bytes == 0,
        "KILO48 RMSNorm owner boundary splits a normalized row");
  }

  auto output = empty_memory_format(
      input.sizes(),
      input.scalar_type(),
      c10::Layout::Strided,
      input.device(),
      false,
      c10::MemoryFormat::Contiguous);
  const auto output_spans = checked_owner_spans(output, "KILO48 RMSNorm output");
  TORCH_INTERNAL_ASSERT(output_spans.bytes == input_spans.bytes);

  at::Tensor weight_replica;
  OwnerSpans weight_replica_spans{};
  std::size_t weight_bytes = 0;
  if (weight.has_value()) {
    TORCH_CHECK(weight->defined(), "KILO48 RMSNorm weight must be defined or None");
    const auto weight_spans = checked_owner_spans(
        *weight, "KILO48 RMSNorm weight");
    TORCH_CHECK(
        weight->scalar_type() == input.scalar_type(),
        "KILO48 RMSNorm input and weight must have identical dtypes");
    TORCH_CHECK(
        weight->dim() == 1 && weight->size(0) == features,
        "KILO48 RMSNorm weight must match the normalized dimension");
    weight_bytes = weight->nbytes();
    weight_replica = paired_scratch(
        weight_bytes,
        input.scalar_type(),
        input.device(),
        "KILO48 RMSNorm weight replica");
    weight_replica_spans = checked_owner_spans(
        weight_replica, "KILO48 RMSNorm weight replica");
    synchronize_logical_streams();
    replicate_owner_spans(weight_spans, weight_replica_spans);
    synchronize_logical_streams();
  }

  const auto& runtime = runtime_state();
  for (int device = 0; device < 2; ++device) {
    if (input_spans.bytes[device] == 0) {
      continue;
    }
    const auto local_rows = static_cast<std::int64_t>(
        input_spans.bytes[device] / row_bytes);
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical_input = physical_matrix(
        input_spans.pointers[device],
        local_rows,
        features,
        input.scalar_type(),
        device);
    std::optional<at::Tensor> physical_weight;
    if (weight.has_value()) {
      physical_weight = physical_owner_view(
          weight_replica_spans.pointers[device],
          weight_bytes,
          input.scalar_type(),
          device).view({features});
    }
    auto normalized = at::rms_norm(
        physical_input, {features}, physical_weight, eps);
    copy_bytes_kernel(
        device,
        output_spans.pointers[device],
        normalized.data_ptr(),
        output_spans.bytes[device]);
  }
  return output;
}

at::Tensor layer_norm_tensor(
    const at::Tensor& input,
    c10::SymIntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    double eps,
    bool cudnn_enable) {
  const auto input_spans = checked_owner_spans(
      input, "KILO48 LayerNorm input");
  const auto concrete_shape = C10_AS_INTARRAYREF_SLOW(normalized_shape);
  TORCH_CHECK(
      concrete_shape.size() == 1,
      "KILO48 LayerNorm supports exactly one normalized dimension");
  const auto features = concrete_shape[0];
  TORCH_CHECK(
      input.dim() >= 1 && features > 0 && input.size(-1) == features,
      "KILO48 LayerNorm normalized dimension must equal the input's last dimension");
  const auto row_bytes = checked_matrix_bytes(
      1, features, input.scalar_type(), "KILO48 LayerNorm row");
  for (int device = 0; device < 2; ++device) {
    TORCH_CHECK(
        input_spans.bytes[device] % row_bytes == 0,
        "KILO48 LayerNorm owner boundary splits a normalized row");
  }

  auto output = empty_memory_format(
      input.sizes(),
      input.scalar_type(),
      c10::Layout::Strided,
      input.device(),
      false,
      c10::MemoryFormat::Contiguous);
  const auto output_spans = checked_owner_spans(
      output, "KILO48 LayerNorm output");
  TORCH_INTERNAL_ASSERT(output_spans.bytes == input_spans.bytes);

  std::optional<ReplicatedOperand> weight_replica;
  std::optional<ReplicatedOperand> bias_replica;
  for (const auto& affine : {weight, bias}) {
    if (affine.has_value() && affine->defined()) {
      TORCH_CHECK(
          affine->scalar_type() == input.scalar_type(),
          "KILO48 LayerNorm input and affine tensors must have identical dtypes");
      TORCH_CHECK(
          affine->dim() == 1 && affine->size(0) == features,
          "KILO48 LayerNorm affine tensors must match the normalized dimension");
    }
  }
  synchronize_logical_streams();
  if (weight.has_value() && weight->defined()) {
    weight_replica.emplace(replicate_operand(
        *weight, "KILO48 LayerNorm weight"));
  }
  if (bias.has_value() && bias->defined()) {
    bias_replica.emplace(replicate_operand(
        *bias, "KILO48 LayerNorm bias"));
  }
  synchronize_logical_streams();

  const auto& runtime = runtime_state();
  for (int device = 0; device < 2; ++device) {
    if (input_spans.bytes[device] == 0) {
      continue;
    }
    const auto local_rows = static_cast<std::int64_t>(
        input_spans.bytes[device] / row_bytes);
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical_input = physical_matrix(
        input_spans.pointers[device],
        local_rows,
        features,
        input.scalar_type(),
        device);
    std::optional<at::Tensor> physical_weight;
    std::optional<at::Tensor> physical_bias;
    if (weight_replica.has_value()) {
      physical_weight = physical_operand(
          *weight_replica, *weight, device);
    }
    if (bias_replica.has_value()) {
      physical_bias = physical_operand(
          *bias_replica, *bias, device);
    }
    auto normalized = at::layer_norm(
        physical_input,
        {features},
        physical_weight,
        physical_bias,
        eps,
        cudnn_enable);
    copy_bytes_kernel(
        device,
        output_spans.pointers[device],
        normalized.data_ptr(),
        output_spans.bytes[device]);
  }
  return output;
}

struct AttentionView {
  OwnerSpans spans;
  std::int64_t sequence{};
  std::int64_t heads{};
  std::int64_t head_dim{};
  std::size_t bytes{};
};

AttentionView checked_attention_view(
    const at::Tensor& tensor,
    const char* name) {
  check_device(tensor.device());
  TORCH_CHECK(
      tensor.scalar_type() == at::kHalf || tensor.scalar_type() == at::kBFloat16,
      name,
      " must have float16 or bfloat16 dtype");
  TORCH_CHECK(
      tensor.layout() == c10::Layout::Strided && tensor.dim() == 4,
      name,
      " must be a four-dimensional strided tensor");
  TORCH_CHECK(
      tensor.size(0) == 1 && tensor.size(1) > 0 &&
          tensor.size(2) > 0 && tensor.size(3) > 0,
      name,
      " currently requires batch=1 and non-empty dimensions");
  const auto heads = tensor.size(1);
  const auto sequence = tensor.size(2);
  const auto head_dim = tensor.size(3);
  TORCH_CHECK(
      tensor.stride(3) == 1 && tensor.stride(1) == head_dim &&
          tensor.stride(2) == heads * head_dim,
      name,
      " must have sequence-major BTHD backing strides");
  TORCH_CHECK(!tensor.is_conj() && !tensor.is_neg(), name, " has unsupported value bits");
  check_inference_only(tensor, name);
  validate_kilo_storage(tensor);
  const auto bytes = tensor.nbytes();
  return {
      g_allocator->owner_spans_for_range(tensor.data_ptr(), bytes),
      sequence,
      heads,
      head_dim,
      bytes};
}

at::Tensor scaled_dot_product_attention_tensor(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const std::optional<at::Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa) {
  TORCH_CHECK(dropout_p == 0.0, "KILO48 SDPA does not support dropout");
  TORCH_CHECK(!is_causal, "KILO48 SDPA does not yet support causal attention");
  TORCH_CHECK(!enable_gqa, "KILO48 SDPA does not support grouped-query attention");
  const auto query_view = checked_attention_view(query, "KILO48 SDPA query");
  const auto key_view = checked_attention_view(key, "KILO48 SDPA key");
  const auto value_view = checked_attention_view(value, "KILO48 SDPA value");
  TORCH_CHECK(
      query.scalar_type() == key.scalar_type() &&
          query.scalar_type() == value.scalar_type(),
      "KILO48 SDPA query, key, and value must have identical dtypes");
  TORCH_CHECK(
      query_view.heads == key_view.heads &&
          query_view.heads == value_view.heads &&
          query_view.head_dim == key_view.head_dim &&
          query_view.head_dim == value_view.head_dim &&
          key_view.sequence == value_view.sequence,
      "KILO48 SDPA query, key, and value dimensions are incompatible");
  TORCH_CHECK(
      query_view.head_dim == 64 || query_view.head_dim == 128,
      "KILO48 SDPA supports LTX head dimensions 64 and 128");

  OwnerSpans mask_spans{};
  std::int64_t mask_queries = 0;
  std::size_t mask_bytes = 0;
  if (attn_mask.has_value()) {
    const auto& mask = *attn_mask;
    TORCH_CHECK(mask.defined(), "KILO48 SDPA mask must be defined or None");
    check_device(mask.device());
    TORCH_CHECK(
        mask.scalar_type() == query.scalar_type(),
        "KILO48 SDPA supports only additive masks matching query dtype");
    TORCH_CHECK(
        mask.layout() == c10::Layout::Strided && mask.dim() == 4 &&
            mask.size(0) == 1 && mask.size(1) == 1 &&
            mask.size(3) == key_view.sequence &&
            (mask.size(2) == 1 || mask.size(2) == query_view.sequence),
        "KILO48 SDPA mask must have shape [1,1,1,K] or [1,1,Q,K]");
    TORCH_CHECK(
        mask.stride(3) == 1 && mask.stride(2) == key_view.sequence,
        "KILO48 SDPA mask must have contiguous query/key rows");
    check_inference_only(mask, "KILO48 SDPA mask");
    validate_kilo_storage(mask);
    mask_queries = mask.size(2);
    mask_bytes = mask.nbytes();
    mask_spans = g_allocator->owner_spans_for_range(mask.data_ptr(), mask_bytes);
  }

  const auto dtype = query.scalar_type();
  auto query_replica = paired_scratch(
      query_view.bytes, dtype, query.device(), "KILO48 SDPA query replica");
  auto key_replica = paired_scratch(
      key_view.bytes, dtype, query.device(), "KILO48 SDPA key replica");
  auto value_replica = paired_scratch(
      value_view.bytes, dtype, query.device(), "KILO48 SDPA value replica");
  const auto query_replica_spans = checked_owner_spans(
      query_replica, "KILO48 SDPA query replica");
  const auto key_replica_spans = checked_owner_spans(
      key_replica, "KILO48 SDPA key replica");
  const auto value_replica_spans = checked_owner_spans(
      value_replica, "KILO48 SDPA value replica");
  at::Tensor mask_replica;
  OwnerSpans mask_replica_spans{};
  if (attn_mask.has_value()) {
    mask_replica = paired_scratch(
        mask_bytes, dtype, query.device(), "KILO48 SDPA mask replica");
    mask_replica_spans = checked_owner_spans(
        mask_replica, "KILO48 SDPA mask replica");
  }

  synchronize_logical_streams();
  replicate_owner_spans(query_view.spans, query_replica_spans);
  replicate_owner_spans(key_view.spans, key_replica_spans);
  replicate_owner_spans(value_view.spans, value_replica_spans);
  if (attn_mask.has_value()) {
    replicate_owner_spans(mask_spans, mask_replica_spans);
  }
  synchronize_logical_streams();

  auto output_backing = empty_memory_format(
      {1, query_view.sequence, query_view.heads, query_view.head_dim},
      dtype,
      c10::Layout::Strided,
      query.device(),
      false,
      c10::MemoryFormat::Contiguous);
  const auto output_spans = checked_owner_spans(
      output_backing, "KILO48 SDPA output backing");
  const auto output_row_bytes = checked_matrix_bytes(
      1,
      query_view.heads * query_view.head_dim,
      dtype,
      "KILO48 SDPA output row");
  TORCH_CHECK(
      output_spans.bytes[0] % output_row_bytes == 0,
      "KILO48 SDPA output owner boundary splits a query row");
  const auto first_queries = static_cast<std::int64_t>(
      output_spans.bytes[0] / output_row_bytes);
  const std::array<std::int64_t, 2> local_queries{
      first_queries, query_view.sequence - first_queries};
  const std::array<std::int64_t, 2> query_offsets{0, first_queries};

  const auto& runtime = runtime_state();
  for (int device = 0; device < 2; ++device) {
    if (local_queries[device] == 0) {
      continue;
    }
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical_query = physical_matrix(
        query_replica_spans.pointers[device],
        query_view.sequence,
        query_view.heads * query_view.head_dim,
        dtype,
        device).view({1, query_view.sequence, query_view.heads, query_view.head_dim})
        .narrow(1, query_offsets[device], local_queries[device])
        .transpose(1, 2);
    auto physical_key = physical_matrix(
        key_replica_spans.pointers[device],
        key_view.sequence,
        key_view.heads * key_view.head_dim,
        dtype,
        device).view({1, key_view.sequence, key_view.heads, key_view.head_dim})
        .transpose(1, 2);
    auto physical_value = physical_matrix(
        value_replica_spans.pointers[device],
        value_view.sequence,
        value_view.heads * value_view.head_dim,
        dtype,
        device).view({1, value_view.sequence, value_view.heads, value_view.head_dim})
        .transpose(1, 2);
    std::optional<at::Tensor> physical_mask;
    if (attn_mask.has_value()) {
      physical_mask = physical_owner_view(
          mask_replica_spans.pointers[device], mask_bytes, dtype, device)
          .view({1, 1, mask_queries, key_view.sequence});
      if (mask_queries != 1) {
        physical_mask = physical_mask->narrow(
            2, query_offsets[device], local_queries[device]);
      }
    }
    const auto choice = at::_fused_sdp_choice(
        physical_query,
        physical_key,
        physical_value,
        physical_mask,
        dropout_p,
        false,
        scale,
        false);
    TORCH_CHECK(
        choice == 1 || choice == 2,
        "KILO48 SDPA refused a materializing math backend");
    auto physical_output = at::scaled_dot_product_attention(
        physical_query,
        physical_key,
        physical_value,
        physical_mask,
        dropout_p,
        false,
        scale,
        false).transpose(1, 2);
    TORCH_CHECK(
        physical_output.is_contiguous(),
        "KILO48 SDPA physical output is not sequence-major contiguous");
    copy_bytes_kernel(
        device,
        output_spans.pointers[device],
        physical_output.data_ptr(),
        output_spans.bytes[device]);
  }
  return output_backing.transpose(1, 2);
}

using LinearTimings = std::array<double, 3>;

at::Tensor linear_impl(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    LinearTimings* timings) {
  const auto input_spans = checked_dense_range(input, "KILO48 linear input");
  const auto weight_spans = checked_owner_spans(weight, "KILO48 linear weight");
  const auto dtype = input.scalar_type();
  TORCH_CHECK(
      weight.scalar_type() == dtype,
      "KILO48 linear requires input and weight to have identical dtypes; "
      "mixed-dtype promotion is not implemented");
  TORCH_CHECK(input.dim() >= 2, "KILO48 linear input must have at least 2 dimensions");
  TORCH_CHECK(weight.dim() == 2, "KILO48 linear weight must have 2 dimensions");

  const auto features = input.size(-1);
  const auto output_features = weight.size(0);
  TORCH_CHECK(
      features > 0 && output_features > 0,
      "KILO48 linear requires non-empty feature dimensions");
  TORCH_CHECK(
      weight.size(1) == features,
      "KILO48 linear input and weight feature dimensions do not match");
  TORCH_CHECK(
      input.numel() % features == 0,
      "KILO48 linear input shape is internally inconsistent");
  const auto tokens = input.numel() / features;
  TORCH_CHECK(tokens > 0, "KILO48 linear does not support an empty batch");
  // ponytail: reuse the M=2 GEMM path because rocBLAS keeps a separate M=1
  // code cache; add a custom matvec only if single-token throughput matters.
  const auto compute_tokens = std::max<std::int64_t>(tokens, 2);

  OwnerSpans bias_spans{};
  std::size_t bias_bytes = 0;
  if (bias.has_value()) {
    TORCH_CHECK(bias->defined(), "KILO48 linear bias must be defined or None");
    bias_spans = checked_owner_spans(*bias, "KILO48 linear bias");
    TORCH_CHECK(
        bias->scalar_type() == dtype,
        "KILO48 linear requires input, weight, and bias to have identical "
        "dtypes; mixed-dtype promotion is not implemented");
    TORCH_CHECK(
        bias->dim() == 1 && bias->size(0) == output_features,
        "KILO48 linear bias must have shape [out_features]");
    bias_bytes = bias->nbytes();
  }

  const auto weight_row_bytes = checked_matrix_bytes(
      1, features, dtype, "KILO48 linear weight row");
  TORCH_CHECK(
      weight_spans.bytes[0] % weight_row_bytes == 0,
      "KILO48 linear weight owner boundary splits an output-feature row");
  const auto first_output_features = static_cast<std::int64_t>(
      weight_spans.bytes[0] / weight_row_bytes);
  TORCH_CHECK(
      first_output_features > 0 && first_output_features < output_features,
      "KILO48 linear weight must contain complete rows on both physical GPUs");
  const auto second_output_features = output_features - first_output_features;
  TORCH_CHECK(
      weight_spans.bytes[1] == checked_matrix_bytes(
          second_output_features,
          features,
          dtype,
          "KILO48 linear second weight shard"),
      "KILO48 linear weight owner spans do not cover complete rows");

  std::vector<std::int64_t> output_sizes(
      input.sizes().begin(), input.sizes().end());
  output_sizes.back() = output_features;
  auto output = empty_memory_format(
      output_sizes,
      dtype,
      c10::Layout::Strided,
      input.device(),
      false,
      c10::MemoryFormat::Contiguous);
  const auto output_spans = checked_owner_spans(output, "KILO48 linear output");
  const auto output_row_bytes = checked_matrix_bytes(
      1, output_features, dtype, "KILO48 linear output row");
  const auto element_bytes = static_cast<std::size_t>(c10::elementSize(dtype));
  TORCH_INTERNAL_ASSERT(output_spans.bytes[0] % element_bytes == 0);
  const auto first_tokens = static_cast<std::int64_t>(
      output_spans.bytes[0] / output_row_bytes);
  const auto split_features = static_cast<std::int64_t>(
      output_spans.bytes[0] % output_row_bytes / element_bytes);
  const auto has_split_token = split_features != 0;
  const auto second_token_offset = first_tokens + (has_split_token ? 1 : 0);
  TORCH_INTERNAL_ASSERT(second_token_offset <= tokens);
  const auto second_tokens = tokens - second_token_offset;
  const auto split_suffix_bytes = has_split_token
      ? checked_matrix_bytes(
            1,
            output_features - split_features,
            dtype,
            "KILO48 linear split output suffix")
      : 0;
  TORCH_CHECK(
      output_spans.bytes[1] == checked_byte_sum(
          checked_matrix_bytes(
              second_tokens,
              output_features,
              dtype,
              "KILO48 linear second output shard"),
          split_suffix_bytes,
          "KILO48 linear second output span"),
      "KILO48 linear output owner spans do not cover its split row");

  const auto input_bytes = input.nbytes();
  const auto compute_input_bytes = checked_matrix_bytes(
      compute_tokens, features, dtype, "KILO48 linear compute input");
  TORCH_INTERNAL_ASSERT(
      checked_byte_sum(
          input_spans.bytes[0],
          input_spans.bytes[1],
          "KILO48 linear input spans") == input_bytes);
  if (bias.has_value()) {
    TORCH_INTERNAL_ASSERT(
        checked_byte_sum(
            bias_spans.bytes[0],
            bias_spans.bytes[1],
            "KILO48 linear bias spans") == bias_bytes);
  }

  const auto replica_payload = checked_byte_sum(
      compute_input_bytes, bias_bytes, "KILO48 linear replica");
  auto replica = paired_scratch(
      replica_payload, dtype, input.device(), "KILO48 linear replica");
  const auto replica_spans = checked_owner_spans(
      replica, "KILO48 linear replica");

  const std::array<std::int64_t, 2> shard_features{
      first_output_features, second_output_features};
  const auto first_partial_bytes = checked_matrix_bytes(
      compute_tokens,
      first_output_features,
      dtype,
      "KILO48 linear first partial");
  const auto second_partial_bytes = checked_matrix_bytes(
      compute_tokens,
      second_output_features,
      dtype,
      "KILO48 linear second partial");
  const auto receive_first_bytes = checked_matrix_bytes(
      first_tokens,
      second_output_features,
      dtype,
      "KILO48 linear first receive buffer");
  const auto receive_second_bytes = checked_matrix_bytes(
      second_tokens,
      first_output_features,
      dtype,
      "KILO48 linear second receive buffer");
  const std::array<std::size_t, 2> partial_bytes{
      first_partial_bytes, second_partial_bytes};
  const std::array<std::size_t, 2> work_payloads{
      checked_byte_sum(
          first_partial_bytes,
          receive_first_bytes,
          "KILO48 linear first work buffer"),
      checked_byte_sum(
          second_partial_bytes,
          receive_second_bytes,
          "KILO48 linear second work buffer")};
  auto work = paired_scratch(
      std::max(work_payloads[0], work_payloads[1]),
      dtype,
      input.device(),
      "KILO48 linear work buffer");
  const auto work_spans = checked_owner_spans(
      work, "KILO48 linear work buffer");
  TORCH_INTERNAL_ASSERT(work_spans.bytes[0] >= work_payloads[0]);
  TORCH_INTERNAL_ASSERT(work_spans.bytes[1] >= work_payloads[1]);

  std::optional<Kilo48Event> starts;
  std::optional<Kilo48Event> ends;
  if (timings != nullptr) {
    starts.emplace();
    ends.emplace();
    starts->timing = true;
    ends->timing = true;
    PhysicalDeviceGuard physical_guard;
    for (int device = 0; device < 2; ++device) {
      KILO48_HIP_CHECK(hipSetDevice(device));
      KILO48_HIP_CHECK(hipEventCreateWithFlags(
          &starts->events[device], hipEventDefault));
      KILO48_HIP_CHECK(hipEventCreateWithFlags(
          &ends->events[device], hipEventDefault));
    }
  }

  synchronize_logical_streams();
  replicate_owner_spans(input_spans, replica_spans);
  if (compute_input_bytes != input_bytes) {
    for (int device = 0; device < 2; ++device) {
      const auto stream = c10::cuda::getStreamFromExternal(
          runtime_state().streams[device],
          static_cast<c10::DeviceIndex>(device));
      const c10::cuda::CUDAStreamGuard stream_guard(stream);
      auto padding = physical_owner_view(
          static_cast<std::uint8_t*>(replica_spans.pointers[device]) +
              input_bytes,
          compute_input_bytes - input_bytes,
          dtype,
          device);
      at::fill_(padding, at::Scalar(0));
    }
  }
  if (bias.has_value()) {
    replicate_owner_spans(bias_spans, replica_spans, compute_input_bytes);
  }

  const auto& runtime = runtime_state();
  const auto launch_mm = [&](int device) {
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical_input = physical_matrix(
        replica_spans.pointers[device],
        compute_tokens,
        features,
        dtype,
        device);
    auto physical_weight = physical_matrix(
        weight_spans.pointers[device],
        shard_features[device],
        features,
        dtype,
        device);
    auto physical_partial = physical_matrix(
        work_spans.pointers[device],
        compute_tokens,
        shard_features[device],
        dtype,
        device);
    at::mm_out(
        physical_partial,
        physical_input,
        physical_weight.transpose(0, 1));
  };

  std::chrono::steady_clock::time_point wall_start;
  if (timings == nullptr) {
    for (int device = 0; device < 2; ++device) {
      launch_mm(device);
    }
  } else {
    // Probe-only barrier: exclude the preceding all-gather from GEMM wall time.
    synchronize_logical_streams();
    wall_start = std::chrono::steady_clock::now();
    PhysicalDeviceGuard physical_guard;
    for (int device = 0; device < 2; ++device) {
      KILO48_HIP_CHECK(hipSetDevice(device));
      KILO48_HIP_CHECK(hipEventRecord(
          starts->events[device], runtime.streams[device]));
      launch_mm(device);
      KILO48_HIP_CHECK(hipSetDevice(device));
      KILO48_HIP_CHECK(hipEventRecord(
          ends->events[device], runtime.streams[device]));
    }
  }

  synchronize_logical_streams();
  if (timings != nullptr) {
    const auto wall_end = std::chrono::steady_clock::now();
    std::array<float, 2> elapsed_ms{};
    PhysicalDeviceGuard physical_guard;
    for (int device = 0; device < 2; ++device) {
      KILO48_HIP_CHECK(hipSetDevice(device));
      KILO48_HIP_CHECK(hipEventElapsedTime(
          &elapsed_ms[device],
          starts->events[device],
          ends->events[device]));
    }
    *timings = {
        static_cast<double>(elapsed_ms[0]),
        static_cast<double>(elapsed_ms[1]),
        std::chrono::duration<double, std::milli>(wall_end - wall_start).count()};
  }
  const auto second_source_offset = checked_matrix_bytes(
      second_token_offset,
      first_output_features,
      dtype,
      "KILO48 linear second transfer offset");
  copy_owner_peer_duplex(
      static_cast<std::uint8_t*>(work_spans.pointers[0]) + partial_bytes[0],
      work_spans.pointers[1],
      receive_first_bytes,
      static_cast<std::uint8_t*>(work_spans.pointers[1]) + partial_bytes[1],
      static_cast<std::uint8_t*>(work_spans.pointers[0]) +
          second_source_offset,
      receive_second_bytes);
  if (first_tokens != 0) {
    const auto stream = c10::cuda::getStreamFromExternal(runtime.streams[0], 0);
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical_output = physical_matrix(
        output_spans.pointers[0], first_tokens, output_features, dtype, 0);
    auto local_partial = physical_matrix(
        work_spans.pointers[0],
        compute_tokens,
        first_output_features,
        dtype,
        0);
    auto local_source = local_partial.narrow(0, 0, first_tokens);
    auto local_destination = physical_output.narrow(
        1, 0, first_output_features);
    local_destination.copy_(local_source);
    auto remote_source = physical_matrix(
        static_cast<std::uint8_t*>(work_spans.pointers[0]) +
            partial_bytes[0],
        first_tokens,
        second_output_features,
        dtype,
        0);
    auto remote_destination = physical_output.narrow(
        1, first_output_features, second_output_features);
    remote_destination.copy_(remote_source);
    if (bias.has_value()) {
      auto physical_bias = physical_owner_view(
          static_cast<std::uint8_t*>(replica_spans.pointers[0]) +
              compute_input_bytes,
          bias_bytes,
          dtype,
          0);
      physical_output.add_(physical_bias);
    }
  }

  if (second_tokens != 0) {
    const auto stream = c10::cuda::getStreamFromExternal(runtime.streams[1], 1);
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical_output = physical_matrix(
        static_cast<std::uint8_t*>(output_spans.pointers[1]) +
            split_suffix_bytes,
        second_tokens,
        output_features,
        dtype,
        1);
    auto remote_source = physical_matrix(
        static_cast<std::uint8_t*>(work_spans.pointers[1]) +
            partial_bytes[1],
        second_tokens,
        first_output_features,
        dtype,
        1);
    auto remote_destination = physical_output.narrow(
        1, 0, first_output_features);
    remote_destination.copy_(remote_source);
    auto local_partial = physical_matrix(
        work_spans.pointers[1],
        compute_tokens,
        second_output_features,
        dtype,
        1);
    auto local_source = local_partial.narrow(
        0, second_token_offset, second_tokens);
    auto local_destination = physical_output.narrow(
        1, first_output_features, second_output_features);
    local_destination.copy_(local_source);
    if (bias.has_value()) {
      auto physical_bias = physical_owner_view(
          static_cast<std::uint8_t*>(replica_spans.pointers[1]) +
              compute_input_bytes,
          bias_bytes,
          dtype,
          1);
      physical_output.add_(physical_bias);
    }
  }

  if (has_split_token) {
    const auto split_row = first_tokens;
    const std::array<std::int64_t, 3> feature_boundaries{
        0, first_output_features, output_features};
    const std::array<std::int64_t, 2> destination_begins{
        0, split_features};
    const std::array<std::int64_t, 2> destination_ends{
        split_features, output_features};
    const std::array<void*, 2> destinations{
        static_cast<std::uint8_t*>(output_spans.pointers[0]) +
            checked_matrix_bytes(
                first_tokens,
                output_features,
                dtype,
                "KILO48 linear split row offset"),
        output_spans.pointers[1]};
    for (int destination_device = 0; destination_device < 2;
         ++destination_device) {
      const auto destination_begin = destination_begins[destination_device];
      const auto destination_end = destination_ends[destination_device];
      for (int source_device = 0; source_device < 2; ++source_device) {
        const auto copy_begin = std::max(
            destination_begin, feature_boundaries[source_device]);
        const auto copy_end = std::min(
            destination_end, feature_boundaries[source_device + 1]);
        if (copy_begin >= copy_end) {
          continue;
        }
        const auto bytes = checked_matrix_bytes(
            1,
            copy_end - copy_begin,
            dtype,
            "KILO48 linear split row segment");
        auto* destination = static_cast<std::uint8_t*>(
            destinations[destination_device]) + checked_matrix_bytes(
                1,
                copy_begin - destination_begin,
                dtype,
                "KILO48 linear split destination offset");
        auto* source = static_cast<std::uint8_t*>(
            work_spans.pointers[source_device]) + checked_matrix_bytes(
                split_row,
                shard_features[source_device],
                dtype,
                "KILO48 linear split source row offset") +
            checked_matrix_bytes(
                1,
                copy_begin - feature_boundaries[source_device],
                dtype,
                "KILO48 linear split source column offset");
        if (destination_device == source_device) {
          copy_owner_local(destination_device, destination, source, bytes);
        } else {
          copy_owner_peer(
              destination_device,
              destination,
              source_device,
              source,
              bytes);
        }
      }
      if (bias.has_value()) {
        const auto bytes = checked_matrix_bytes(
            1,
            destination_end - destination_begin,
            dtype,
            "KILO48 linear split bias segment");
        const auto stream = c10::cuda::getStreamFromExternal(
            runtime.streams[destination_device], destination_device);
        const c10::cuda::CUDAStreamGuard stream_guard(stream);
        auto physical_output = physical_owner_view(
            destinations[destination_device], bytes, dtype, destination_device);
        auto physical_bias = physical_owner_view(
            static_cast<std::uint8_t*>(
                replica_spans.pointers[destination_device]) +
                compute_input_bytes +
                checked_matrix_bytes(
                    1,
                    destination_begin,
                    dtype,
                    "KILO48 linear split bias offset"),
            bytes,
            dtype,
            destination_device);
        physical_output.add_(physical_bias);
      }
    }
  }

  // Scratch destruction synchronizes both physical streams before VMM unmap.
  return output;
}

at::Tensor linear(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias) {
  return linear_impl(input, weight, bias, nullptr);
}

at::Tensor sum_global_f32(
    const at::Tensor& self,
    std::optional<c10::ScalarType> dtype) {
  TORCH_CHECK(
      !dtype.has_value() || *dtype == at::kFloat,
      "KILO48 sum supports only dtype=None or float32");
  const auto spans = checked_f32_spans(self, "KILO48 sum tensor");
  auto output = empty_memory_format(
      c10::IntArrayRef{},
      at::kFloat,
      c10::Layout::Strided,
      self.device(),
      false,
      c10::MemoryFormat::Contiguous);
  const auto output_spans = checked_f32_spans(output, "KILO48 sum output tensor");
  TORCH_INTERNAL_ASSERT(output_spans.bytes[0] == sizeof(float));
  TORCH_INTERNAL_ASSERT(output_spans.bytes[1] == 0);
  if (self.numel() == 0) {
    fill_scalar(output, at::Scalar(0.0f));
    return output;
  }

  const auto& runtime = runtime_state();
  const auto sum_owner = [&](int device, void* result) {
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto physical_input = physical_f32_view(
        spans.pointers[device], spans.bytes[device], device);
    auto physical_result = physical_f32_scalar(result, device);
    at::sum_out(
        physical_result,
        physical_input,
        std::optional<at::ScalarType>{at::kFloat});
  };

  TORCH_INTERNAL_ASSERT(spans.bytes[0] != 0);
  if (spans.bytes[1] == 0) {
    sum_owner(0, output_spans.pointers[0]);
    return output;
  }

  TORCH_INTERNAL_ASSERT(runtime.granularity % sizeof(float) == 0);
  const auto scratch_elements = runtime.granularity / sizeof(float) + 1;
  TORCH_INTERNAL_ASSERT(
      scratch_elements <=
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()));
  auto scratch = empty_memory_format(
      {static_cast<std::int64_t>(scratch_elements)},
      at::kFloat,
      c10::Layout::Strided,
      self.device(),
      false,
      c10::MemoryFormat::Contiguous);
  const auto scratch_spans = checked_f32_spans(scratch, "KILO48 sum scratch tensor");
  TORCH_INTERNAL_ASSERT(scratch_spans.bytes[0] >= sizeof(float));
  TORCH_INTERNAL_ASSERT(scratch_spans.bytes[1] >= sizeof(float));

  sum_owner(0, scratch_spans.pointers[0]);
  sum_owner(1, scratch_spans.pointers[1]);
  {
    PhysicalDeviceGuard physical_guard;
    KILO48_HIP_CHECK(hipSetDevice(1));
    // ponytail: a host-side wait carries no tensor payload; replace it with a
    // cross-device event only if this scalar gate becomes throughput-sensitive.
    KILO48_HIP_CHECK(hipStreamSynchronize(runtime.streams[1]));
    KILO48_HIP_CHECK(hipSetDevice(0));
    KILO48_HIP_CHECK(hipMemcpyPeerAsync(
        output_spans.pointers[0],
        0,
        scratch_spans.pointers[1],
        1,
        sizeof(float),
        runtime.streams[0]));
  }
  {
    const auto stream = c10::cuda::getStreamFromExternal(runtime.streams[0], 0);
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    auto local_partial = physical_f32_scalar(scratch_spans.pointers[0], 0);
    auto physical_output = physical_f32_scalar(output_spans.pointers[0], 0);
    at::add_out(physical_output, local_partial, physical_output);
  }
  // Destroying scratch synchronizes both KILO48 streams before unmapping it.
  return output;
}

void record_stream(at::Tensor& tensor, at::Stream stream) {
  check_device(tensor.device());
  check_logical_stream(stream);
  g_allocator->recordStream(tensor.storage().data_ptr(), stream);
}

std::vector<double> linear_overlap_probe(
    const at::Tensor& input,
    const at::Tensor& weight) {
  LinearTimings timings{};
  const std::optional<at::Tensor> no_bias;
  auto output = linear_impl(input, weight, no_bias, &timings);
  TORCH_INTERNAL_ASSERT(output.defined());
  return {timings[0], timings[1], timings[2]};
}

std::vector<double> overlap_probe(at::Tensor& tensor, std::int64_t first_device) {
  TORCH_CHECK(
      first_device == 0 || first_device == 1,
      "KILO48 overlap probe first_device must be 0 or 1");
  const auto spans = checked_f32_spans(tensor, "KILO48 overlap probe tensor");
  TORCH_CHECK(
      spans.bytes[0] != 0 && spans.bytes[0] == spans.bytes[1],
      "KILO48 overlap probe requires equal non-empty owner spans");
  const auto& runtime = runtime_state();
  TORCH_CHECK(runtime.ready, runtime.status);
  synchronize_logical_streams();

  Kilo48Event starts;
  Kilo48Event ends;
  starts.timing = true;
  ends.timing = true;
  PhysicalDeviceGuard physical_guard;
  for (int device = 0; device < 2; ++device) {
    KILO48_HIP_CHECK(hipSetDevice(device));
    KILO48_HIP_CHECK(
        hipEventCreateWithFlags(&starts.events[device], hipEventDefault));
    KILO48_HIP_CHECK(
        hipEventCreateWithFlags(&ends.events[device], hipEventDefault));
  }

  const std::array<int, 2> order{
      static_cast<int>(first_device), 1 - static_cast<int>(first_device)};
  const auto wall_start = std::chrono::steady_clock::now();
  for (const int device : order) {
    KILO48_HIP_CHECK(hipSetDevice(device));
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    KILO48_HIP_CHECK(
        hipEventRecord(starts.events[device], runtime.streams[device]));
    auto physical = physical_f32_view(
        spans.pointers[device], spans.bytes[device], device);
    at::fill_(physical, at::Scalar(static_cast<float>(device + 1)));
    KILO48_HIP_CHECK(
        hipEventRecord(ends.events[device], runtime.streams[device]));
  }
  for (int device = 0; device < 2; ++device) {
    KILO48_HIP_CHECK(hipSetDevice(device));
    KILO48_HIP_CHECK(hipEventSynchronize(ends.events[device]));
  }
  const auto wall_end = std::chrono::steady_clock::now();

  std::array<float, 2> elapsed_ms{};
  for (int device = 0; device < 2; ++device) {
    KILO48_HIP_CHECK(hipSetDevice(device));
    KILO48_HIP_CHECK(hipEventElapsedTime(
        &elapsed_ms[device], starts.events[device], ends.events[device]));
  }
  const auto wall_ms = std::chrono::duration<double, std::milli>(
      wall_end - wall_start).count();
  return {elapsed_ms[0], elapsed_ms[1], wall_ms};
}

void pointwise_or_fail_closed(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  const auto& schema = op.schema();
  const auto prefix = std::string("KILO48 operator ") + schema.name() +
      (schema.overload_name().empty()
           ? std::string()
           : std::string(".") + schema.overload_name());
  TORCH_CHECK_NOT_IMPLEMENTED(
      op.hasTag(at::Tag::pointwise),
      prefix,
      " is not implemented; CPU fallback is disabled");
  TORCH_CHECK_NOT_IMPLEMENTED(
      !schema.is_vararg() && !schema.is_varret() &&
          schema.returns().size() == 1 &&
          schema.returns()[0].type()->kind() == c10::TypeKind::TensorType,
      prefix,
      " has an unsupported pointwise schema");
  const auto argument_count = schema.arguments().size();
  TORCH_INTERNAL_ASSERT(stack->size() >= argument_count);
  const auto argument_begin = stack->size() - argument_count;
  torch::jit::Stack arguments(
      stack->begin() + static_cast<std::ptrdiff_t>(argument_begin),
      stack->end());

  std::optional<std::size_t> mutable_index;
  for (const auto index : c10::irange(schema.arguments().size())) {
    const auto* alias = schema.arguments()[index].alias_info();
    if (alias != nullptr && alias->isWrite()) {
      TORCH_CHECK_NOT_IMPLEMENTED(
          !mutable_index.has_value(),
          prefix,
          " mutates more than one tensor");
      mutable_index = index;
    }
  }
  if (mutable_index.has_value()) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        schema.may_alias(
            {c10::SchemaArgType::input, *mutable_index},
            {c10::SchemaArgType::output, 0}),
        prefix,
        " has an unsupported mutable return");
  } else {
    TORCH_CHECK_NOT_IMPLEMENTED(
        !schema.hasAnyAliasInfo(),
        prefix,
        " has unsupported functional aliasing");
  }
  std::vector<std::size_t> tensor_indices;
  std::vector<OwnerSpans> tensor_spans;
  at::Tensor prototype;
  for (const auto index : c10::irange(arguments.size())) {
    const auto& value = arguments[index];
    TORCH_CHECK_NOT_IMPLEMENTED(
        !value.isTensorList() && !value.isOptionalTensorList() &&
            !value.isList() && !value.isTuple() && !value.isGenericDict(),
        prefix,
        " does not support tensor containers");
    if (value.isTensor()) {
      const auto tensor = value.toTensor();
      TORCH_CHECK_NOT_IMPLEMENTED(
          tensor.numel() > 0 && !tensor.has_names(),
          prefix,
          " does not support empty or named tensors");
      const auto spans = checked_owner_spans(
          tensor, prefix + " tensor argument");
      if (!prototype.defined()) {
        prototype = tensor;
      } else {
        TORCH_CHECK_NOT_IMPLEMENTED(
            tensor.scalar_type() == prototype.scalar_type() &&
                tensor.sizes().equals(prototype.sizes()) &&
                spans.bytes == tensor_spans[0].bytes,
            prefix,
            " requires same-shape, same-dtype tensor arguments");
      }
      tensor_indices.push_back(index);
      tensor_spans.push_back(spans);
    } else if (value.isDevice()) {
      check_device(value.toDevice());
    }
  }
  TORCH_CHECK_NOT_IMPLEMENTED(
      prototype.defined(), prefix, " requires a KILO48 tensor argument");
  if (mutable_index.has_value()) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        arguments[*mutable_index].isTensor(),
        prefix,
        " mutable argument is not a tensor");
  }
  const auto mutable_result = mutable_index.has_value()
      ? arguments[*mutable_index].toTensor()
      : at::Tensor{};
  std::optional<std::size_t> mutable_tensor_number;
  if (mutable_index.has_value()) {
    for (const auto index : c10::irange(tensor_indices.size())) {
      if (tensor_indices[index] == *mutable_index) {
        mutable_tensor_number = index;
        break;
      }
    }
    TORCH_INTERNAL_ASSERT(mutable_tensor_number.has_value());
  }

  at::Tensor output;
  OwnerSpans output_spans{};
  if (!mutable_index.has_value()) {
    output = empty_memory_format(
        prototype.sizes(),
        prototype.scalar_type(),
        c10::Layout::Strided,
        prototype.device(),
        false,
        c10::MemoryFormat::Contiguous);
    output_spans = checked_owner_spans(output, prefix + " output");
    TORCH_INTERNAL_ASSERT(output_spans.bytes == tensor_spans[0].bytes);
  }

  synchronize_logical_streams();
  const auto& runtime = runtime_state();
  std::array<at::Tensor, 2> physical_outputs;
  for (int device = 0; device < 2; ++device) {
    if (tensor_spans[0].bytes[device] == 0) {
      continue;
    }
    auto local_stack = arguments;
    for (const auto tensor_number : c10::irange(tensor_indices.size())) {
      local_stack[tensor_indices[tensor_number]] = physical_owner_view(
          tensor_spans[tensor_number].pointers[device],
          tensor_spans[tensor_number].bytes[device],
          prototype.scalar_type(),
          device);
    }
    for (auto& value : local_stack) {
      if (value.isDevice()) {
        value = c10::Device(c10::DeviceType::CUDA, device);
      }
    }
    const auto stream = c10::cuda::getStreamFromExternal(
        runtime.streams[device], static_cast<c10::DeviceIndex>(device));
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    op.callBoxed(&local_stack);
    TORCH_CHECK_NOT_IMPLEMENTED(
        local_stack.size() == 1 && local_stack[0].isTensor(),
        prefix,
        " returned an unsupported value");
    physical_outputs[device] = local_stack[0].toTensor();
    TORCH_CHECK_NOT_IMPLEMENTED(
        physical_outputs[device].device() ==
                c10::Device(c10::DeviceType::CUDA, device) &&
            physical_outputs[device].scalar_type() == prototype.scalar_type() &&
            physical_outputs[device].is_contiguous() &&
            physical_outputs[device].nbytes() == tensor_spans[0].bytes[device],
        prefix,
        " changed pointwise shape, dtype, device, or layout");
    if (mutable_tensor_number.has_value()) {
      TORCH_CHECK_NOT_IMPLEMENTED(
          physical_outputs[device].data_ptr() ==
              tensor_spans[*mutable_tensor_number].pointers[device],
          prefix,
          " did not return its mutable tensor");
    }
    if (!mutable_index.has_value()) {
      copy_bytes_kernel(
          device,
          output_spans.pointers[device],
          physical_outputs[device].data_ptr(),
          output_spans.bytes[device]);
    }
  }
  synchronize_logical_streams();
  stack->erase(
      stack->begin() + static_cast<std::ptrdiff_t>(argument_begin),
      stack->end());
  stack->emplace_back(mutable_index.has_value() ? mutable_result : output);
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", empty_memory_format);
  m.impl("empty_strided", empty_strided);
  m.impl("as_strided", as_strided_view);
  m.impl("view", view_tensor);
  m.impl("_reshape_alias", reshape_alias);
  m.impl("fill_.Scalar", fill_scalar);
  m.impl("zero_", zero);
  m.impl("add.Tensor", add_tensor);
  m.impl("sub.Tensor", sub_tensor);
  m.impl("mul.Tensor", mul_tensor);
  m.impl("div.Tensor", div_tensor);
  m.impl("neg", neg_tensor);
  m.impl("sigmoid", sigmoid_tensor);
  m.impl("exp", exp_tensor);
  m.impl("sin", sin_tensor);
  m.impl("cos", cos_tensor);
  m.impl("silu", silu_tensor);
  m.impl("addcmul_", addcmul_inplace);
  m.impl("arange.start", arange_start);
  m.impl("arange.start_step", arange_start_step);
  m.impl("arange.start_out", arange_start_out);
  m.impl("cat", cat_tensors);
  m.impl("_copy_from", copy_from);
  m.impl("gelu", gelu_tensor);
  m.impl("rms_norm", rms_norm_tensor);
  m.impl("layer_norm", layer_norm_tensor);
  m.impl("scaled_dot_product_attention", scaled_dot_product_attention_tensor);
  m.impl("linear", linear);
  m.impl("sum", sum_global_f32);
  m.impl("record_stream", record_stream);
}

TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
  m.impl("scaled_dot_product_attention", scaled_dot_product_attention_tensor);
  m.impl("linear", linear);
}

TORCH_LIBRARY(kilo48_cert, m) {
  m.def(
      "linear_overlap_probe(Tensor input, Tensor weight) -> float[]",
      &linear_overlap_probe);
  m.def(
      "overlap_probe(Tensor(a!) tensor, int first_device) -> float[]",
      &overlap_probe);
}

TORCH_LIBRARY(kilo48, m) {
  m.def(
      "read_file_(Tensor(a!) destination, str path, int file_offset) -> Tensor(a!)",
      &read_file_);
  m.def(
      "read_file_exact_(Tensor(a!) destination, str path, int file_offset, "
      "int source_device, int source_inode, int source_size, "
      "int source_mtime_ns) -> Tensor(a!)",
      &read_file_exact_);
  m.def(
      "read_file_exact_many_(Tensor(a!)[] destinations, str path, "
      "int[] file_offsets, int source_device, int source_inode, "
      "int source_size, int source_mtime_ns) -> ()",
      &read_file_exact_many_);
}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(
      torch::CppFunction::makeFromBoxedFunction<&pointwise_or_fail_closed>());
}

template <typename Function>
PyObject* python_call(Function function) noexcept {
  try {
    return function();
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError, "unknown KILO48 error");
  }
  return nullptr;
}

PyObject* runtime_ready(PyObject*, PyObject*) {
  return python_call([]() -> PyObject* {
    if (runtime_state().ready) {
      Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
  });
}

PyObject* runtime_available(PyObject*, PyObject*) {
  return python_call([]() -> PyObject* {
    if (cheap_logical_device_count() == 1) {
      Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
  });
}

PyObject* runtime_is_initialized(PyObject*, PyObject*) {
  return python_call([]() -> PyObject* {
    if (runtime_initialized.load(std::memory_order_acquire)) {
      Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
  });
}

PyObject* runtime_bad_fork_py(PyObject*, PyObject*) {
  return python_call([]() -> PyObject* {
    if (runtime_bad_fork()) {
      Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
  });
}

PyObject* runtime_status(PyObject*, PyObject*) {
  return python_call([] {
    return PyUnicode_FromString(runtime_state().status.c_str());
  });
}

PyObject* total_memory(PyObject*, PyObject*) {
  return python_call([] {
    return PyLong_FromUnsignedLongLong(runtime_state().total_memory);
  });
}

PyObject* backing_chunk(PyObject*, PyObject*) {
  return python_call([] { return PyLong_FromUnsignedLongLong(kBackingChunk); });
}

PyObject* granularity(PyObject*, PyObject*) {
  return python_call([] {
    return PyLong_FromUnsignedLongLong(runtime_state().granularity);
  });
}

PyMethodDef methods[] = {
    {"runtime_ready", runtime_ready, METH_NOARGS, nullptr},
    {"runtime_available", runtime_available, METH_NOARGS, nullptr},
    {"runtime_is_initialized", runtime_is_initialized, METH_NOARGS, nullptr},
    {"runtime_bad_fork", runtime_bad_fork_py, METH_NOARGS, nullptr},
    {"runtime_status", runtime_status, METH_NOARGS, nullptr},
    {"total_memory", total_memory, METH_NOARGS, nullptr},
    {"backing_chunk", backing_chunk, METH_NOARGS, nullptr},
    {"granularity", granularity, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "torch_kilo48._C",
    nullptr,
    -1,
    methods,
};

} // namespace kilo48

extern "C" PyMODINIT_FUNC PyInit__C() {
  return PyModule_Create(&kilo48::module);
}
