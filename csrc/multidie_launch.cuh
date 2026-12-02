// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace lightop::multidie {

enum class GroupPolicy { Adaptive, KeepX };

struct BlockGrouping {
    unsigned x;
    unsigned y;
};

inline constexpr unsigned kMaxMcmBlock = 0x7ff;

constexpr unsigned mcm_extent(unsigned extent) {
    if (extent == 0) return 1;
    return extent <= kMaxMcmBlock ? extent : kMaxMcmBlock;
}

constexpr BlockGrouping block_grouping(unsigned x, unsigned y, unsigned dies,
                                       GroupPolicy policy = GroupPolicy::Adaptive) {
    if (x == 0 || y == 0 || (dies != 1 && dies != 2 && dies != 4)) {
        return {0, 0};
    }
    if (policy == GroupPolicy::KeepX && x > kMaxMcmBlock) {
        return {0, 0};
    }
    if (policy == GroupPolicy::KeepX || y >= dies) {
        return {mcm_extent(x), mcm_extent(y / dies)};
    }
    const unsigned groups_x = (dies + y - 1) / y;
    return {mcm_extent(x / groups_x), 1};
}

}  // namespace lightop::multidie

#if defined(__HIPCC__) || defined(__CUDACC__)

#if defined(LIGHTOP_HAS_MULTIDIE_BLOCK)
#include <hip/hip_runtime.h>
#include <c10/util/Exception.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#endif

namespace lightop::multidie {
namespace detail {

template <typename T>
struct KernelArgument {
    using type = T;
};

#if defined(LIGHTOP_HAS_MULTIDIE_BLOCK)
inline void check(hipError_t status, const char* operation) {
    TORCH_CHECK(status == hipSuccess, operation, ": ", hipGetErrorString(status));
}

enum class Mode { Automatic, On, Off };

inline Mode mode() {
    static const auto value = [] {
        const char* env = std::getenv("LIGHTOP_MULTIDIE_BLOCK");
        if (!env) return Mode::Automatic;
        if (std::strcmp(env, "0") == 0) return Mode::Off;
        TORCH_CHECK(std::strcmp(env, "1") == 0, "LIGHTOP_MULTIDIE_BLOCK must be 0 or 1");
        return Mode::On;
    }();
    return value;
}

struct DeviceInfo {
    unsigned dies;
    bool enabled_by_default;
};

inline DeviceInfo query_device(int device) {
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, device), "hipGetDeviceProperties");
    const auto is_arch = [&](const char* arch) {
        return std::strncmp(props.gcnArchName, arch, 6) == 0 &&
            (props.gcnArchName[6] == '\0' || props.gcnArchName[6] == ':');
    };
    const bool gfx938 = is_arch("gfx938");
    if (!gfx938 && !is_arch("gfx946")) return {0, false};

    int dies = 0;
    const auto status = hipDeviceGetAttribute(&dies, hipDeviceAttributeNumberOfXccs, device);
    if (status == hipErrorInvalidValue || status == hipErrorNotSupported) return {0, false};
    check(status, "hipDeviceGetAttribute(NumberOfXccs)");
    return {dies > 0 ? static_cast<unsigned>(dies) : 0u, gfx938 && dies == 1};
}

inline unsigned enabled_dies() {
    const Mode requested = mode();
    if (requested == Mode::Off) return 0;
    int device = 0;
    check(hipGetDevice(&device), "hipGetDevice");
    static thread_local std::unordered_map<int, DeviceInfo> devices;
    auto entry = devices.find(device);
    if (entry == devices.end()) entry = devices.emplace(device, query_device(device)).first;
    const auto& info = entry->second;
    return requested == Mode::On || info.enabled_by_default ? info.dies : 0;
}

inline hipLaunchMultiDieConfig* graph_config(hipStream_t stream,
                                            const hipLaunchMultiDieConfig& config) {
    if (stream == nullptr) return nullptr;
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    hipGraph_t graph = nullptr;
    check(hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph), "hipStreamGetCaptureInfo_v2");
    if (status != hipStreamCaptureStatusActive) return nullptr;

    auto owned = std::make_unique<hipLaunchMultiDieConfig>(config);
    hipUserObject_t object = nullptr;
    check(hipUserObjectCreate(&object, owned.get(),
        [](void* ptr) { delete static_cast<hipLaunchMultiDieConfig*>(ptr); },
        1, hipUserObjectNoDestructorSync), "hipUserObjectCreate");
    auto* ptr = owned.release();
    const auto retained = hipGraphRetainUserObject(graph, object, 1, hipGraphUserObjectMove);
    if (retained != hipSuccess) (void)hipUserObjectRelease(object, 1);
    check(retained, "hipGraphRetainUserObject");
    return ptr;
}
#endif

}  // namespace detail

template <bool Enabled = true, GroupPolicy Policy = GroupPolicy::Adaptive,
          typename Stream, typename... Params>
inline void launch(void (*kernel)(Params...), dim3 grid, dim3 block,
                   std::size_t shared, Stream stream,
                   typename detail::KernelArgument<Params>::type... args) {
#if defined(LIGHTOP_HAS_MULTIDIE_BLOCK)
    if constexpr (Enabled) {
        if (grid.z == 1) {
            const auto grouping = block_grouping(grid.x, grid.y, detail::enabled_dies(), Policy);
            if (grouping.x != 0) {
                hipLaunchMultiDieConfig cfg{};
                cfg.blockMode.mode = hipDispatchBlockMode;
                cfg.blockMode.dieMask = hipDieAll;
                cfg.blockMode.numMcmBlockX = grouping.x;
                cfg.blockMode.numMcmBlockY = grouping.y;
                auto* retained = detail::graph_config(stream, cfg);
                void* params[] = {static_cast<void*>(&args)...};
                detail::check(hipLaunchKernelMultiDie(reinterpret_cast<const void*>(kernel),
                    grid, block, params, shared, stream, retained ? retained : &cfg),
                    "hipLaunchKernelMultiDie");
                return;
            }
        }
    }
#endif
    kernel<<<grid, block, shared, stream>>>(args...);
}

}  // namespace lightop::multidie

#endif
