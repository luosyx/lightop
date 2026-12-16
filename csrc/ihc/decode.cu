// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/GradMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string_view>
#include <tuple>
#include <type_traits>

#include "kernels.hpp"

namespace {
using at::Tensor;
using ihc::D;
using ihc::K;
using ihc::Wave;

void check(const Tensor& t, const Tensor& x, at::ScalarType dtype, at::IntArrayRef shape) {
  TORCH_CHECK(t.device() == x.device() && t.is_contiguous() && t.scalar_type() == dtype &&
                  t.sizes() == shape,
              "iHC expects contiguous ", shape, " ", dtype, " on ", x.device());
  TORCH_CHECK(!t.requires_grad() || !c10::GradMode::is_enabled(), "iHC is inference only");
}

// Contiguous slices can start between vector boundaries. Keep any copy alive
// on the current stream until its kernel has been submitted.
void align_vector(Tensor& t) {
  if (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) t = t.clone(at::MemoryFormat::Contiguous);
}

int prepare(Tensor& x, Tensor& residual, Tensor& post, const std::optional<Tensor>& table) {
  const std::string_view arch(at::cuda::getCurrentDeviceProperties()->gcnArchName);
  const auto gfx = arch.substr(0, arch.find(':'));
  TORCH_CHECK(gfx == "gfx938" || gfx == "gfx946", "iHC requires gfx938 or gfx946");
  TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 192, "expected 1 to 192 iHC rows");
  const int m = static_cast<int>(x.size(0));
  check(x, x, at::kBFloat16, {m, D});
  check(residual, x, at::kBFloat16, {m, 4, D});
  check(post, x, at::kFloat, {m, 4, 1});
  if (table) check(*table, x, at::ScalarType::UInt16, {65536});
  align_vector(x);
  align_vector(residual);
  align_vector(post);
  return m;
}

Tensor post(Tensor x, Tensor residual, Tensor gate, const std::optional<Tensor>& table, int width,
            bool masked) {
  TORCH_CHECK(x.is_cuda(), "iHC expects GPU inputs");
  TORCH_CHECK(width == 256 || width == 512 || width == 1024, "invalid iHC post width");
  c10::cuda::CUDAGuard guard(x.device());
  const int m = prepare(x, residual, gate, table);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto updated = at::empty_like(residual);
  const auto* dx = static_cast<const short*>(x.data_ptr());
  const auto* r = static_cast<const short*>(residual.data_ptr());
  const auto* p = gate.data_ptr<float>();
  const auto* lut = table ? static_cast<const unsigned short*>(table->data_ptr()) : nullptr;
  auto* u = static_cast<short*>(updated.data_ptr());
  auto launch = [&](auto size) {
    constexpr int N = decltype(size)::value;
    const dim3 grid(D / N, m);
    if (!lut)
      ihc::post_kernel<N, false, false><<<grid, Wave, 0, stream>>>(dx, r, p, lut, u);
    else if (masked)
      ihc::post_kernel<N, true, true><<<grid, Wave, 0, stream>>>(dx, r, p, lut, u);
    else
      ihc::post_kernel<N, true, false><<<grid, Wave, 0, stream>>>(dx, r, p, lut, u);
  };
  switch (width) {
    case 256:
      launch(std::integral_constant<int, 256>{});
      break;
    case 512:
      launch(std::integral_constant<int, 512>{});
      break;
    case 1024:
      launch(std::integral_constant<int, 1024>{});
      break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return updated;
}

std::tuple<Tensor, Tensor, Tensor> post_pre(Tensor x, Tensor residual, Tensor gate, Tensor packed,
                                            const Tensor& scale, const Tensor& base, float rms_eps,
                                            float hc_eps, float magnitude,
                                            const std::optional<Tensor>& table, int split,
                                            int block) {
  TORCH_CHECK(x.is_cuda(), "iHC expects GPU inputs");
  TORCH_CHECK(split == 64 || split == 128 || split == 256 || split == 512, "invalid iHC split");
  TORCH_CHECK(block == 512 || block == 1024 || block == 2048, "invalid iHC block");
  TORCH_CHECK(std::isfinite(rms_eps) && rms_eps > 0 && std::isfinite(hc_eps) && hc_eps >= 0 &&
                  std::isfinite(magnitude) && magnitude >= 0,
              "invalid iHC epsilon or magnitude");
  c10::cuda::CUDAGuard guard(x.device());
  const int m = prepare(x, residual, gate, table);
  check(packed, x, at::kBFloat16, {K, 16});
  check(scale, x, at::kFloat, {2});
  check(base, x, at::kFloat, {8});
  align_vector(packed);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto updated = at::empty_like(residual);
  auto layer = at::empty_like(x);
  auto gates = at::empty_like(gate);
  // Each row has eight projected columns and one sum of squares per split.
  auto partial = at::empty({m, 9, K / split}, gate.options());
  ihc::Inputs inputs{static_cast<const short*>(x.data_ptr()),
                     static_cast<const short*>(residual.data_ptr()),
                     gate.data_ptr<float>(),
                     static_cast<const short*>(packed.data_ptr()),
                     table ? static_cast<const unsigned short*>(table->data_ptr()) : nullptr,
                     static_cast<short*>(updated.data_ptr()),
                     partial.data_ptr<float>(),
                     m};
  ihc::Finish finish{inputs.updated,
                     inputs.partial,
                     scale.data_ptr<float>(),
                     base.data_ptr<float>(),
                     static_cast<short*>(layer.data_ptr()),
                     gates.data_ptr<float>(),
                     rms_eps,
                     hc_eps,
                     magnitude};
  auto launch = [&](auto size) {
    constexpr int S = decltype(size)::value;
    constexpr int Parts = K / S;
    const dim3 project_grid((m + 15) / 16, Parts);
    if (m % 16 == 0) {
      if (table)
        ihc::post_gate_kernel<S, true, true><<<project_grid, Wave, 0, stream>>>(inputs);
      else
        ihc::post_gate_kernel<S, false, true><<<project_grid, Wave, 0, stream>>>(inputs);
    } else {
      if (table)
        ihc::post_gate_kernel<S, true, false><<<project_grid, Wave, 0, stream>>>(inputs);
      else
        ihc::post_gate_kernel<S, false, false><<<project_grid, Wave, 0, stream>>>(inputs);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const dim3 finish_grid((D + block - 1) / block, m);
    switch (block) {
      case 512:
        ihc::pre_kernel<Parts, 512><<<finish_grid, Wave, 0, stream>>>(finish);
        break;
      case 1024:
        ihc::pre_kernel<Parts, 1024><<<finish_grid, Wave, 0, stream>>>(finish);
        break;
      case 2048:
        ihc::pre_kernel<Parts, 2048><<<finish_grid, Wave, 0, stream>>>(finish);
        break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  switch (split) {
    case 64:
      launch(std::integral_constant<int, 64>{});
      break;
    case 128:
      launch(std::integral_constant<int, 128>{});
      break;
    case 256:
      launch(std::integral_constant<int, 256>{});
      break;
    case 512:
      launch(std::integral_constant<int, 512>{});
      break;
  }
  return {updated, layer, gates};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("post", &post);
  m.def("post_pre", &post_pre);
}
