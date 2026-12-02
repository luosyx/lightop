// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "dsv41_mhc_post_norm.h"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>
#include <cmath>

namespace lightop::attention {
namespace {
constexpr int kHidden = 5120;
constexpr int kStreams = 4;
constexpr int kThreads = 256;

__global__ void mhc_post_norm_kernel(
    const c10::BFloat16* x, const c10::BFloat16* residual,
    const float* post, const float* comb, const float* pre,
    const c10::BFloat16* weight, float eps,
    c10::BFloat16* updated, c10::BFloat16* normalized) {
    __shared__ uint16_t collapsed[kHidden];
    __shared__ float warp_sums[kThreads / 64];
    const int row = blockIdx.x;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    const int x_off = row * kHidden;
    const int r_off = x_off * kStreams;
    const int mix_off = row * kStreams;
    const int comb_off = mix_off * kStreams;

    float square_sum = 0.0f;
    for (int col = tid; col < kHidden; col += kThreads) {
        float prior[kStreams];
        #pragma unroll
        for (int j = 0; j < kStreams; ++j) {
            prior[j] = static_cast<float>(residual[r_off + j * kHidden + col]);
        }
        const float y = static_cast<float>(x[x_off + col]);
        float combined = 0.0f;
        #pragma unroll
        for (int i = 0; i < kStreams; ++i) {
            float output = fmaf(post[mix_off + i], y, comb[comb_off + i] * prior[0]);
            #pragma unroll
            for (int j = 1; j < kStreams; ++j) {
                output = fmaf(comb[comb_off + j * kStreams + i], prior[j], output);
            }
            const c10::BFloat16 rounded(output);
            updated[r_off + i * kHidden + col] = rounded;
            combined = fmaf(pre[mix_off + i], static_cast<float>(rounded), combined);
        }
        const c10::BFloat16 rounded(combined);
        collapsed[col] = rounded.x;
        const float v = static_cast<float>(rounded);
        square_sum = fmaf(v, v, square_sum);
    }
    for (int distance = 32; distance > 0; distance /= 2) {
        square_sum += __shfl_xor(square_sum, distance, 64);
    }
    if (lane == 0) warp_sums[wave] = square_sum;
    __syncthreads();

    const float total = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
    const float inverse = rsqrtf(total * (1.0f / kHidden) + eps);
    for (int col = tid; col < kHidden; col += kThreads) {
        const float value = static_cast<float>(c10::BFloat16(collapsed[col], c10::BFloat16::from_bits())) * inverse;
        normalized[x_off + col] = c10::BFloat16(value * static_cast<float>(weight[col]));
    }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> dsv41_mhc_post_norm(
    const torch::Tensor& x, const torch::Tensor& residual,
    const torch::Tensor& post, const torch::Tensor& comb, const torch::Tensor& pre,
    const torch::Tensor& weight, double eps) {
    const auto bf16 = [&](const torch::Tensor& tensor) {
        return tensor.device() == x.device() && tensor.scalar_type() == at::kBFloat16 &&
            tensor.is_contiguous();
    };
    const auto fp32 = [&](const torch::Tensor& tensor) {
        return tensor.device() == x.device() && tensor.scalar_type() == at::kFloat &&
            tensor.is_contiguous();
    };
    TORCH_CHECK(x.is_cuda() && bf16(x) && x.dim() == 2 && x.size(1) == kHidden,
                "expected contiguous GPU BF16 [rows, 5120] input");
    const int64_t rows = x.size(0);
    TORCH_CHECK(rows <= 48, "mHC supports up to 48 rows");
    TORCH_CHECK(bf16(residual) && residual.sizes() == at::IntArrayRef({rows, kStreams, kHidden}),
                "expected contiguous BF16 [rows, 4, 5120] residual");
    TORCH_CHECK(fp32(post) && post.sizes() == at::IntArrayRef({rows, kStreams}) &&
                fp32(pre) && pre.sizes() == post.sizes() &&
                fp32(comb) && comb.sizes() == at::IntArrayRef({rows, kStreams, kStreams}),
                "invalid mHC coefficients");
    TORCH_CHECK(bf16(weight) && weight.sizes() == at::IntArrayRef({kHidden}),
                "expected contiguous BF16 RMSNorm weight");
    TORCH_CHECK(eps > 0.0 && std::isfinite(eps), "invalid RMSNorm epsilon");

    auto updated = torch::empty_like(residual);
    auto normalized = torch::empty_like(x);
    if (rows > 0) {
        const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
        const auto stream = at::hip::getCurrentHIPStream();
        mhc_post_norm_kernel<<<rows, kThreads, 0, stream>>>(
            x.data_ptr<c10::BFloat16>(), residual.data_ptr<c10::BFloat16>(),
            post.data_ptr<float>(), comb.data_ptr<float>(), pre.data_ptr<float>(),
            weight.data_ptr<c10::BFloat16>(), static_cast<float>(eps),
            updated.data_ptr<c10::BFloat16>(), normalized.data_ptr<c10::BFloat16>());
        TORCH_CHECK(hipGetLastError() == hipSuccess, "dsv41_mhc_post_norm launch failed");
    }
    return {updated, normalized};
}

}  // namespace lightop::attention
