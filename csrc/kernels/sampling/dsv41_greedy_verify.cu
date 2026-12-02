// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "dsv41_greedy_verify.h"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>

namespace lightop::sampling {
namespace {

constexpr int kThreads = 64;

template<typename Token, typename Length>
__global__ void greedy_verify_kernel(
    const Token* candidates, const int64_t* predicted, const Length* verify_lens,
    int rows, int width, int* correct_len, int64_t* bonus, int* trimmed) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int64_t offset = static_cast<int64_t>(row) * width;
    int matched = 0;
    for (; matched < width - 1; ++matched) {
        if (candidates[offset + matched + 1] != predicted[offset + matched]) break;
    }
    int accepted = matched;
    if (verify_lens != nullptr) {
        const auto bound = static_cast<int64_t>(verify_lens[row]);
        accepted = min(matched, static_cast<int>(max(int64_t{1}, min(bound, int64_t{width}))) - 1);
    }
    correct_len[row] = accepted;
    trimmed[row] = matched - accepted;
    bonus[row] = predicted[offset + accepted];
}

template<typename Token>
void launch(const torch::Tensor& candidates, const torch::Tensor& predicted,
            const std::optional<torch::Tensor>& verify_lens, const torch::Tensor& correct_len,
            const torch::Tensor& bonus, const torch::Tensor& trimmed, hipStream_t stream) {
    const int rows = candidates.size(0), width = candidates.size(1);
    const int grid = (rows + kThreads - 1) / kThreads;
    if (verify_lens && verify_lens->scalar_type() == at::kLong) {
        greedy_verify_kernel<Token, int64_t><<<grid, kThreads, 0, stream>>>(
            candidates.data_ptr<Token>(), predicted.data_ptr<int64_t>(), verify_lens->data_ptr<int64_t>(),
            rows, width, correct_len.data_ptr<int>(), bonus.data_ptr<int64_t>(), trimmed.data_ptr<int>());
    } else {
        const int* lens = verify_lens ? verify_lens->data_ptr<int>() : nullptr;
        greedy_verify_kernel<Token, int><<<grid, kThreads, 0, stream>>>(
            candidates.data_ptr<Token>(), predicted.data_ptr<int64_t>(), lens,
            rows, width, correct_len.data_ptr<int>(), bonus.data_ptr<int64_t>(), trimmed.data_ptr<int>());
    }
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> dsv41_greedy_verify(
    const torch::Tensor& candidates, const torch::Tensor& predicted,
    const std::optional<torch::Tensor>& verify_lens) {
    TORCH_CHECK(candidates.is_cuda() && candidates.is_contiguous() && candidates.dim() == 2 &&
                (candidates.scalar_type() == at::kInt || candidates.scalar_type() == at::kLong),
                "expected GPU int32/int64 [rows, draft width] candidates");
    TORCH_CHECK(candidates.size(0) <= 65535 && candidates.size(1) > 0 && candidates.size(1) <= 16,
                "supports up to 65535 requests and draft widths in [1, 16]");
    TORCH_CHECK(predicted.device() == candidates.device() && predicted.sizes() == candidates.sizes() &&
                predicted.scalar_type() == at::kLong && predicted.is_contiguous(),
                "predicted must be contiguous int64 with the candidate shape");
    TORCH_CHECK(!verify_lens || (
                    verify_lens->device() == candidates.device() && verify_lens->dim() == 1 &&
                    verify_lens->size(0) == candidates.size(0) && verify_lens->is_contiguous() &&
                    (verify_lens->scalar_type() == at::kInt || verify_lens->scalar_type() == at::kLong)),
                "verify_lens must be contiguous int32/int64 with one entry per request");
    const int64_t rows = candidates.size(0);
    const auto options = candidates.options();
    auto correct_len = torch::empty({rows}, options.dtype(at::kInt));
    auto bonus = torch::empty({rows}, options.dtype(at::kLong));
    auto trimmed = torch::empty({rows}, options.dtype(at::kInt));
    if (rows > 0) {
        const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(candidates.device());
        const auto stream = at::hip::getCurrentHIPStream();
        if (candidates.scalar_type() == at::kInt) {
            launch<int>(candidates, predicted, verify_lens, correct_len, bonus, trimmed, stream);
        } else {
            launch<int64_t>(candidates, predicted, verify_lens, correct_len, bonus, trimmed, stream);
        }
        TORCH_CHECK(hipGetLastError() == hipSuccess, "dsv41_greedy_verify launch failed");
    }
    return {correct_len, bonus, trimmed};
}

}  // namespace lightop::sampling
