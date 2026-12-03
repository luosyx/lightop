// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/extension.h>

namespace lightop::attention {

void dsv41_qk_swa(const at::Tensor& q, const at::Tensor& kv,
                  const at::Tensor& kv_weight, const at::Tensor& frequencies,
                  const at::Tensor& positions, const at::Tensor& slots,
                  at::Tensor& cache, at::Tensor& q_out,
                  int64_t page_size, double epsilon, bool normalize_q);

}  // namespace lightop::attention
