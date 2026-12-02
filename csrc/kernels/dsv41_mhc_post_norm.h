// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <torch/extension.h>

namespace lightop::attention {

std::tuple<torch::Tensor, torch::Tensor> dsv41_mhc_post_norm(
    const torch::Tensor& x, const torch::Tensor& residual,
    const torch::Tensor& post, const torch::Tensor& comb, const torch::Tensor& pre,
    const torch::Tensor& weight, double eps);

}  // namespace lightop::attention
