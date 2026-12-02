// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/extension.h>

namespace lightop::sampling {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> dsv41_greedy_verify(
    const torch::Tensor& candidates, const torch::Tensor& predicted,
    const std::optional<torch::Tensor>& verify_lens);

}  // namespace lightop::sampling
