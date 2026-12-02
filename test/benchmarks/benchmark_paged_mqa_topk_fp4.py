# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compare the FP4 scorer and paged Top512 with the fused path on one gfx938."""

import csv
from pathlib import Path
import sys

import torch

from lightop import topk_transform_512
from lightop.attention import paged_mqa_topk_fp4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ci_tests"))
from test_paged_mqa_logits_fp4 import get_operator, make_case, schedule


def capture(function):
    function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(30):
            function()
    graph.replay()
    return graph


def run_case(rows, width, block_size):
    case = make_case(rows, 32, width, block_size)
    case[-2].fill_(width)
    plan = schedule(case, 1)
    out = torch.empty((rows, 512), dtype=torch.int32, device="cuda")

    def original():
        scores = get_operator()(
            *case, schedule_meta=plan, max_context_len=width, table_block_size=block_size,
        )
        topk_transform_512(scores, *case[-2:], out, block_size)

    def fused():
        paged_mqa_topk_fp4(*case, width, block_size, out)

    graphs = tuple(capture(function) for function in (original, fused))
    for repeat in range(1, 6):
        results = [0.0, 0.0]
        for i in ((0, 1) if repeat % 2 else (1, 0)):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[i].replay()
            end.record()
            end.synchronize()
            results[i] = start.elapsed_time(end) * 1000 / 30
        yield rows, width, block_size, repeat, *results


def main():
    writer = csv.writer(sys.stdout)
    writer.writerow(("rows", "width", "block_size", "repeat", "original_us", "fused_us"))
    for rows in (1, 4):
        for width, block_size in ((4096, 8), (8192, 8), (16384, 8), (65536, 64)):
            writer.writerows(run_case(rows, width, block_size))


if __name__ == "__main__":
    main()
