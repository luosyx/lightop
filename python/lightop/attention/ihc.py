# SPDX-License-Identifier: Apache-2.0
"""Four-stream iHC. Prepare packed gates and LUT before graph capture."""

import math

import torch

from .topk_mla import _validate


def ihc_pack_gate(weight):
    """Pack the first eight FP32 projection rows as high and low BF16 limbs."""
    if (
        weight.ndim != 2
        or weight.size(0) < 8
        or weight.size(1) != 28672
        or weight.dtype != torch.float32
    ):
        raise ValueError("expected FP32 gate weights [>=8,28672]")
    hi = weight[:8].bfloat16()
    lo = (weight[:8] - hi.float()).bfloat16()
    return torch.cat((hi.T, lo.T), dim=1).contiguous()


def ihc_clamp_table(device):
    """Exact BF16 map for the optional 50000*tanh post clamp."""
    bits = torch.arange(65536, dtype=torch.int32, device=device).short()
    x = bits.view(torch.bfloat16).float()
    mapped = (50000.0 * torch.tanh(x / 50000.0)).bfloat16().view(torch.int16)
    if not torch.equal(bits.view(2, -1)[:, :17781], mapped.view(2, -1)[:, :17781]):
        raise RuntimeError("device does not preserve the BF16 identity interval")
    return mapped.view(torch.uint16)


def _check(x, residual, post, table, *extra):
    m = x.shape[0]
    if not 1 <= m <= 192:
        raise ValueError("expected 1 to 192 decode rows")
    lut = () if table is None else ((table, torch.uint16, (65536,)),)
    _validate(
        x,
        (x, torch.bfloat16, (m, 7168)),
        (residual, torch.bfloat16, (m, 4, 7168)),
        (post, torch.float32, (m, 4, 1)),
        *lut,
        *extra,
    )
    return m


def ihc_post(x, residual, post, *, table=None, width=512, masked=False):
    """BF16 residual update, then optional soft clamp using ihc_clamp_table."""
    _check(x, residual, post, table)
    if width not in (256, 512, 1024):
        raise ValueError("invalid post width")
    from lightop import _ihc

    return _ihc.post(x, residual, post, table, width, masked)


def ihc_post_pre(
    x,
    residual,
    post,
    packed,
    scale,
    base,
    rms_eps=1e-5,
    hc_eps=1e-6,
    magnitude=2.0,
    *,
    table=None,
    split=None,
    block=1024,
):
    """Return BF16 residual, BF16 layer input and FP32 post gates.

    Inputs are BF16 [M,7168], BF16 [M,4,7168], FP32 [M,4,1],
    ihc_pack_gate output, FP32 scale [2] and base [8].
    """
    _check(
        x,
        residual,
        post,
        table,
        (packed, torch.bfloat16, (28672, 16)),
        (scale, torch.float32, (2,)),
        (base, torch.float32, (8,)),
    )
    if split is None:
        split = 128
    if (
        split not in (64, 128, 256, 512)
        or block not in (512, 1024, 2048)
        or not rms_eps
        or any(not math.isfinite(v) or v < 0 for v in (rms_eps, hc_eps, magnitude))
    ):
        raise ValueError("invalid iHC configuration")
    from lightop import _ihc

    return _ihc.post_pre(
        x, residual, post, packed, scale, base, rms_eps, hc_eps, magnitude, table, split, block
    )
