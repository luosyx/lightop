# SPDX-License-Identifier: Apache-2.0
"""Numerics of the gfx936 LightOP kernels. Run in the DAS container with
LIGHTOP_DSV41_MONO_LIB set to the compiled library and the adapter on PYTHONPATH.
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not os.environ.get("LIGHTOP_DSV41_MONO_LIB"),
    reason="requires gfx936 LightOP mono build",
)


@pytest.mark.parametrize(
    "rows,page,block,repeats", [(1, 64, 64, 1), (6, 64, 64, 6), (24, 64, 8, 1)]
)
def test_indexer(rows, page, block, repeats):
    from sgl_amd_mono.hcu.deepseek_v41.gfx936.index import scores
    from sgl_amd_mono.hcu.deepseek_v41.gfx936.native import Library

    lib = Library()
    torch.manual_seed(35)
    count = 8
    width = 3 * block
    q = torch.randint(-127, 128, (rows, 1, 32, 128), device="cuda", dtype=torch.int8)
    keys = torch.randint(-127, 128, (count, page, 128), device="cuda", dtype=torch.int8)
    kscale = torch.rand((count, page), device="cuda")
    cache = torch.cat([keys.flatten(1), kscale.view(torch.int8)], -1).view(
        count, page, 1, 132
    )
    weights = torch.randn(rows, 32, device="cuda") * 0.001
    table = torch.randint(
        0, count * page // block, (rows // repeats, 6), device="cuda", dtype=torch.int32
    )[:, :3]
    lengths = torch.linspace(0, width, rows + 1, device="cuda").int()[1:]
    if rows > 1:
        lengths[0] = 0
    result = scores(lib, q, cache, weights, lengths, table, width, block)
    cols = torch.arange(width, device="cuda")
    idx = table.repeat_interleave(repeats, 0)[:, cols // block] * block + cols % block
    dots = q[:, 0].float() @ keys.flatten(0, 1)[idx].float().transpose(1, 2)
    expected = (dots.relu() * weights.unsqueeze(-1)).sum(1) * kscale.flatten()[idx]
    mask = cols < lengths[:, None]
    assert result[~mask].isneginf().all()
    torch.testing.assert_close(result[mask], expected[mask], rtol=1e-5, atol=3e-4)


@pytest.mark.parametrize("rows", [1, 6, 24])
def test_k1(rows):
    from sgl_amd_mono.hcu.deepseek_v41.gfx936.native import Library

    torch.manual_seed(27)
    lib = Library()
    grid, front = lib.buffer(0), lib.buffer(3)
    page = 32

    def rand(*s):
        return torch.randn(s, device="cuda")

    def unit(n):
        return torch.ones(n, device="cuda", dtype=torch.bfloat16)

    def w8(n, k):
        w = torch.randint(-64, 64, (n, k), device="cuda", dtype=torch.int8)
        return w, rand(n) * 0.0005

    def mat(x, p):
        w, s = p
        a = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-8)
        q = (x.float() * (127.0 / a)).round()
        return ((q @ w.float().T) * (a * (1.0 / 127.0)) * s).bfloat16()

    def norm(x):
        y = x.float()
        return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-20)

    def rotate(x):
        v = torch.view_as_complex(x[..., 448:].float().reshape(rows, -1, 32, 2))
        return torch.view_as_real(v * freq[pos, None, :]).flatten(-2)

    res = rand(rows, 4, 5120).bfloat16()
    pre = rand(rows, 4).sigmoid() if rows > 1 else None
    fn = rand(24, 20480) * 0.001
    scale = rand(3)
    base = rand(24)
    wa, wk, wb = w8(1280, 5120), w8(512, 5120), w8(32768, 1280)
    pos = torch.arange(rows, device="cuda", dtype=torch.long) + 1
    freq = torch.polar(torch.ones(32, 32, device="cuda"), rand(32, 32))
    loc = (pos + page - 2).int()
    cache = torch.zeros((2, page * 584), device="cuda", dtype=torch.uint8)
    x, qr, q = (res.new_empty(rows, n) for n in [5120, 1280, 32768])
    c = rand(rows, 24)
    lib.call(
        1,
        grid,
        rows,
        front,
        x,
        qr,
        q,
        res,
        pre,
        fn,
        scale,
        base,
        c,
        unit(5120),
        *wa,
        *wk,
        unit(1280),
        unit(512),
        *wb,
        freq,
        loc,
        cache,
        page,
        page * 584,
        pos,
        0,
        len(cache),
    )
    src = (
        res[:, 0]
        if pre is None
        else (res.float() * pre.unsqueeze(-1)).sum(1).bfloat16()
    )
    ref = norm(src).bfloat16()

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    assert rel(x, ref) < 0.001
    raw = norm(res.flatten(1)) @ fn.T
    mix = (
        raw * torch.cat([scale[0].expand(4), scale[1].expand(4), scale[2].expand(16)])
        + base
    )
    comb = mix[:, 8:].reshape(-1, 4, 4).softmax(-1) + 1.0e-6
    for step in range(20):
        if step:
            comb = comb / (comb.sum(-1, keepdim=True) + 1.0e-6)
        comb = comb / (comb.sum(-2, keepdim=True) + 1.0e-6)
    expected = torch.cat(
        [mix[:, :4].sigmoid() + 1e-6, 2 * mix[:, 4:8].sigmoid(), comb.flatten(1)], 1
    )
    torch.testing.assert_close(c, expected, rtol=0, atol=1e-5)
    qa = norm(mat(x, wa)).bfloat16()
    assert rel(qr, qa) < 0.002
    qb = mat(qr, wb).view(rows, 64, 512)
    qref = torch.cat([qb[..., :448], rotate(qb).bfloat16()], -1)
    assert rel(q.view_as(qref), qref) < 0.002
    kv = norm(mat(x, wk))
    data = cache[:, : page * 576].reshape(-1, 576)[loc]
    torch.testing.assert_close(
        data[:, 448:].view(torch.bfloat16),
        rotate(kv).squeeze(1).bfloat16(),
        atol=0.004,
        rtol=0.01,
    )
    sc = cache[:, page * 576 :].reshape(-1, 8)[loc, :7].float()
    decoded = data[:, :448].view(torch.float8_e4m3fn).float().reshape(rows, 7, 64)
    decoded = (decoded * (2.0 ** (sc - 127)).unsqueeze(-1)).flatten(1)
    assert rel(decoded, kv[:, :448]) < 0.04
