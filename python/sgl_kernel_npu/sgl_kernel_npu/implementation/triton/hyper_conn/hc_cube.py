"""Small-row hyper-connection projection for Atlas A3."""

import triton
import triton.language as tl


@triton.jit
def _hc_down_cube(
    X, W, Y, ROWS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    # Each program owns one output tile. Keep K reduction local in FP32.
    pid = tl.program_id(0)
    tiles_m: tl.constexpr = tl.cdiv(ROWS, BM)
    m = (pid % tiles_m) * BM + tl.arange(0, BM)
    n = (pid // tiles_m) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for block in range(8192 // BK):
        cols = block * BK + k
        a = tl.load(
            X + m[:, None] * 8192 + cols[None, :], mask=m[:, None] < ROWS, other=0.0
        )
        # Use the original ND [256, 8192] weight. A prepacked copy would
        # become stale after in-place weight updates during graph replay.
        b = tl.load(W + n[:, None] * 8192 + cols[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(
        Y + m[:, None] * 256 + n[None, :], acc.to(tl.bfloat16), mask=m[:, None] < ROWS
    )


def project(x, down):
    """Called only after the public operator validates device, layout and shape."""
    rows = x.shape[0]
    bm = 16 if rows <= 16 else 32
    grid = (triton.cdiv(rows, bm) * 8,)
    out = x.new_empty((rows, 256))
    _hc_down_cube[grid](x, down, out, rows, bm, 32, 512, enable_fp_fusion=False)
    return out
