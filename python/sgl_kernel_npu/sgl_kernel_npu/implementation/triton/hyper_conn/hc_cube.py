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
        if ROWS == 64:
            # A3 ND linear staggers K by row tile for 64 rows.
            tile = pid % 4
            start = (tile // 2) * 16
            step = tl.where(tile % 2 == 0, block, -1 - block)
            cols = ((start + step + 32) % 32) * BK + k
        elif ROWS == 8:
            # A short prefill can also enter this path during 32-row decode.
            step = tl.where(pid % 2 == 0, block, -1 - block)
            cols = ((pid // 2 + step + 8) % 8) * BK + k
        elif ROWS == 32:
            # Match the 32-row ND linear reduction on A3. Adjacent output
            # tiles traverse 256-wide K blocks in opposite directions.
            start = (pid // 2) * 8
            step = tl.where(pid % 2 == 0, block, -1 - block)
            cols = ((start + step + 32) % 32) * BK + k
        else:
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
    bm = 32 if rows == 32 else 16
    bn = {8: 16, 64: 64}.get(rows, 32)
    grid = (triton.cdiv(rows, bm) * (256 // bn),)
    out = x.new_empty((rows, 256))
    bk = {8: 1024, 32: 256, 64: 256}.get(rows, 512)
    _hc_down_cube[grid](x, down, out, rows, bm, bn, bk, enable_fp_fusion=False)
    return out
