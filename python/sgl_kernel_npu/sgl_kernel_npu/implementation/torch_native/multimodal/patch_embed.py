"""Patch embedding as one layout pass plus a single matmul."""

import torch


def patch_embed(x, weight, bias=None):
    """Embed non-overlapping patches of ``x`` with ``weight``.

    The stem conv is kernel == stride with no padding, so its patch matrix is a
    single view plus one copy and the projection is one matmul.
    """
    n, c, h, w = x.shape
    o, wc, kh, kw = weight.shape
    if kh != kw or wc != c:
        raise ValueError(f"weight must be [O, {c}, K, K], got {tuple(weight.shape)}")
    if h % kh or w % kw:
        raise ValueError(f"spatial size {(h, w)} is not divisible by kernel {kh}")

    if not x.is_contiguous():
        x = x.contiguous()
    k = kh
    gh, gw = h // k, w // k
    # Row order is (channel, kernel row, kernel col), matching weight.flatten(1).
    pat = (
        x.view(n, c, gh, k, gw, k)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(n * gh * gw, c * k * k)
    )
    wm = weight.to(x.dtype).reshape(o, c * k * k).t()
    if bias is None:
        out = torch.matmul(pat, wm)
    else:
        out = torch.addmm(bias.to(x.dtype), pat, wm)
    return out.view(n, gh, gw, o)
