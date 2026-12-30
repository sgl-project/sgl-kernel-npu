# SPDX-License-Identifier: Apache-2.0

import torch


def add_rmsnorm(x, branch, weight, eps, *, out):
    residual, normalized = out
    torch.add(x, branch, out=residual)
    fp = residual.float()
    means = fp.square().mean(-1, keepdim=True)
    normalized.copy_(fp * torch.rsqrt(means + eps) * weight)
    return out
