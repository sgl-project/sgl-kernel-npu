"""Run under msprof. See README for the test utility import path."""

import torch
from test_fused_kda import case, fused_kda

for steps in (1, 4):
    _, kwargs = case(1, 16, steps, True, False, -5.0)
    torch.npu.synchronize()
    for _ in range(5):
        fused_kda(**kwargs)
    torch.npu.synchronize()
