# SPDX-License-Identifier: Apache-2.0

"""Cache compiled NPU kernels across dynamic grids and buffer offsets."""

from functools import lru_cache

import torch

try:
    from triton.backends.ascend.compiler import NPUOptions
except ImportError:
    NPUOptions = None

_VECTOR_ROWS = 8

# These kernels are already tiled. Disable automatic block batching when available.
_LAUNCH_OPTIONS = (
    {"block_batching_factor": 1} if hasattr(NPUOptions, "block_batching_factor") else {}
)


# Pointer offsets can change when a rank projects remote KV rows. Disable
# pointer specialization so the same compiled kernel handles all offsets.
@lru_cache()
def _launcher(kernel, device, constants):
    """Cache only the compiled kernel, never tensors or a resolution-specific grid."""
    compiled = None

    def launch(grid, args):
        nonlocal compiled
        if compiled is None:
            compiled = kernel[grid](*args, *constants, **_LAUNCH_OPTIONS)
        else:
            compiled[grid](*args, *constants)

    return launch


def _launch(kernel, grid, args, *constants):
    # Each operator fixes its argument types for a given set of constants.
    device = args[0].device
    launch = _launcher(kernel, device, constants)
    # Both JIT and cached launches use the current device's stream. Avoid
    # entering a device context on the usual one-device-per-rank path.
    if device.index == torch.npu.current_device():
        return launch(grid, args)
    with torch.npu.device(device):
        launch(grid, args)
