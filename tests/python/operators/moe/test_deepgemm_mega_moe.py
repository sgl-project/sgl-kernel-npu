# SPDX-License-Identifier: Apache-2.0
"""Isolate the collective and device context in torchrun workers."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("world_size", [1, 8])
def test_deepgemm_mega_moe(world_size):
    import torch
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("DeepGEMM MegaMoE requires arch35")
    if torch.npu.device_count() < world_size:
        pytest.skip(f"requires {world_size} visible NPUs")
    if not hasattr(pytest.importorskip("deep_gemm"), "SymmBuffer"):
        pytest.skip("DeepGEMM-Ascend MegaMoE is unavailable")
    worker = Path(__file__).with_name("deepgemm_mega_moe_worker.py")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world_size}",
            str(worker),
        ],
        check=True,
        timeout=600,
    )
