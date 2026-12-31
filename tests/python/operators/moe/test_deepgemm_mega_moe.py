# SPDX-License-Identifier: Apache-2.0
"""Isolate the collective and device context in torchrun workers."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(1, id="ep1"),
        pytest.param(8, id="ep8", marks=pytest.mark.extra_checks),
    ],
)
def test_deepgemm_mega_moe(world_size, pytestconfig):
    import torch
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("DeepGEMM MegaMoE requires arch35")
    if torch.npu.device_count() < world_size:
        pytest.skip(f"requires {world_size} visible NPUs")
    if not hasattr(pytest.importorskip("deep_gemm"), "SymmBuffer"):
        pytest.skip("DeepGEMM-Ascend MegaMoE is unavailable")
    worker = Path(__file__).with_name("deepgemm_mega_moe_worker.py")
    if getattr(pytestconfig, "workerinput", None):
        raise pytest.UsageError("Run HCCL tests serially without pytest-xdist")
    skip_acc = pytestconfig.getoption("skip_acc_check")
    no_perf = pytestconfig.getoption("enable_perf") is False
    if skip_acc and no_perf:
        pytest.skip("Both accuracy and performance checks are disabled")
    if not skip_acc and pytestconfig.getoption("impl_ref") != "torch_native":
        pytest.skip("The independent reference uses PyTorch projections")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={world_size}",
        str(worker),
        "--impl",
        pytestconfig.getoption("impl"),
    ]
    if no_perf:
        command.append("--no-perf")
    if skip_acc:
        command.append("--skip-acc-check")
    # On timeout, release the workers as well as the torchrun parent.
    with subprocess.Popen(command, start_new_session=True) as proc:
        try:
            if proc.wait(timeout=600):
                raise subprocess.CalledProcessError(proc.returncode, command)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            raise
