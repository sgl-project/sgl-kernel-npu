"""Correctness and latency of the native A3 MegaMoE kernel.

Pytest owns the matrix; isolated workers own all HCCL collectives. Run serially
on a host with four or eight visible A3 NPUs::

    pytest -m extra_checks tests/python/operators/moe/test_mega_moe_a3.py

The worker compares ``impl="ascendc_a3"`` with the torch reference (routing,
row layout, quantization) and, when the provider answers, with the provider
kernel; see ``mega_moe_a3_worker.py`` for the direct torchrun entry point.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
WORKER = Path(__file__).with_name("mega_moe_a3_worker.py")


def pytest_generate_tests(metafunc):
    if metafunc.config.getoption("markexpr") == "not extra_checks":
        marker = pytest.mark.skip(reason="MegaMoE A3 tests require -m extra_checks")
    else:
        marker = pytest.mark.extra_checks
    module = metafunc.definition.parent
    if module.get_closest_marker(marker.name) is None:
        module.add_marker(marker)


def require_hardware(request, generation, world_size):
    import torch

    from sgl_kernel_npu.operators.utils.generation import get_hardware

    workers = getattr(request.config, "workerinputs", {}).get("workercount", 0)
    if workers:
        raise pytest.UsageError("MegaMoE A3 tests require serial pytest; remove -n")
    if get_hardware().generation.value != generation:
        pytest.skip(f"requires {generation}")
    device_count = torch.npu.device_count()
    if device_count < world_size:
        pytest.skip(f"requires {world_size} visible NPUs in one HCCL group")


def run_workers(arguments, world_size=4):
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={world_size}",
        str(WORKER),
        *arguments,
    ]
    env = os.environ.copy()
    env.setdefault("HCCL_BUFFSIZE", "512")
    env["SGL_MEGA_MOE_A3_NATIVE"] = "auto"
    process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
    try:
        returncode = process.wait(timeout=1800)
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
    finally:
        # Killing only torchrun can leave workers holding NPU memory.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


@pytest.mark.parametrize("world_size", [4])
@pytest.mark.parametrize("tokens", [1, 6, 32, 96])
def test_mega_moe_a3_matches_reference(world_size, tokens, request):
    """GLM-5.3-flash geometry (18 local experts, top-8, hidden 4096, intermediate 2048)."""

    require_hardware(request, "arch22", world_size)
    run_workers(
        [
            "--tokens",
            str(tokens),
            "--iters",
            "20",
            "--num-experts",
            str(18 * world_size),
            "--skip-provider",
        ],
        world_size,
    )


@pytest.mark.parametrize("world_size", [4])
@pytest.mark.parametrize("activation", ["swiglu", "swiglustep", "swigluoai", "situglu"])
def test_mega_moe_a3_activations(world_size, activation, request):
    require_hardware(request, "arch22", world_size)
    run_workers(
        ["--tokens", "6", "--iters", "10", "--skip-provider", "--activation", activation, "--clamp", "7.0"],
        world_size,
    )


@pytest.mark.parametrize("world_size", [4])
def test_mega_moe_a3_zero_weight_pair(world_size, request):
    """A zero routing weight keeps its slot in expert_token_nums, as in the provider."""

    require_hardware(request, "arch22", world_size)
    run_workers(["--tokens", "6", "--iters", "10", "--skip-provider", "--zero-weight-pair"], world_size)


@pytest.mark.parametrize("world_size", [4])
def test_mega_moe_a3_skewed_routing(world_size, request):
    """Many tokens on few experts: several M-tiles per expert and one multi-row batch."""

    require_hardware(request, "arch22", world_size)
    run_workers(["--tokens", "96", "--skew", "0.9", "--iters", "10", "--skip-provider"], world_size)


@pytest.mark.parametrize("world_size", [4])
@pytest.mark.parametrize("shape", [(256, 256, 1), (512, 512, 2), (2048, 1024, 8)])
def test_mega_moe_a3_other_shapes(world_size, shape, request):
    require_hardware(request, "arch22", world_size)
    hidden, inter, topk = shape
    run_workers(
        [
            "--hidden",
            str(hidden),
            "--inter",
            str(inter),
            "--topk",
            str(topk),
            "--num-experts",
            str(8 * world_size),
            "--tokens",
            "5",
            "--capacity",
            "16",
            "--iters",
            "10",
            "--skip-provider",
        ],
        world_size,
    )
