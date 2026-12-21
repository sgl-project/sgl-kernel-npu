"""Accuracy and performance matrix: vendored arch22 MegaMoE (ascendc) vs old provider path.

Run serially on an A3 (or A2) host with CANN 9.2.0 and cann_ops_transformer:
    python -m pytest -m extra_checks -v -s tests/python/operators/moe/test_mega_moe_arch22.py
"""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
WORKER = Path(__file__).with_name("mega_moe_arch22_worker.py")
RESULT_PREFIX = "MEGA_MOE_ARCH22_RESULT "
TAIL_LINES = 200

PROD = dict(hidden=4096, intermediate=2048, num_experts=288, topk=8, quant_mode="w8a8")
SMALL = dict(hidden=2048, intermediate=1024, num_experts=256, topk=8, quant_mode="w8a8")


def test_mega_moe_arch22_matrix_invariants():
    """Always-collected sentinel so default `-m "not extra_checks"` runs exit 0."""
    assert WORKER.is_file(), f"mega_moe_arch22_worker.py missing next to {__file__}"
    assert ACCURACY_CASES and PERF_CASES
    for cases in (ACCURACY_CASES, PERF_CASES):
        for case in cases:
            ep_size, shape, _ = case.values
            assert shape["num_experts"] % ep_size == 0, case.id
            assert shape["capacity"] >= shape["tokens"], case.id
            assert shape["topk"] <= 8, case.id


def visible_devices():
    import torch

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return 0
    return torch.npu.device_count()


def require_arch22(request, ep_size):
    from sgl_kernel_npu.operators.utils.generation import get_hardware

    if getattr(request.config, "workerinput", {}).get("workercount", 0):
        raise pytest.UsageError("MegaMoE tests require serial pytest; remove -n")
    if get_hardware().generation.value != "arch22":
        pytest.skip("mega_moe_arch22 requires arch22 (Atlas A2/A3)")
    count = visible_devices()
    if count < 2:
        pytest.fail("MegaMoE accuracy/perf tests require at least 2 visible NPUs")
    if count < ep_size:
        pytest.skip(f"requires {ep_size} visible NPUs, got {count}")


def run_case(arguments, ep_size, timeout=1800):
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        f"--nproc-per-node={ep_size}",
        "--rdzv-backend=c10d",
        "--rdzv-endpoint=127.0.0.1:0",
        str(WORKER),
        *arguments,
    ]
    env = os.environ.copy()
    env.setdefault("HCCL_BUFFSIZE", "1200")
    env["MOE_EXPERT_TOKEN_NUMS_TYPE"] = "1"
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    results = []
    tail = []
    try:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            tail.append(line.rstrip("\n"))
            del tail[:-TAIL_LINES]
            if RESULT_PREFIX in line:
                payload = line.split(RESULT_PREFIX, 1)[1].strip()
                results.append(json.loads(payload))
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    if process.returncode:
        # Without the worker tail the traceback only says "exit status 1"; the
        # tiling/kernel message that explains it lives in the child's stderr,
        # which is merged into stdout above.
        detail = "\n".join(tail)
        raise RuntimeError(
            f"mega_moe_arch22_worker exited with {process.returncode}: {command}\n"
            f"--- last {len(tail)} worker output lines ---\n{detail}"
        )
    return results[-1] if results else {}


def shape_args(shape):
    args = []
    for key, value in shape.items():
        args.extend([f"--{key.replace('_', '-')}", str(value)])
    return args


ACCURACY_CASES = [
    # GLM-5.3-Flash decode production shapes (CompactIndex on A3, cap=96).
    pytest.param(4, dict(PROD, tokens=1, capacity=96), {}, id="prod-ep4-tok1"),
    pytest.param(4, dict(PROD, tokens=6, capacity=96), {}, id="prod-ep4-tok6"),
    pytest.param(4, dict(PROD, tokens=32, capacity=96), {}, id="prod-ep4-tok32"),
    pytest.param(4, dict(PROD, tokens=96, capacity=96), {}, id="prod-ep4-full96"),
    pytest.param(8, dict(PROD, tokens=6, capacity=96), {}, id="prod-ep8-tok6"),
    pytest.param(8, dict(PROD, tokens=96, capacity=96), {}, id="prod-ep8-full96"),
    pytest.param(16, dict(PROD, tokens=1, capacity=96), {}, id="prod-ep16-tok1"),
    pytest.param(16, dict(PROD, tokens=6, capacity=96), {}, id="prod-ep16-tok6"),
    pytest.param(16, dict(PROD, tokens=16, capacity=96), {}, id="prod-ep16-tok16"),
    pytest.param(16, dict(PROD, tokens=32, capacity=96), {}, id="prod-ep16-tok32"),
    pytest.param(16, dict(PROD, tokens=64, capacity=96), {}, id="prod-ep16-tok64"),
    pytest.param(16, dict(PROD, tokens=96, capacity=96), {}, id="prod-ep16-full96"),
    # GLM-5.3-Flash EPLB redundant-expert upper bound (E=352, EP16 batched dispatch).
    pytest.param(
        16,
        dict(PROD, num_experts=352, tokens=6, capacity=96),
        {},
        id="prod-ep16-eplb352",
    ),
    # Routing skew and empty experts.
    pytest.param(
        16,
        dict(PROD, tokens=96, capacity=96, routing="skewed"),
        {},
        id="prod-skewed-hotspot",
    ),
    pytest.param(
        8,
        dict(PROD, tokens=32, capacity=96, routing="all-ranks"),
        {},
        id="prod-all-ranks",
    ),
    # Mask and padded-row edge cases.
    pytest.param(
        16,
        dict(PROD, tokens=96, capacity=96),
        {"mask_mode": "scattered"},
        id="mask-scattered",
    ),
    pytest.param(
        8,
        dict(PROD, tokens=6, capacity=96),
        {"mask_mode": "all-masked"},
        id="mask-all-masked",
    ),
    pytest.param(
        16,
        dict(PROD, tokens=6, capacity=96),
        {"mask_mode": "invalid-ids"},
        id="mask-invalid-ids",
    ),
    pytest.param(
        8, dict(PROD, tokens=6, capacity=96), {"mask_mode": "none"}, id="mask-none-full"
    ),
    # Provider parity for the next three axes additionally needs a
    # cann_ops_transformer revision whose arch22 MegaMoe already carries the
    # feature; the baseline is an older ops-transformer snapshot than the
    # vendored csrc/moe/mega_moe_arch22 tree. Re-run a failing case with
    # --skip-provider to tell "provider cannot express it" from "vendored path
    # disagrees".
    pytest.param(
        8,
        dict(PROD, tokens=6, capacity=96, topk_weights_dtype="bf16"),
        {},
        id="topk-weights-bf16",
    ),
    pytest.param(
        8, dict(PROD, tokens=6, capacity=96), {"zero_input": True}, id="zero-input"
    ),
    pytest.param(
        8, dict(PROD, tokens=6, capacity=96), {"zero_weights": True}, id="zero-weights"
    ),
    # Prefill / large batch: exceeds CompactIndex 4096-row budget -> legacy path.
    pytest.param(8, dict(PROD, tokens=512, capacity=1024), {}, id="prefill-ep8-tok512"),
    pytest.param(
        4, dict(PROD, tokens=1024, capacity=1024), {}, id="prefill-ep4-tok1024"
    ),
    # Activations on small BF16 shape with dense FP32 reference.
    pytest.param(
        4,
        dict(SMALL, tokens=16, capacity=32, quant_mode="bf16"),
        {"reference": True},
        id="act-swiglu-bf16-ref",
    ),
    pytest.param(
        4,
        dict(SMALL, tokens=16, capacity=32),
        {"activation_clamp": 2.0},
        id="act-swiglu-clamp",
    ),
    pytest.param(
        4,
        dict(SMALL, tokens=16, capacity=32),
        {"activation": "swiglustep", "activation_clamp": 1.5},
        id="act-swiglustep-clamp",
    ),
    pytest.param(
        4,
        dict(SMALL, tokens=16, capacity=32),
        {"activation": "swigluoai"},
        id="act-swigluoai-default",
    ),
    pytest.param(
        4,
        dict(SMALL, tokens=16, capacity=32),
        {
            "activation": "swigluoai",
            "activation_params": '{"alpha": 1.5, "beta": -0.25}',
        },
        id="act-swigluoai-custom",
    ),
    pytest.param(
        4,
        dict(SMALL, tokens=16, capacity=32),
        {"activation": "situglu"},
        id="act-situglu-default",
    ),
    pytest.param(
        4,
        dict(SMALL, tokens=16, capacity=32),
        {
            "activation": "situglu",
            "activation_params": '{"beta": 4.0, "linear_beta": 1.5}',
        },
        id="act-situglu-linear-beta",
    ),
    # Shared experts (A3) are checked against the FP32 dense reference because
    # CANN 9.2 provider MegaMoe omits the shared branch. The mixed pair
    # (routed INT8 NZ + shared_W1 INT8 NZ + shared_W2 BF16 ND) is also rejected
    # by the provider with EZ1009, so it runs with --skip-provider.
    pytest.param(
        4,
        dict(SMALL, tokens=16, capacity=32, quant_mode="bf16", shared_experts=1),
        {"mask_mode": "scattered"},
        id="shared-bf16-masked",
    ),
    pytest.param(
        4, dict(SMALL, tokens=16, capacity=32, shared_experts=1), {}, id="shared-w8a8"
    ),
    pytest.param(
        4,
        dict(SMALL, tokens=16, capacity=32, shared_experts=1),
        {"shared_dtype": "bf16", "skip_provider": True},
        id="shared-w8a8-shared-w2-bf16",
    ),
    # W4A8 packed INT4 + compensation bias.
    pytest.param(
        4,
        dict(SMALL, tokens=16, capacity=32, quant_mode="w4a8"),
        {},
        id="w4a8-packed-int4",
    ),
    pytest.param(
        4,
        dict(SMALL, tokens=6, capacity=32, quant_mode="w4a8", routing="skewed"),
        {},
        id="w4a8-skewed",
    ),
]


@pytest.mark.extra_checks
@pytest.mark.parametrize("ep_size,shape,extra", ACCURACY_CASES)
def test_mega_moe_arch22_accuracy(request, ep_size, shape, extra):
    require_arch22(request, ep_size)
    shape = dict(shape)
    arguments = [
        "--tokens",
        str(shape.pop("tokens")),
        "--capacity",
        str(shape.pop("capacity")),
    ]
    arguments += shape_args(shape)
    for key, value in extra.items():
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                arguments.append(flag)
        else:
            arguments.extend([flag, str(value)])
    result = run_case(arguments, ep_size)
    provider_metrics = result.get("provider_vs_ascendc")
    ref_metrics = result.get("reference_vs_ascendc")
    metrics = provider_metrics or ref_metrics
    assert metrics is not None, f"no accuracy metrics in worker result: {result}"
    ref_info = (
        f" ref_rel_rms={ref_metrics['rel_rms']:.5f}" if ref_metrics is not None else ""
    )
    print(
        f"\n[ACC] ep={ep_size} rows={result['real_rows']}/{result['padded_rows']} "
        f"compact={result['compact_index_eligible']} "
        f"rel_rms={metrics['rel_rms']:.5f} max_abs={metrics['max_abs']:.5f}{ref_info}",
        flush=True,
    )


PERF_CASES = [
    pytest.param(16, dict(PROD, tokens=1, capacity=96), {}, id="perf-prod-ep16-tok1"),
    pytest.param(16, dict(PROD, tokens=6, capacity=96), {}, id="perf-prod-ep16-tok6"),
    pytest.param(16, dict(PROD, tokens=32, capacity=96), {}, id="perf-prod-ep16-tok32"),
    pytest.param(
        16, dict(PROD, tokens=96, capacity=96), {}, id="perf-prod-ep16-full96"
    ),
    pytest.param(
        16,
        dict(PROD, tokens=96, capacity=96, routing="skewed"),
        {},
        id="perf-prod-ep16-skewed96",
    ),
    pytest.param(
        16, dict(PROD, tokens=512, capacity=1024), {}, id="perf-prefill-ep16-tok512"
    ),
    pytest.param(8, dict(SMALL, tokens=32, capacity=96), {}, id="perf-small-ep8-tok32"),
    pytest.param(
        8,
        dict(PROD, tokens=6, capacity=96),
        {"uneven_bs": True},
        id="perf-prod-ep8-uneven-bs",
    ),
]


@pytest.mark.extra_checks
@pytest.mark.parametrize("ep_size,shape,extra", PERF_CASES)
def test_mega_moe_arch22_performance(request, ep_size, shape, extra):
    require_arch22(request, ep_size)
    shape = dict(shape)
    min_speedup = float(os.environ.get("SGL_MEGA_MOE_MIN_SPEEDUP", "0"))
    tokens = shape.pop("tokens")
    capacity = shape.pop("capacity")
    uneven = extra.get("uneven_bs", False)
    arguments = [
        "--tokens",
        str(tokens),
        "--capacity",
        str(capacity),
        "--timing",
        "--warmup",
        os.environ.get("SGL_MEGA_MOE_WARMUP", "10"),
        "--iters",
        os.environ.get("SGL_MEGA_MOE_ITERS", "50"),
        "--min-speedup",
        str(min_speedup),
    ]
    arguments += shape_args(shape)
    if uneven:
        # Old CANN 9.2 A3 offsets depend on bs; only the migrated CompactIndex path
        # supports per-rank uneven bs without padding to capacity.
        arguments += ["--uneven-bs", "--skip-provider"]
    result = run_case(arguments, ep_size)
    new_perf = result["ascendc_perf"]
    if uneven:
        print(
            f"\n[PERF uneven-bs] ep={ep_size} rows/rank={tokens}..{tokens + 2} "
            f"ascendc_median={new_perf['median_us']:.2f}us",
            flush=True,
        )
        return
    old_perf = result["provider_perf"]
    print(
        f"\n[PERF] ep={ep_size} tokens={tokens}/{capacity} compact={result['compact_index_eligible']} "
        f"old_median={old_perf['median_us']:.2f}us new_median={new_perf['median_us']:.2f}us "
        f"speedup={result['speedup_median']:.3f}x (mean {result['speedup_mean']:.3f}x)",
        flush=True,
    )
