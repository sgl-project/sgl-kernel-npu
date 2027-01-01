"""A5 MiniMax M3.1 index Q/K normalization and indexed RoPE tests.

The production rows are target-verify graph shapes captured with TP8. Each
shard has one 128D index Q and one 128D index K; the first 64 features use
NeoX rotary embedding from a packed [cos32 | sin32] cache.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.performance import check_performance

PRODUCTION_ROWS = [
    pytest.param(8, id="minimax-m31-target-verify-rows8"),
    pytest.param(64, id="minimax-m31-target-verify-rows64"),
    pytest.param(256, id="minimax-m31-target-verify-rows256"),
    pytest.param(512, id="minimax-m31-target-verify-rows512"),
]
PERF_ROWS = {512}


def generate_test_data(rows, positions_dtype=torch.int64, max_seq=4096, seed=17):
    # conftest may set the default device to NPU; keep deterministic generation
    # on CPU so the CPU generator is never paired with an NPU allocation.
    with torch.device("cpu"):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        input_tensor = torch.randn(
            rows, 256, generator=generator, dtype=torch.float32
        ).to(torch.bfloat16)
        q_weight = (
            1.0 + torch.randn(128, generator=generator, dtype=torch.float32) * 0.125
        ).to(torch.bfloat16)
        k_weight = (
            1.0 + torch.randn(128, generator=generator, dtype=torch.float32) * 0.125
        ).to(torch.bfloat16)
        inv_frequency = 10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)
        angles = torch.arange(max_seq, dtype=torch.float32)[:, None] * inv_frequency
        cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16)
    return {
        "input_tensor": input_tensor.to("npu"),
        "positions": ((torch.arange(rows) * 17) % max_seq)
        .to(positions_dtype)
        .to("npu"),
        "cos_sin_cache": cache.to("npu"),
        "q_weight": q_weight.to("npu"),
        "k_weight": k_weight.to("npu"),
        "eps": 1e-6,
    }


@pytest.mark.parametrize("rows", PRODUCTION_ROWS)
@pytest.mark.parametrize(
    "positions_dtype",
    [
        pytest.param(torch.int32, id="positions-int32"),
        pytest.param(torch.int64, id="positions-int64"),
    ],
)
def test_split_qk_gemma_rmsnorm_rope_pos_cache(rows, positions_dtype):
    from sgl_kernel_npu.operators.norm import split_qk_gemma_rmsnorm_rope_pos_cache

    case = generate_test_data(rows, positions_dtype)
    snapshot = case["input_tensor"].clone()
    executor = check_accuracy(split_qk_gemma_rmsnorm_rope_pos_cache, kwargs=case)
    torch.testing.assert_close(case["input_tensor"], snapshot, atol=0, rtol=0)
    check_performance(executor, enable_perf=rows in PERF_ROWS)


def test_split_qk_gemma_rmsnorm_rope_pos_cache_clamps_positions():
    from sgl_kernel_npu.operators.norm import split_qk_gemma_rmsnorm_rope_pos_cache

    case = generate_test_data(2, max_seq=32)
    case["positions"].copy_(torch.tensor([-1, 32], device="npu"))
    executor = check_accuracy(split_qk_gemma_rmsnorm_rope_pos_cache, kwargs=case)
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "invalid_input",
    [
        "odd_rows",
        "input_width",
        "input_dtype",
        "positions_count",
        "positions_dtype",
        "cache_width",
        "cache_empty",
        "weight_shape",
        "weight_dtype",
        "epsilon",
    ],
)
def test_split_qk_gemma_rmsnorm_rope_pos_cache_rejects_invalid_input(
    invalid_input,
):
    from sgl_kernel_npu.operators.norm import split_qk_gemma_rmsnorm_rope_pos_cache

    case = generate_test_data(2)
    if invalid_input == "odd_rows":
        case["input_tensor"] = case["input_tensor"][:1]
        case["positions"] = case["positions"][:1]
    elif invalid_input == "input_width":
        case["input_tensor"] = case["input_tensor"][:, :128]
    elif invalid_input == "input_dtype":
        case["input_tensor"] = case["input_tensor"].float()
    elif invalid_input == "positions_count":
        case["positions"] = case["positions"][:1]
    elif invalid_input == "positions_dtype":
        case["positions"] = case["positions"].float()
    elif invalid_input == "cache_width":
        case["cos_sin_cache"] = case["cos_sin_cache"][:, :32]
    elif invalid_input == "cache_empty":
        case["cos_sin_cache"] = case["cos_sin_cache"][:0]
    elif invalid_input == "weight_shape":
        case["q_weight"] = case["q_weight"][:64]
    elif invalid_input == "weight_dtype":
        case["k_weight"] = case["k_weight"].float()
    elif invalid_input == "epsilon":
        case["eps"] = float("inf")
    with pytest.raises((TypeError, ValueError)):
        split_qk_gemma_rmsnorm_rope_pos_cache(**case)


@pytest.mark.extra_checks
def test_split_qk_gemma_rmsnorm_rope_pos_cache_graph_replay():
    from sgl_kernel_npu.operators.norm import split_qk_gemma_rmsnorm_rope_pos_cache

    case = generate_test_data(8)
    executor = check_accuracy(split_qk_gemma_rmsnorm_rope_pos_cache, kwargs=case)
    for _ in range(2):
        executor()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        captured = executor()
    torch.npu.synchronize()
    case["positions"].add_(3)
    graph.replay()
    torch.npu.synchronize()
    if executor.accuracy_checked:
        expected = split_qk_gemma_rmsnorm_rope_pos_cache(**case, impl=executor.impl_ref)
        assert_accuracy(captured, expected)
