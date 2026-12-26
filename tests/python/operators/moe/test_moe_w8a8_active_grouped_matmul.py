"""Accuracy, streaming-tile, and performance tests for moe_w8a8_active_grouped_matmul."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance

perf_shape = [
    (64, 2560, 640, 2560, 128, 12),
    (32, 7168, 1024, 7168, 64, 8),
]


def _pack_zn_5d(weight_ekn: torch.Tensor) -> torch.Tensor:
    num_experts, k_dim, n_dim = weight_ekn.shape
    return (
        weight_ekn.reshape(num_experts, k_dim // 16, 16, n_dim // 32, 32)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
    )


def generate_data(shape, group_list_type, weight_layout):
    total_m, k_dim, k2_dim, n2_dim, num_experts, active_experts = shape
    n13_dim = 2 * k2_dim
    generator = torch.Generator(device="cpu").manual_seed(1234)

    x_cpu = torch.randint(
        -24, 25, (total_m, k_dim), dtype=torch.int8, generator=generator, device="cpu"
    )
    x_scale_cpu = (
        torch.rand(
            (max(total_m, 1),), dtype=torch.float32, generator=generator, device="cpu"
        )
        * 0.02
        + 0.005
    )[:total_m]

    w13_cpu = torch.randint(
        -24,
        25,
        (num_experts, k_dim, n13_dim),
        dtype=torch.int8,
        generator=generator,
        device="cpu",
    )
    w13_scale_cpu = (
        torch.rand(
            (num_experts, n13_dim),
            dtype=torch.float32,
            generator=generator,
            device="cpu",
        )
        * 0.004
        + 0.001
    )
    w2_cpu = torch.randint(
        -24,
        25,
        (num_experts, k2_dim, n2_dim),
        dtype=torch.int8,
        generator=generator,
        device="cpu",
    )
    w2_scale_cpu = (
        torch.rand(
            (num_experts, n2_dim),
            dtype=torch.float32,
            generator=generator,
            device="cpu",
        )
        * 0.004
        + 0.001
    )

    counts = torch.zeros((num_experts,), dtype=torch.int64, device="cpu")
    if active_experts > 0 and total_m > 0:
        chosen = torch.randperm(num_experts, generator=generator, device="cpu")[
            :active_experts
        ]
        chosen, _ = torch.sort(chosen)
        # Reserve padded tail rows when total_m >= active_experts + 4 to exercise unscheduled tail zeroing.
        routed_m = total_m - 3 if total_m >= active_experts + 6 else total_m
        base = routed_m // active_experts
        rem = routed_m - base * active_experts
        for idx, exp_id in enumerate(chosen.tolist()):
            counts[exp_id] = base + (1 if idx < rem else 0)

    group_list_cpu = counts.cumsum(0) if group_list_type == 0 else counts

    if weight_layout == "nz_3d":
        import torch_npu

        w13_npu = torch_npu.npu_format_cast(w13_cpu.to("npu"), 29)
        w2_npu = torch_npu.npu_format_cast(w2_cpu.to("npu"), 29)
    elif weight_layout == "zn_5d":
        w13_npu = _pack_zn_5d(w13_cpu).to("npu")
        w2_npu = _pack_zn_5d(w2_cpu).to("npu")
    else:
        raise ValueError(f"Unknown weight_layout: {weight_layout}")

    return dict(
        x=x_cpu.to("npu"),
        x_scale=x_scale_cpu.to("npu"),
        w13_weight=w13_npu,
        w13_scale=w13_scale_cpu.to("npu"),
        w2_weight=w2_npu,
        w2_scale=w2_scale_cpu.to("npu"),
        group_list=group_list_cpu.to("npu"),
        group_list_type=group_list_type,
    )


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(
            (64, 2560, 640, 2560, 128, 12),
            id="qwen3-5-moe-ep-decode-k2-640",
        ),
        pytest.param(
            (32, 7168, 1024, 7168, 64, 8),
            id="deepseek-v3-tp2-decode-k2-1024",
        ),
        pytest.param(
            (24, 2048, 768, 2048, 128, 10),
            id="qwen3-30b-a3b-ep-decode-k2-768",
        ),
        pytest.param(
            (19, 2048, 512, 2048, 64, 5),
            id="qwen3-moe-decode-tail-k2-512",
        ),
        pytest.param(
            (5, 2560, 160, 2560, 128, 3),
            id="tp4-split-n-small-batch-k2-160",
        ),
        pytest.param(
            (8, 2048, 128, 2048, 32, 0),
            id="edge-all-empty-experts-padded-rows",
        ),
    ],
)
@pytest.mark.parametrize("group_list_type", [1, 0], ids=["gl-count", "gl-cumsum"])
def test_moe_w8a8_active_grouped_matmul(shape, group_list_type):
    from sgl_kernel_npu.operators.moe import moe_w8a8_active_grouped_matmul

    impl, _ = get_test_impls()
    require_test_impl(moe_w8a8_active_grouped_matmul, impl)

    kwargs = generate_data(shape, group_list_type, weight_layout="nz_3d")
    executor = check_accuracy(moe_w8a8_active_grouped_matmul, kwargs=kwargs)
    check_performance(
        executor,
        enable_perf=(shape in perf_shape and group_list_type == 1),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("k2_dim", [256, 320], ids=["k2-256", "k2-320"])
def test_moe_w8a8_active_grouped_matmul_packed_zn_5d(k2_dim):
    from sgl_kernel_npu.operators.moe import moe_w8a8_active_grouped_matmul

    impl, _ = get_test_impls()
    require_test_impl(moe_w8a8_active_grouped_matmul, impl)

    hidden = 2048 if k2_dim == 256 else 2560
    kwargs = generate_data(
        (21, hidden, k2_dim, hidden, 32, 4), group_list_type=1, weight_layout="zn_5d"
    )
    check_accuracy(moe_w8a8_active_grouped_matmul, kwargs=kwargs)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "k2_dim,group_list_type,message",
    [
        (384, 1, "moe_intermediate_size"),
        (512, 2, "group_list_type must be 0"),
    ],
    ids=["unsupported-k2-dim", "invalid-group-list-type"],
)
def test_moe_w8a8_active_grouped_matmul_rejects_invalid_inputs(
    k2_dim, group_list_type, message
):
    from sgl_kernel_npu.operators.moe import moe_w8a8_active_grouped_matmul

    impl, _ = get_test_impls()
    require_test_impl(moe_w8a8_active_grouped_matmul, impl)

    experts, m, k, n2 = 8, 4, 2048, 2048
    n13 = 2 * k2_dim
    x = torch.zeros((m, k), dtype=torch.int8)
    x_scale = torch.ones((m,), dtype=torch.float32)
    w13 = _pack_zn_5d(torch.zeros((experts, k, n13), dtype=torch.int8))
    w13_scale = torch.ones((experts, n13), dtype=torch.float32)
    w2 = _pack_zn_5d(torch.zeros((experts, k2_dim, n2), dtype=torch.int8))
    w2_scale = torch.ones((experts, n2), dtype=torch.float32)
    group_list = torch.zeros((experts,), dtype=torch.int32)

    with pytest.raises(RuntimeError, match=message):
        moe_w8a8_active_grouped_matmul(
            x,
            x_scale,
            w13,
            w13_scale,
            w2,
            w2_scale,
            group_list,
            group_list_type=group_list_type,
            impl=impl,
        )
