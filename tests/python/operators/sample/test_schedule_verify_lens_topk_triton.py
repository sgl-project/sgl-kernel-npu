from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(8, 6)]


@dataclass
class ScheduleConfig:
    gamma: int
    min_verify_len: int = 1
    survival_eps: float = 1e-6
    max_verify_len: int = 0

    def resolved_max_verify_len(self):
        return self.max_verify_len or self.gamma + 1


def generate_data(rows, gamma, dtype, case):
    if case == "ties":
        return torch.ones((rows, gamma), dtype=dtype)
    if case == "strided":
        return torch.rand((rows, gamma * 2), dtype=dtype)[:, ::2]
    if case == "offset":
        return torch.rand(rows * gamma + 1, dtype=dtype)[1:].view(rows, gamma)
    return torch.rand((rows, gamma), dtype=dtype)


@pytest.mark.parametrize(
    "rows,gamma,budget,case",
    [
        # DSpark draft block size 6 and verify length 7; batch is an example.
        pytest.param(8, 6, 16, "random", id="dspark-draft6-verify7-b8"),
        pytest.param(2, 6, 3, "ties", id="equal-probability-order"),
        pytest.param(8, 6, 0, "random", id="zero-budget"),
    ],
)
def test_schedule_verify_lens(rows, gamma, budget, case):
    from sgl_kernel_npu.operators.sample import schedule_verify_lens_topk_triton

    torch.manual_seed(42)
    confidence = generate_data(rows, gamma, torch.float32, case)
    kwargs = dict(confidence=confidence, budget=budget, cfg=ScheduleConfig(gamma))
    executor = check_accuracy(schedule_verify_lens_topk_triton, kwargs=kwargs)
    if case == "ties":
        assert torch.equal(executor(), torch.tensor([3, 2], dtype=torch.int32))
    elif budget == 0:
        assert torch.equal(executor(), torch.ones(rows, dtype=torch.int32))
    check_performance(
        executor, enable_perf=(rows, gamma) in perf_shape and budget == 16
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cached_launchers_use_current_inputs_and_parameters(dtype):
    from sgl_kernel_npu.operators.sample import schedule_verify_lens_topk_triton

    cfg = ScheduleConfig(6)
    for budget in (0, 1, 2, 16, 17, 256, 2**40, -1, 1):
        for eps in (0.0, 0.5, 1.0):
            cfg.survival_eps = eps
            # New data and pointers must not reuse the tensors from cache fill.
            confidence = generate_data(8, 6, dtype, "strided")
            actual = schedule_verify_lens_topk_triton(
                confidence=confidence, budget=budget, cfg=cfg
            )
            expected = schedule_verify_lens_topk_triton(
                confidence=confidence.cpu(), budget=budget, cfg=cfg, impl="torch_native"
            )
            assert torch.equal(actual.cpu(), expected)


def test_cached_launchers_graph_replay_and_alignment():
    from sgl_kernel_npu.operators.sample import schedule_verify_lens_topk_triton

    # Contiguous, but offset by one FP32 element from an aligned allocation.
    confidence = generate_data(8, 6, torch.float32, "offset")
    for cfg in (ScheduleConfig(6), ScheduleConfig(6, 0, 0.5, 3)):
        kwargs = dict(confidence=confidence, budget=1, cfg=cfg)
        schedule_verify_lens_topk_triton(**kwargs)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = schedule_verify_lens_topk_triton(**kwargs)
        for value in (0.0, 1.0):
            confidence.fill_(value)
            graph.replay()
            expected = schedule_verify_lens_topk_triton(
                confidence=confidence.cpu(), budget=1, cfg=cfg, impl="torch_native"
            )
            assert torch.equal(actual.cpu(), expected)


def _compiled_kernel_count(kernel) -> int:
    if hasattr(kernel, "device_caches"):
        return sum(len(entry[0]) for entry in kernel.device_caches.values())
    return sum(len(entries) for entries in kernel.cache.values())


@pytest.mark.parametrize(
    "rows,gamma,max_len,budgets",
    [
        pytest.param(0, 6, 7, (0, 4), id="empty-batch"),
        pytest.param(4, 0, 1, (0, 4), id="zero-cols"),
        pytest.param(1, 5, 6, (0, 1, 3, 5, 10), id="dflash-b6-single"),
        pytest.param(7, 9, 10, (0, 1, 8, 30, 100), id="dflash-b10-ragged"),
        pytest.param(24, 8, 8, (0, 1, 16, 127, 128, 129, 192, 512), id="multi-tile"),
        pytest.param(6, 15, 12, (0, 3, 18, 72, 120), id="dflash-b16-capped-maxlen"),
    ],
)
def test_schedule_verify_lens_parity_varied_shapes_and_edge_cases(
    rows, gamma, max_len, budgets
):
    from sgl_kernel_npu.operators.sample import schedule_verify_lens_topk_triton

    torch.manual_seed(123)
    confidence = torch.rand((rows, gamma), dtype=torch.float32)
    cfg = ScheduleConfig(gamma=gamma, min_verify_len=1, max_verify_len=max_len)
    for budget in budgets:
        actual = schedule_verify_lens_topk_triton(
            confidence=confidence, budget=budget, cfg=cfg, impl="triton"
        )
        expected = schedule_verify_lens_topk_triton(
            confidence=confidence.cpu(), budget=budget, cfg=cfg, impl="torch_native"
        )
        assert actual.dtype == torch.int32
        assert torch.equal(actual.cpu(), expected)


def test_schedule_verify_lens_deterministic_ties_and_eps_boundary():
    from sgl_kernel_npu.operators.sample import schedule_verify_lens_topk_triton

    # Exact dyadic floats ensure identical float32 survival across both
    # same-position ties and cross-position ties (0.5 * 0.5 == 0.25) and hit
    # the exact survival_eps boundary.
    cases = [
        (
            torch.tensor(
                [
                    [0.5, 0.5, 1.0, 1.0],
                    [0.25, 1.0, 1.0, 1.0],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.25, 0.5, 1.0, 1.0],
                ],
                dtype=torch.float32,
            ),
            0.25,
        ),
        (
            torch.full((6, 8), 0.5, dtype=torch.float32),
            1e-6,
        ),
        (
            torch.zeros((4, 6), dtype=torch.float32),
            1e-6,
        ),
    ]
    for confidence, eps in cases:
        rows, gamma = confidence.shape
        cfg = ScheduleConfig(gamma=gamma, min_verify_len=1, survival_eps=eps)
        for budget in (
            0,
            1,
            2,
            3,
            5,
            7,
            rows * gamma - 1,
            rows * gamma,
            rows * gamma + 8,
        ):
            actual = schedule_verify_lens_topk_triton(
                confidence=confidence, budget=budget, cfg=cfg, impl="triton"
            )
            expected = schedule_verify_lens_topk_triton(
                confidence=confidence.cpu(),
                budget=budget,
                cfg=cfg,
                impl="torch_native",
            )
            assert torch.equal(actual.cpu(), expected)


def test_schedule_verify_lens_zero_recompile_across_dynamic_shapes():
    from sgl_kernel_npu.implementation.triton.sample import (
        schedule_verify_lens_topk as impl_mod,
    )
    from sgl_kernel_npu.operators.sample import schedule_verify_lens_topk_triton

    kernels = (
        impl_mod._schedule_topk_prep_kernel,
        impl_mod._schedule_topk_selected_extra_kernel,
        impl_mod._schedule_topk_finalize_kernel,
    )

    torch.manual_seed(7)
    # Warm up all three kernels once inside the G_P2=8 bucket.
    warm_conf = torch.rand((2, 6), dtype=torch.float32)
    warm_cfg = ScheduleConfig(gamma=6, min_verify_len=1, max_verify_len=7)
    schedule_verify_lens_topk_triton(
        confidence=warm_conf, budget=4, cfg=warm_cfg, impl="triton"
    )
    before = tuple(_compiled_kernel_count(k) for k in kernels)
    assert all(count >= 1 for count in before)

    # Varying num_requests (including ==1, non-div-16, div-16, and n > BLOCK_CP),
    # gamma/cols within G_P2=8, budget, min_verify_len, max_len, and survival_eps
    # must reuse the compiled kernels with zero recompilation.
    for rows in (1, 3, 8, 16, 24):
        for gamma, max_len in ((5, 6), (6, 7), (8, 6)):
            conf = torch.rand((rows, gamma), dtype=torch.float32)
            for min_len in (0, 1, 2):
                for eps in (0.0, 1e-6, 0.5):
                    cfg = ScheduleConfig(
                        gamma=gamma,
                        min_verify_len=min_len,
                        survival_eps=eps,
                        max_verify_len=max_len,
                    )
                    for budget in (1, 3, 16, 64, 512):
                        actual = schedule_verify_lens_topk_triton(
                            confidence=conf, budget=budget, cfg=cfg, impl="triton"
                        )
                        expected = schedule_verify_lens_topk_triton(
                            confidence=conf.cpu(),
                            budget=budget,
                            cfg=cfg,
                            impl="torch_native",
                        )
                        assert torch.equal(actual.cpu(), expected)

    after = tuple(_compiled_kernel_count(k) for k in kernels)
    assert after == before, (
        f"Unexpected Triton recompilation: before={before}, after={after}"
    )
