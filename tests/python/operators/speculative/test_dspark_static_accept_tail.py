"""Tests for dspark_static_accept_tail: accuracy, sentinels, relay, and perf."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import require_test_impl
from tests.python.utils.performance import check_performance

_SENTINEL = -993
_PERF_SHAPES = {(8, 4), (8, 6)}
_MUTABLE_KWARGS_BASE = (
    "correct_len_out",
    "bonus_out",
    "cap_trim_lens_out",
    "commit_lens_out",
    "new_seq_lens_out",
    "out_tokens_out",
    "gated_commit_lens_out",
)
_MUTABLE_KWARGS_EXTRAS = (
    "block_accept_lens_out",
    "future_seq_lens_out",
    "future_tokens_out",
)


def generate_test_data(
    bs,
    stride,
    *,
    device=None,
    input_dtype=torch.int64,
    simulated=None,
    gate=1,
    extras=True,
    sampled_parts=False,
):
    if device is None:
        device = torch.get_default_device()
    capacity = bs + 3
    token_base = 2**40 if input_dtype == torch.int64 else 1000
    target = torch.arange(bs * stride, dtype=input_dtype).view(bs, stride) + token_base
    cand_storage = torch.full((bs, stride + 2), -1, dtype=input_dtype, device=device)
    candidates = cand_storage[:, :stride]
    if bs > 0:
        candidates[:, 0] = 42
        candidates[:, 1:] = target[:, :-1].to(device)
        for row in range(bs):
            count = row % stride
            if count < stride - 1:
                candidates[row, count + 1] += 1
    seq_lens = torch.arange(bs, dtype=input_dtype) + 4096
    verify_lens = torch.arange(bs, dtype=input_dtype) % (stride + 1)
    req_ids = torch.arange(bs, dtype=input_dtype) * 2

    outputs = {
        name: torch.full((capacity,), _SENTINEL, dtype=dtype, device=device)
        for name, dtype in (
            ("correct_len_out", input_dtype),
            ("bonus_out", torch.int64),
            ("cap_trim_lens_out", torch.int32),
            ("commit_lens_out", torch.int32),
            ("new_seq_lens_out", torch.int64),
            ("gated_commit_lens_out", torch.int32),
            ("block_accept_lens_out", torch.int32),
        )
    }
    token_storage = torch.full(
        (capacity, stride + 2), _SENTINEL, dtype=torch.int64, device=device
    )
    outputs["out_tokens_out"] = token_storage[:, :stride]
    future_seq = torch.full((bs * 2 + 3,), _SENTINEL, dtype=torch.int64, device=device)
    future_token = torch.full_like(future_seq, _SENTINEL)
    if not extras:
        outputs.pop("block_accept_lens_out")

    kwargs = dict(
        candidates=candidates,
        target_predict=target.flatten().to(device),
        seq_lens=seq_lens.to(device),
        verify_lens=verify_lens.to(device),
        gate=torch.tensor([gate], dtype=torch.int32, device=device),
        simulated_correct_len=(
            torch.tensor([simulated], dtype=input_dtype, device=device)
            if simulated is not None
            else None
        ),
        **outputs,
    )
    if extras:
        kwargs.update(
            req_pool_indices=req_ids.to(device),
            future_seq_lens_out=future_seq,
            future_tokens_out=future_token,
        )
    if sampled_parts:
        # Tied partition maxima must select the smaller token ID, independently
        # of the target argmax used for acceptance length.
        kwargs["bonus_parts"] = (
            torch.tensor([[1.0, 5.0, 5.0, 0.0]], device=device)
            .expand(bs, -1)
            .contiguous(),
            (torch.arange(bs)[:, None] + torch.tensor([[9, 3, 2, 4]])).int().to(device),
            1000,
        )
    meta = {
        "target": target,
        "candidates": candidates.cpu(),
        "cand_storage": cand_storage,
        "seq_lens": seq_lens,
        "verify_lens": verify_lens,
        "req_ids": req_ids,
        "token_storage": token_storage,
        "future_seq": future_seq,
        "future_token": future_token,
        "outputs": outputs,
    }
    return kwargs, meta


@pytest.mark.parametrize(
    "input_dtype", [torch.int64, torch.int32], ids=["int64", "int32"]
)
@pytest.mark.parametrize(
    "bs,stride",
    [
        pytest.param(1, 1, id="single-anchor-only"),
        pytest.param(4, 4, id="dspark-static-b4-t4"),
        pytest.param(8, 4, id="dspark-static-b8-t4"),
        pytest.param(8, 6, id="dspark-static-b8-t6"),
    ],
)
def test_dspark_static_accept_tail(bs, stride, input_dtype):
    from sgl_kernel_npu.operators.speculative import dspark_static_accept_tail

    kwargs, _ = generate_test_data(bs, stride, input_dtype=input_dtype)
    mutable_kwargs = _MUTABLE_KWARGS_BASE + _MUTABLE_KWARGS_EXTRAS
    executor = check_accuracy(
        dspark_static_accept_tail,
        kwargs=kwargs,
        mutable_kwargs=mutable_kwargs,
    )
    check_performance(
        executor,
        enable_perf=(input_dtype == torch.int64 and (bs, stride) in _PERF_SHAPES),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("backend", ["triton", "torch_native"])
@pytest.mark.parametrize(
    "input_dtype", [torch.int64, torch.int32], ids=["int64", "int32"]
)
@pytest.mark.parametrize("simulated", [None, 0, 3], ids=["greedy", "sim0", "sim3"])
@pytest.mark.parametrize("gate", [0, 1], ids=["gate0", "gate1"])
@pytest.mark.parametrize("extras", [False, True], ids=["base", "with-relay"])
def test_dspark_static_accept_tail_contract(
    backend, input_dtype, simulated, gate, extras
):
    from sgl_kernel_npu.operators.speculative import dspark_static_accept_tail

    require_test_impl(dspark_static_accept_tail, backend)
    bs, stride = 8, 4
    kwargs, meta = generate_test_data(
        bs,
        stride,
        input_dtype=input_dtype,
        simulated=simulated,
        gate=gate,
        extras=extras,
    )
    dspark_static_accept_tail(**kwargs, impl=backend)

    expected_future_seq = torch.full_like(meta["future_seq"], _SENTINEL, device="cpu")
    expected_future_token = torch.full_like(
        meta["future_token"], _SENTINEL, device="cpu"
    )
    for row in range(bs):
        correct = row % stride if simulated is None else simulated
        bonus = int(meta["target"][row, correct])
        expected = dict(
            correct_len_out=correct,
            bonus_out=bonus,
            cap_trim_lens_out=0,
            commit_lens_out=correct + 1,
            new_seq_lens_out=int(meta["seq_lens"][row]) + correct + 1,
            gated_commit_lens_out=min(correct + 1, int(meta["verify_lens"][row]))
            * gate,
        )
        if extras:
            expected["block_accept_lens_out"] = correct + 1
        for name, value in expected.items():
            assert int(meta["outputs"][name][row].cpu()) == value, (row, name)
        tokens = meta["candidates"][row, 1 : correct + 1].tolist()
        tokens += [bonus] + [0] * (stride - correct - 1)
        assert meta["outputs"]["out_tokens_out"][row].cpu().tolist() == tokens
        if extras:
            expected_future_seq[int(meta["req_ids"][row])] = expected[
                "new_seq_lens_out"
            ]
            expected_future_token[int(meta["req_ids"][row])] = bonus

    for value in meta["outputs"].values():
        assert bool((value[bs:].cpu() == _SENTINEL).all())
    assert kwargs["candidates"].stride(0) == stride + 2
    assert bool((meta["cand_storage"][:, stride:].cpu() == -1).all())
    assert bool((meta["token_storage"][:, stride:].cpu() == _SENTINEL).all())
    if extras:
        torch.testing.assert_close(meta["future_seq"].cpu(), expected_future_seq)
        torch.testing.assert_close(meta["future_token"].cpu(), expected_future_token)


@pytest.mark.extra_checks
@pytest.mark.parametrize("backend", ["triton", "torch_native"])
def test_dspark_static_accept_tail_partial_bonus_and_empty_batch(backend):
    from sgl_kernel_npu.operators.speculative import dspark_static_accept_tail

    require_test_impl(dspark_static_accept_tail, backend)
    for simulated in (None, 0, 3):
        kwargs, meta = generate_test_data(
            8, 4, simulated=simulated, gate=0, extras=True, sampled_parts=True
        )
        dspark_static_accept_tail(**kwargs, impl=backend)
        for row in range(8):
            assert int(meta["outputs"]["bonus_out"][row].cpu()) == row + 2

    empty_kwargs, empty_meta = generate_test_data(0, 4, extras=True)
    dspark_static_accept_tail(**empty_kwargs, impl=backend)
    for value in empty_meta["outputs"].values():
        assert bool((value.cpu() == _SENTINEL).all())


@pytest.mark.extra_checks
@pytest.mark.parametrize("backend", ["triton", "torch_native"])
@pytest.mark.parametrize("invalid", ["missing", "short", "strided"])
def test_dspark_static_accept_tail_invalid_relay_raises(backend, invalid):
    from sgl_kernel_npu.operators.speculative import dspark_static_accept_tail

    require_test_impl(dspark_static_accept_tail, backend)
    kwargs, _ = generate_test_data(3, 4, device="cpu", extras=True)
    if invalid == "missing":
        kwargs.pop("future_tokens_out")
    elif invalid == "short":
        kwargs["req_pool_indices"] = kwargs["req_pool_indices"][:-1]
    else:
        kwargs["req_pool_indices"] = torch.arange(6)[::2]

    with pytest.raises(ValueError):
        dspark_static_accept_tail(**kwargs, impl=backend)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "invalid",
    ["short_target", "wrong_bonus_dtype", "wrong_gate_dtype", "non_pow2_nsplit"],
)
def test_dspark_static_accept_tail_triton_validation_raises(invalid):
    from sgl_kernel_npu.operators.speculative import dspark_static_accept_tail

    require_test_impl(dspark_static_accept_tail, "triton")
    kwargs, _ = generate_test_data(3, 4, device="cpu", extras=False)
    if invalid == "short_target":
        kwargs["target_predict"] = kwargs["target_predict"][:-1]
    elif invalid == "wrong_bonus_dtype":
        kwargs["bonus_out"] = kwargs["bonus_out"].to(torch.int32)
    elif invalid == "wrong_gate_dtype":
        kwargs["gate"] = kwargs["gate"].to(torch.int64)
    else:
        kwargs["bonus_parts"] = (
            torch.zeros((3, 3), dtype=torch.float32),
            torch.zeros((3, 3), dtype=torch.int32),
            1000,
        )

    with pytest.raises(ValueError):
        dspark_static_accept_tail(**kwargs, impl="triton")
