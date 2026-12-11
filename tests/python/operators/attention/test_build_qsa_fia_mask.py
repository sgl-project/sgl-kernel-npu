import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

perf_shape = [(32, 512)]


def generate_data(shape, kv_length):
    from sgl_kernel_npu.operators.attention import QSAFIAMaskWorkspace

    rows, topk = shape
    width = (kv_length + 127) // 128 * 128
    visible = torch.arange(kv_length - rows + 1, kv_length + 1, dtype=torch.int32)
    blocks = torch.arange(topk, dtype=torch.int32).repeat(rows, 1)
    # Select the most recent complete blocks, including IDs above 511 in long prompts.
    blocks = visible[:, None] // 4 - 1 - blocks
    # Keep the last row dense: at length 2051 it needs all 512 blocks plus the tail.
    blocks[:-1, 1::2] = -1
    # A padded row opens token zero for FIA but must report selected=False.
    if rows:
        visible[0] = 0
    scratch = QSAFIAMaskWorkspace(
        blocks.device, rows, rows * width, (topk + 8) // 8 * 8
    )
    return blocks, visible, kv_length, width, scratch


@pytest.mark.parametrize(
    "shape,kv_length",
    [
        pytest.param((32, 512), 2051, id="qwen3-8-flash-next-prefill-t32-k512-tail3"),
        pytest.param((4096, 512), 8192, id="qwen3-8-flash-next-full-fia-tile-kv8192"),
        # A second chunk after a 16K prefix hits FIA's scratch limit before its row limit.
        # The 29,666-token KV rounds up to 29,696 columns: 64 MiB fits 2,259 rows.
        pytest.param(
            (2259, 512), 29666, id="qwen3-8-flash-next-attn-dp2-fia-memory-tile"
        ),
        pytest.param((2, 1), 5, id="edge-empty-row-and-one-tail-token"),
        pytest.param((0, 512), 1, id="edge-no-query-rows"),
    ],
)
def test_fia_mask_and_selected_rows(shape, kv_length):
    from sgl_kernel_npu.operators.attention import build_qsa_fia_mask

    args = generate_data(shape, kv_length)
    executor = make_executor(build_qsa_fia_mask, args=args)
    if get_skip_acc_check():
        require_test_impl(build_qsa_fia_mask, executor.impl)
    else:
        require_distinct_impls(build_qsa_fia_mask, executor.impl, executor.impl_ref)
        # Results alias the workspace. Give the reference its own buffers.
        expected = build_qsa_fia_mask(
            *generate_data(shape, kv_length), impl=executor.impl_ref
        )
        args[-1].words.fill_(0)
        args[-1].selected.fill_(True)
        mask, selected = executor()
        assert_accuracy((mask, selected), expected)
        if kv_length == 2051:
            assert not mask[-1, :kv_length].any()
            assert mask[-1, kv_length:].all()
        executor.accuracy_checked = True
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
def test_reject_mask_wider_than_workspace():
    from sgl_kernel_npu.operators.attention import build_qsa_fia_mask

    ids, visible, length, width, workspace = generate_data((2, 1), 5)
    with pytest.raises(ValueError, match="workspace"):
        build_qsa_fia_mask(ids, visible, length, width + 32, workspace)


@pytest.mark.extra_checks
def test_reject_more_than_512_block_ids_per_query():
    from sgl_kernel_npu.operators.attention import build_qsa_fia_mask

    args = generate_data((1, 513), 2052)
    with pytest.raises(ValueError, match="512 block IDs per query"):
        build_qsa_fia_mask(*args)
