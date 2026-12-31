"""Accuracy, boundary and graph replay checks for append_window_to_topk.

Production geometry follows ERNIE 5.5 Flash MLA-DSA: top-k 2048, sliding
window 128, page size 64, alignment 128, so the fixed output width is 2176.
Default cases cover paged production rows, ragged production, a non-power-of-two
page size, an all-padding row edge, and a large tiled fill/window edge; remaining
shapes, layouts, validation, and graph checks are supplementary and marked
``extra_checks``.
"""

import random

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.attention import append_window_to_topk

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

MAIN = {
    "topk": 2048,
    "window": 128,
    "page_size": 64,
    "alignment": 128,
}

# Production decode row count T=1 and batched prefill T=128.
PERF_ROWS = {1, 128}

MAIN_ROWS = [
    1,
    2,
    3,
    4,
    7,
    8,
    16,
    32,
    64,
    127,
    128,
    256,
    512,
    513,
    1024,
    2048,
    4096,
    8192,
]
DEFAULT_MAIN_PAIRS = {(1, "mixed"), (128, "mixed")}


def generate_data(
    rows,
    seq_lengths,
    *,
    topk=2048,
    window=128,
    page_size=64,
    alignment=128,
    page_row_map=None,
    ragged=False,
    ragged_base=0,
    page_mode="contiguous",
    large_page_id=0,
    page_row_stride=False,
    topk_row_stride=False,
    seed=0,
):
    """Build legal paged or ragged inputs for ``append_window_to_topk``.

    ``rows`` is the padded query-row count T, ``len(seq_lengths)`` the live row
    count M. ``page_row_map`` maps each live query row to a page-table row and
    defaults to the identity mapping.
    """
    live_rows = len(seq_lengths)
    max_len = max(seq_lengths, default=0)
    num_pages = max(1, (max(max_len, 1) + page_size - 1) // page_size)
    if page_row_map is None:
        table_rows = max(live_rows, 1)
        page_rows = None
    else:
        table_rows = max(page_row_map) + 1
        page_rows = torch.tensor(page_row_map, dtype=torch.int32)
        if page_rows.numel() != live_rows:
            raise ValueError("page_row_map must have one entry per live row")

    torch.manual_seed(seed)
    if page_mode == "contiguous":
        physical = (
            torch.arange(table_rows * num_pages, dtype=torch.int64).reshape(
                table_rows, num_pages
            )
            + large_page_id
        )
    elif page_mode == "random":
        physical = (
            torch.randperm(table_rows * num_pages).reshape(table_rows, num_pages)
            + large_page_id
        )
    elif page_mode == "reversed":
        physical = (
            torch.arange(table_rows * num_pages, dtype=torch.int64)
            .reshape(table_rows, num_pages)
            .flip(1)
            + large_page_id
        )
    else:
        raise ValueError(f"Unknown page_mode: {page_mode}")
    page_table = physical.to(torch.int32)
    if page_row_stride:
        backing = torch.empty((table_rows * 2, num_pages), dtype=torch.int32)
        backing[::2] = page_table
        page_table = backing[::2]

    topk_slots = torch.randint(
        0, 1 << 20, (rows, topk), dtype=torch.int32, device="cpu"
    )
    if topk_row_stride:
        backing = torch.empty((rows * 2, topk), dtype=torch.int32)
        backing[::2] = topk_slots
        topk_slots = backing[::2]

    seq_lens = torch.tensor(seq_lengths, dtype=torch.int32)
    if ragged:
        offsets = [ragged_base + index * (max_len + 7) for index in range(live_rows)]
        ragged_offsets = torch.tensor(offsets, dtype=torch.int32)
    else:
        ragged_offsets = None

    inputs = (
        topk_slots.npu(),
        seq_lens.npu(),
        page_table.npu(),
    )
    kwargs = {
        "window": window,
        "page_size": page_size,
        "alignment": alignment,
        "page_rows": page_rows.npu() if page_rows is not None else None,
        "ragged_offsets": (
            ragged_offsets.npu() if ragged_offsets is not None else None
        ),
    }
    return inputs, kwargs


def run_case(rows, seq_lengths, *, perf=False, **generator_kwargs):
    inputs, kwargs = generate_data(rows, seq_lengths, **generator_kwargs)
    executor = check_accuracy(append_window_to_topk, args=inputs, kwargs=kwargs)
    check_performance(executor, enable_perf=perf)
    return executor


def _seeded_lengths(rows, mode):
    """Generate deterministic lengths: short <=256, long 1..32768, or boundaries."""
    rng = random.Random(rows)
    if mode == "short":
        return [rng.randint(0, 256) for _ in range(rows)]
    if mode == "long":
        return [rng.randint(1, 32768) for _ in range(rows)]
    if mode == "mixed":
        return [rng.choice([0, 1, 127, 128, 129, 200, 2176, 8192]) for _ in range(rows)]
    raise ValueError(f"Unknown length mode: {mode}")


@pytest.mark.parametrize(
    "rows,mode",
    [
        pytest.param(1, "mixed", id="production-decode-t1-mixed"),
        pytest.param(128, "mixed", id="production-batch-t128-mixed"),
    ],
)
def test_main_path(rows, mode):
    run_case(
        rows,
        _seeded_lengths(rows, mode),
        perf=rows in PERF_ROWS,
        **MAIN,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "rows,mode",
    [
        pytest.param(
            rows,
            mode,
            id=f"rows{rows}-{mode}-lengths",
        )
        for rows in MAIN_ROWS
        for mode in ("short", "long", "mixed")
        if (rows, mode) not in DEFAULT_MAIN_PAIRS
    ],
)
def test_main_path_extra(rows, mode):
    run_case(rows, _seeded_lengths(rows, mode), **MAIN)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "seq_len,prefix_len,window_len",
    [
        pytest.param(0, 0, 0, id="seq0-zero-length"),
        pytest.param(1, 0, 1, id="seq1-single-window-token"),
        pytest.param(127, 0, 127, id="seq127-window-minus-one"),
        pytest.param(128, 0, 128, id="seq128-window-full"),
        pytest.param(129, 1, 128, id="seq129-window-plus-one"),
        pytest.param(200, 72, 128, id="seq200-partial-topk-plus-window"),
        pytest.param(2048, 1920, 128, id="seq2048-full-topk-plus-window"),
        pytest.param(2175, 2047, 128, id="seq2175-output-width-minus-one"),
        pytest.param(2176, 2048, 128, id="seq2176-output-width-full"),
        pytest.param(2177, 2048, 128, id="seq2177-output-width-plus-one"),
        pytest.param(32768, 2048, 128, id="seq32768-topk-saturated"),
    ],
)
def test_seq_len_boundaries(seq_len, prefix_len, window_len):
    executor = run_case(len([seq_len]), [seq_len], **MAIN)
    if not get_skip_acc_check():
        out, lengths = executor()
        assert lengths.tolist() == [prefix_len + window_len]
        assert out.shape == (1, 2176)
        assert out[0, prefix_len + window_len :].eq(-1).all()


@pytest.mark.extra_checks
def test_padding_rows():
    lengths = [0, 1, 127, 128, 129, 200, 2048, 2176]
    executor = run_case(32, lengths, **MAIN)
    if not get_skip_acc_check():
        out, lengths_out = executor()
        assert out.shape == (32, 2176)
        assert lengths_out[8:].eq(0).all()
        assert out[8:].eq(-1).all()
        assert lengths_out[:8].tolist() == [0, 1, 127, 128, 129, 200, 2048, 2176]


def test_all_padding_rows():
    """Empty seq_lens (all graph-padding rows) must return an all -1 result."""
    executor = run_case(8, [], **MAIN)
    if not get_skip_acc_check():
        out, lengths = executor()
        assert out.shape == (8, 2176)
        assert out.eq(-1).all()
        assert lengths.eq(0).all()


@pytest.mark.extra_checks
def test_empty_input():
    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl, _ = get_test_impls()
    require_test_impl(append_window_to_topk, impl)
    inputs, kwargs = generate_data(0, [], **MAIN)
    out, lengths = append_window_to_topk(*inputs, **kwargs, impl=impl)
    assert out.shape == (0, 2176)
    assert lengths.shape == (0,)
    assert out.dtype == torch.int32 and lengths.dtype == torch.int32
    assert out.is_contiguous() and lengths.is_contiguous()
    assert out.device.type == "npu" and lengths.device.type == "npu"


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "seq_lengths,page_mode,page_row_map,large_page_id",
    [
        pytest.param([1000] * 8, "contiguous", None, 0, id="contiguous-pages"),
        pytest.param([1000] * 8, "random", None, 0, id="random-pages"),
        pytest.param([1000] * 8, "reversed", None, 0, id="reversed-pages"),
        pytest.param(
            [1000] * 8,
            "contiguous",
            None,
            1_000_000,
            id="large-physical-page-id",
        ),
        pytest.param(
            [1000] * 8,
            "contiguous",
            [0, 0, 0, 0, 1, 1, 1, 1],
            0,
            id="shared-page-rows",
        ),
        pytest.param(
            [872 + 64 + 31] * 8, "contiguous", None, 0, id="window-starts-mid-page"
        ),
        pytest.param([1024] * 8, "contiguous", None, 0, id="window-two-pages"),
        pytest.param(
            [872 + 128 + 63] * 8, "contiguous", None, 0, id="window-three-pages"
        ),
    ],
)
def test_page_table_layouts(seq_lengths, page_mode, page_row_map, large_page_id):
    run_case(
        16,
        seq_lengths,
        perf=False,
        page_mode=page_mode,
        page_row_map=page_row_map,
        large_page_id=large_page_id,
        **MAIN,
    )


@pytest.mark.extra_checks
def test_page_rows_none_matches_identity():
    """Omitting page_rows must match an explicit identity row map."""
    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl, _ = get_test_impls()
    require_test_impl(append_window_to_topk, impl)
    inputs, kwargs = generate_data(12, [700] * 12, **MAIN)
    assert kwargs["page_rows"] is None
    table_rows = inputs[2].shape[0]
    identity = torch.arange(table_rows, dtype=torch.int32).npu()
    reference = append_window_to_topk(*inputs, **kwargs, impl=impl)
    actual = append_window_to_topk(
        *inputs, **{**kwargs, "page_rows": identity}, impl=impl
    )
    assert_accuracy(actual, reference)


@pytest.mark.parametrize(
    "lengths,ragged_base",
    [
        pytest.param([1000] * 8, 12345, id="ragged-production-t8-offset-base"),
    ],
)
def test_ragged_mode(lengths, ragged_base):
    run_case(
        len(lengths),
        lengths,
        ragged=True,
        ragged_base=ragged_base,
        **MAIN,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("ragged_base", [0, 12345], ids=["base0", "base12345"])
@pytest.mark.parametrize(
    "lengths",
    [
        pytest.param(
            [0, 1, 127, 128, 129, 200, 2048, 32768],
            id="boundary-lengths-t8",
        ),
        pytest.param([1000] * 4, id="same-request-rows-t4"),
    ],
)
def test_ragged_mode_extra(ragged_base, lengths):
    run_case(
        len(lengths),
        lengths,
        ragged=True,
        ragged_base=ragged_base,
        **MAIN,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("rows", sorted(PERF_ROWS), ids=["rows1", "rows128"])
def test_ragged_performance_shapes(rows):
    lengths = [min(4096, (index * 37) % 4097) for index in range(rows)]
    run_case(rows, lengths, ragged=True, ragged_base=777, perf=True, **MAIN)


@pytest.mark.extra_checks
def test_ragged_wins_over_page_rows():
    lengths = [10, 300, 1000, 4096]
    inputs, kwargs = generate_data(
        8,
        lengths,
        ragged=True,
        ragged_base=777,
        page_row_map=[0, 0, 0, 0],
        **MAIN,
    )
    # A deliberately unrelated page table proves the ragged offsets win.
    garbage = torch.full((1, 1), 999_999, dtype=torch.int32).npu()
    inputs = (inputs[0], inputs[1], garbage)
    executor = check_accuracy(append_window_to_topk, args=inputs, kwargs=kwargs)
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "topk,window,page_size,alignment",
    [
        pytest.param(
            4096,
            4096,
            64,
            128,
            id="edge-tiled-fill-and-window-width-8192",
        ),
    ],
)
def test_general_parameters(topk, window, page_size, alignment):
    run_case(
        7,
        [0, 1, 5, 63, 64, 65, 1000],
        topk=topk,
        window=window,
        page_size=page_size,
        alignment=alignment,
    )


@pytest.mark.parametrize(
    "page_size,page_mode",
    [
        pytest.param(24, "contiguous", id="page-size-24-contiguous"),
        pytest.param(48, "random", id="page-size-48-random"),
    ],
)
def test_non_power_of_two_page_size(page_size, page_mode):
    """Exercise the non-power-of-two page_size division/remainder path."""
    run_case(
        9,
        [0, 1, 23, 24, 25, 47, 200, 1000, 5176],
        topk=2048,
        window=128,
        page_size=page_size,
        alignment=128,
        page_mode=page_mode,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "topk,window,page_size,alignment",
    [
        pytest.param(128, 32, 16, 32, id="small-width-unaligned-page"),
        pytest.param(512, 64, 64, 64, id="medium-width"),
        pytest.param(1024, 256, 128, 128, id="wide-window"),
        pytest.param(100, 50, 16, 64, id="unaligned-output-width"),
        pytest.param(2048, 32, 16, 32, id="main-topk-narrow-window"),
        pytest.param(32768, 4096, 64, 128, id="edge-large-topk-32768-tiled"),
    ],
)
def test_general_parameters_extra(topk, window, page_size, alignment):
    run_case(
        7,
        [0, 1, 5, 63, 64, 65, 1000],
        topk=topk,
        window=window,
        page_size=page_size,
        alignment=alignment,
    )


@pytest.mark.extra_checks
def test_non_contiguous_row_stride():
    inputs, kwargs = generate_data(
        9,
        [0, 1, 128, 129, 1000, 2176],
        page_row_stride=True,
        topk_row_stride=True,
        **MAIN,
    )
    topk_slots, seq_lens, page_table = inputs
    assert topk_slots.stride(1) == 1 and page_table.stride(1) == 1
    assert not topk_slots.is_contiguous() and not page_table.is_contiguous()
    executor = check_accuracy(append_window_to_topk, args=inputs, kwargs=kwargs)
    check_performance(executor, enable_perf=False)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("paged", id="paged-with-page-rows"),
        pytest.param("ragged", id="ragged-with-offsets"),
    ],
)
def test_inputs_not_modified(mode):
    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl, _ = get_test_impls()
    require_test_impl(append_window_to_topk, impl)
    gen_kwargs = (
        {"ragged": True, "ragged_base": 128}
        if mode == "ragged"
        else {"page_row_map": [0, 1, 2, 3, 4, 5]}
    )
    inputs, kwargs = generate_data(
        8, [0, 1, 128, 129, 1000, 2176], **gen_kwargs, **MAIN
    )
    snapshots = [tensor.clone() for tensor in inputs]
    extra = [
        kwargs["page_rows"],
        kwargs["ragged_offsets"],
    ]
    extra_snapshots = [
        tensor.clone() if tensor is not None else None for tensor in extra
    ]
    append_window_to_topk(*inputs, **kwargs, impl=impl)
    for tensor, snapshot in zip(inputs, snapshots):
        assert torch.equal(tensor, snapshot)
    for tensor, snapshot in zip(extra, extra_snapshots):
        if tensor is not None:
            assert torch.equal(tensor, snapshot)


@pytest.mark.extra_checks
def test_invalid_inputs():
    inputs, kwargs = generate_data(4, [1, 2, 3, 4], **MAIN)
    topk_slots, seq_lens, page_table = inputs
    with pytest.raises(TypeError, match="topk_slots must be a torch.Tensor"):
        append_window_to_topk([[0, 1]], seq_lens, page_table, **kwargs)
    with pytest.raises(TypeError, match="seq_lens must be a torch.Tensor"):
        append_window_to_topk(topk_slots, [1, 2, 3, 4], page_table, **kwargs)
    with pytest.raises(TypeError, match="page_table must be a torch.Tensor"):
        append_window_to_topk(topk_slots, seq_lens, [[0]], **kwargs)
    with pytest.raises(TypeError, match="page_rows must be a torch.Tensor"):
        append_window_to_topk(
            topk_slots, seq_lens, page_table, **{**kwargs, "page_rows": [0, 1, 2, 3]}
        )
    with pytest.raises(TypeError, match="ragged_offsets must be a torch.Tensor"):
        append_window_to_topk(
            topk_slots,
            seq_lens,
            page_table,
            **{**kwargs, "ragged_offsets": [0, 1, 2, 3]},
        )
    with pytest.raises(TypeError, match="topk_slots must be int32"):
        append_window_to_topk(topk_slots.float(), seq_lens, page_table, **kwargs)
    with pytest.raises(TypeError, match="seq_lens must be int32"):
        append_window_to_topk(topk_slots, seq_lens.long(), page_table, **kwargs)
    with pytest.raises(ValueError, match="page_table must be two-dimensional"):
        append_window_to_topk(topk_slots, seq_lens, page_table[0], **kwargs)
    with pytest.raises(ValueError, match="inner stride of 1"):
        append_window_to_topk(topk_slots[:, ::2], seq_lens, page_table, **kwargs)
    with pytest.raises(ValueError, match="seq_lens must be contiguous"):
        append_window_to_topk(
            topk_slots,
            torch.arange(8, dtype=torch.int32).npu()[::2],
            page_table,
            **kwargs,
        )
    with pytest.raises(ValueError, match="seq_lens has 4 live rows"):
        append_window_to_topk(topk_slots[:2], seq_lens, page_table, **kwargs)
    with pytest.raises(ValueError, match="page_rows has 2 rows"):
        append_window_to_topk(
            topk_slots,
            seq_lens,
            page_table,
            **{**kwargs, "page_rows": torch.zeros(2, dtype=torch.int32).npu()},
        )
    with pytest.raises(ValueError, match="window must be positive"):
        append_window_to_topk(
            topk_slots, seq_lens, page_table, **{**kwargs, "window": 0}
        )
    with pytest.raises(TypeError, match="alignment must be an integer"):
        append_window_to_topk(
            topk_slots, seq_lens, page_table, **{**kwargs, "alignment": True}
        )
    with pytest.raises(ValueError, match="topk_slots must be on an NPU device"):
        append_window_to_topk(
            topk_slots.cpu(), seq_lens.cpu(), page_table.cpu(), **kwargs
        )
    empty_pages = torch.empty((4, 0), dtype=torch.int32).npu()
    with pytest.raises(ValueError, match="at least one page column"):
        append_window_to_topk(topk_slots, seq_lens, empty_pages, **kwargs)
    zero_lens = torch.zeros(2, dtype=torch.int32).npu()
    with pytest.raises(ValueError, match="at least one page column"):
        append_window_to_topk(
            topk_slots[:2],
            zero_lens,
            torch.empty((2, 0), dtype=torch.int32).npu(),
            **kwargs,
        )


@pytest.mark.extra_checks
def test_empty_page_table_without_live_rows():
    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl, _ = get_test_impls()
    require_test_impl(append_window_to_topk, impl)
    topk_slots = torch.randint(0, 1000, (4, 32), dtype=torch.int32).npu()
    seq_lens = torch.zeros(0, dtype=torch.int32).npu()
    page_table = torch.zeros((0, 0), dtype=torch.int32).npu()
    kwargs = {
        "window": 8,
        "page_size": 4,
        "alignment": 8,
        "page_rows": None,
        "ragged_offsets": None,
    }
    out, lengths = append_window_to_topk(
        topk_slots, seq_lens, page_table, **kwargs, impl=impl
    )
    assert out.eq(-1).all() and lengths.eq(0).all()


@pytest.mark.extra_checks
def test_zero_topk_and_negative_seq_lens():
    """K == 0 and negative seq_lens (clamped to 0) match the reference."""
    run_case(
        6,
        [-5, -1, 0, 1, 64, 200],
        topk=0,
        window=32,
        page_size=16,
        alignment=32,
    )


def capture(fn):
    warm = torch.npu.Stream()
    warm.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(warm):
        for _ in range(3):
            fn()
    torch.npu.current_stream().wait_stream(warm)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = fn()
    return graph, outputs


@pytest.mark.extra_checks
def test_graph_replay_refreshes_output():
    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl, impl_ref = get_test_impls()
    require_distinct_impls(append_window_to_topk, impl, impl_ref)
    inputs, kwargs = generate_data(
        32,
        [0, 1, 127, 128, 129, 200, 1000, 2176] + [512] * 16,
        **MAIN,
    )
    topk_slots, seq_lens, page_table = inputs
    fn = lambda: append_window_to_topk(*inputs, **kwargs, impl=impl)
    graph, outputs = capture(fn)

    # Change the inputs in place, then replay: the whole output must refresh.
    seq_lens.copy_(torch.tensor([0, 2, 300, 2176] * 6, dtype=torch.int32).npu())
    page_table.add_(1)
    topk_slots.fill_(123456)
    graph.replay()
    torch.npu.synchronize()
    expected = append_window_to_topk(*inputs, **kwargs, impl=impl_ref)
    assert_accuracy(outputs, expected)
    out, lengths = outputs
    assert lengths[24:].eq(0).all()
    assert out[24:].eq(-1).all()
