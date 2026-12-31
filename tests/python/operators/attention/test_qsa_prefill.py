"""Public QSA prefill operator: selection semantics, TP layouts and lifetimes."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

# Production-like prefill chunks selected for performance collection. The
# shared and fully independent selections bound the sharing optimization.
perf_shape = [
    (4621, 16, 2),
    (4621, 8, 1),
    (4621, 24, 2),
    (4621, 12, 1),
    (4621, 3, 1),
]
perf_mode = ("shared", "different")

# Sharing-group granularities, interior mismatches and invalid mappings.
SELECTION_MODES = [
    "shared",  # All 16 queries select identical blocks: one shared group.
    "octets",  # Equality only within 8-query halves.
    "quartets",  # Equality only within 4-query groups.
    "pairs",  # Equality only within adjacent pairs.
    "different",  # Every query selects a different block list.
    "interior",  # One interior entry differs: no group may be shared.
    "fragmented",  # Random, duplicate, out-of-range blocks and broken slots.
    "empty",  # No valid base selection; only the causal tails remain.
]

# Local head layouts of Whittle-Next and Qwen3.8-Flash-Next prefill plus edge shapes.
_MAIN_SHAPES = (
    ((4621, 16, 2), "whittle-tp1-4621x16x2"),
    ((4621, 8, 1), "whittle-tp2-4621x8x1"),
    # 24/2 and 12/1 exceed the kernel's queries per KV head and are evaluated as
    # several native launches over query-head slices.
    ((4621, 24, 2), "qwen3.8-flash-next-tp1-4621x24x2"),
    ((4621, 12, 1), "qwen3.8-flash-next-tp2-4621x12x1"),
    ((4621, 3, 1), "qwen3.8-flash-next-tp8-4621x3x1"),
    ((1024, 2, 1), "whittle-tp8-1024x2x1"),
    ((1024, 6, 1), "qwen3.8-flash-next-tp4-1024x6x1"),
    ((1, 16, 2), "edge-single-row"),
    ((17, 8, 1), "edge-partial-group-17"),
    ((16, 6, 1), "edge-exact-group-16"),
    ((0, 16, 2), "edge-zero-rows"),
    ((0, 24, 2), "edge-zero-rows-24x2-composed"),
    ((17, 12, 1), "edge-partial-group-17x12x1-composed"),
)

_ALL_LAYOUT_ROWS_17 = (
    ((17, 16, 2), "16x2"),
    ((17, 8, 1), "8x1"),
    ((17, 6, 1), "6x1"),
    ((17, 3, 1), "3x1"),
    ((17, 24, 2), "24x2-composed"),
    ((17, 12, 1), "12x1-composed"),
    ((17, 2, 1), "2x1"),
)

_ALL_LAYOUT_ROWS_9 = (
    ((9, 16, 2), "16x2"),
    ((9, 8, 1), "8x1"),
    ((9, 6, 1), "6x1"),
    ((9, 3, 1), "3x1"),
    ((9, 24, 2), "24x2-composed"),
    ((9, 12, 1), "12x1-composed"),
    ((9, 2, 1), "2x1"),
)

_DEFAULT_REGRESSION_HEADS = {(16, 2), (12, 1)}


def _is_default_main_case(shape, mode):
    """Keep all TP layouts, perf shapes, sharing modes and edge shapes in default."""
    if shape[0] in (4621, 1024) and mode in ("shared", "different"):
        return True
    if shape == (17, 8, 1):
        return True
    if shape in ((4621, 16, 2), (4621, 12, 1), (17, 12, 1)) and mode == "fragmented":
        return True
    if shape[0] in (0, 1, 16, 17) and mode == "shared":
        return True
    return False


_MAIN_CASES = [
    pytest.param(
        shape,
        mode,
        id=f"{shape_id}-{mode}",
        marks=() if _is_default_main_case(shape, mode) else pytest.mark.extra_checks,
    )
    for shape, shape_id in _MAIN_SHAPES
    for mode in SELECTION_MODES
]


def generate_data(shape, mode, length, seed=9302026):
    """Create NPU inputs using the device context supplied by conftest.

    shape is (rows, local Q heads, local KV heads). length is the sequence
    length in tokens; the caller keeps base = length - rows so that every row
    attends to its own causal remainder. mode selects the block-sharing
    pattern described in SELECTION_MODES.
    """
    rows, heads, kv_heads = shape
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    capacity = max(6000, length)
    q = torch.randn(rows, heads, 256, dtype=torch.bfloat16)
    k = torch.randn(capacity, kv_heads, 256, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    table = torch.arange(length, dtype=torch.int32)[None]
    blocks = torch.arange(512, dtype=torch.int32).repeat(rows, 1)
    if mode in ("pairs", "quartets", "octets", "different"):
        step = {"pairs": 2, "quartets": 4, "octets": 8, "different": 1}[mode]
        # Bound the shift so that long prefills keep in-range selections.
        blocks += (torch.arange(rows, dtype=torch.int32) // step % 500)[:, None]
    elif mode == "interior":
        blocks[14::16, 271] += 7
    elif mode == "empty":
        blocks.fill_(-1)
    elif mode == "fragmented":
        blocks = torch.randint(-3, 1500, (rows, 512), dtype=torch.int32)
        blocks[:, 10] = 2147483647  # Out-of-range block index.
        blocks[:, 20] = blocks[:, 19]  # Duplicate selection.
        if rows >= 16:
            blocks[:16] = blocks[0].clone()  # Keep one shared group.
        # randperm has no NPU kernel; build the permuted table on the host.
        table = torch.randperm(capacity, device="cpu").int()[:length][None].npu()
        table[:, ::13] = -1  # Unmapped logical positions.
        table[:, ::31] = capacity + 1  # Physical slots outside the cache.
    elif mode != "shared":
        raise ValueError(f"Unknown selection mode: {mode}")
    request_row = torch.tensor([0], dtype=torch.int64)
    return q, k, v, blocks, table, request_row


@pytest.mark.parametrize("shape, mode", _MAIN_CASES)
def test_qsa_prefill(shape, mode):
    from sgl_kernel_npu.operators.attention import qsa_prefill

    rows = shape[0]
    length = rows + 8192
    inputs = generate_data(shape, mode, length)
    executor = check_accuracy(qsa_prefill, args=(*inputs, length, length - rows))
    # An accuracy failure raises before performance collection.
    check_performance(executor, enable_perf=shape in perf_shape and mode in perf_mode)


@pytest.mark.parametrize(
    "length, mode",
    [
        pytest.param(
            length,
            mode,
            id=f"length-{length}-{mode}",
            marks=(
                ()
                if (
                    mode == "fragmented"
                    or (length == 0 and mode == "empty")
                    or (length == 67 and mode == "shared")
                )
                else pytest.mark.extra_checks
            ),
        )
        for length in (0, 1, 3, 67)
        for mode in ("shared", "fragmented", "empty")
    ],
)
def test_qsa_prefill_short_sequences(length, mode):
    """Sequences shorter than the selected blocks keep only valid positions."""
    from sgl_kernel_npu.operators.attention import qsa_prefill

    shape = (17, 16, 2)
    inputs = generate_data(shape, mode, length)
    executor = check_accuracy(qsa_prefill, args=(*inputs, length, length - shape[0]))
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "shape, scale",
    [
        pytest.param(
            shape,
            scale,
            id=f"{shape_id}-scale-1/{denom}",
            marks=(
                ()
                if (shape[1:] in _DEFAULT_REGRESSION_HEADS and denom in (19, 23))
                else pytest.mark.extra_checks
            ),
        )
        for shape, shape_id in _ALL_LAYOUT_ROWS_9
        for denom, scale in ((19, 1 / 19), (21, 1 / 21), (23, 1 / 23))
    ],
)
def test_qsa_prefill_tiling_after_allocator_reuse(shape, scale):
    """Native tiling must survive queued allocator reuse across scales and layouts.

    Churning small temporaries leaves pending writes on storage the caching
    allocator hands back, which previously corrupted first-use tiling metadata.
    """
    from sgl_kernel_npu.operators.attention import qsa_prefill

    length = 509
    inputs = generate_data(shape, "shared", length)
    for size in range(16, 1025, 16):
        temporary = torch.zeros(size, dtype=torch.uint8)
        del temporary
    executor = check_accuracy(
        qsa_prefill, args=(*inputs, length, length - shape[0], scale)
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "shape, mode",
    [
        pytest.param(
            shape,
            mode,
            id=f"{shape_id}-{mode}",
            marks=(
                ()
                if (shape[1:] in _DEFAULT_REGRESSION_HEADS and mode == "fragmented")
                else pytest.mark.extra_checks
            ),
        )
        for shape, shape_id in _ALL_LAYOUT_ROWS_17
        for mode in ("shared", "fragmented")
    ],
)
def test_qsa_prefill_padded_request_table(shape, mode):
    """A padded table row stride and a nonzero request row must be honored."""
    from sgl_kernel_npu.operators.attention import qsa_prefill

    length = 257
    q, k, v, blocks, table, _ = generate_data(shape, mode, length)
    # Widen the table, then slice it back so the row stride exceeds length.
    table = torch.cat((table, table, table[:, :1]), 1).repeat(2, 1)[:, :length]
    request_row = torch.tensor([1], dtype=torch.int64)
    executor = check_accuracy(
        qsa_prefill,
        args=(q, k, v, blocks, table, request_row, length, length - shape[0]),
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(
            shape,
            id=shape_id,
            marks=(
                ()
                if shape[1:] in _DEFAULT_REGRESSION_HEADS
                else pytest.mark.extra_checks
            ),
        )
        for shape, shape_id in _ALL_LAYOUT_ROWS_17
    ],
)
def test_qsa_prefill_queued_launches(shape, impl_pair):
    """Queued launches must not read arguments the caller already dropped.

    The native launch owns its tensor arguments until the device executes it.
    This flow is not expressible through check_accuracy: the block, table and
    request-row arguments are temporaries released as soon as each call
    returns, and the results are only compared after one synchronization.
    """
    from sgl_kernel_npu.operators.attention import qsa_prefill

    impl = impl_pair[0]
    require_test_impl(qsa_prefill, impl)
    length = 257
    base = length - shape[0]
    q, k, v, blocks, table, request_row = generate_data(shape, "fragmented", length)
    reference = qsa_prefill(
        q, k, v, blocks, table, request_row, length, base, impl=impl
    ).clone()
    torch.npu.synchronize()
    outputs = [
        qsa_prefill(
            q,
            k,
            v,
            blocks.clone(),
            table.clone(),
            request_row.clone(),
            length,
            base,
            impl=impl,
        )
        for _ in range(20)
    ]
    torch.npu.synchronize()
    for out in outputs:
        assert torch.equal(out, reference)


@pytest.mark.parametrize(
    "shapes",
    [
        pytest.param(((384, 16, 2), (384, 16, 2)), id="two-48-task-launches"),
        pytest.param(((193, 16, 2), (1691, 16, 2)), id="26-then-212-tasks"),
    ],
)
def test_qsa_prefill_queued_multi_launch(shapes, impl_pair):
    """Launches queued without an intervening synchronization must complete.

    Each of these shapes produces more tasks than the chip has AI cores, so a
    core runs the native task loop several times. Queueing two such launches
    used to time out the vector cores, because the packing kernel's
    element-wise Q gather left them in a state the following cross-core kernel
    could not synchronize with. The accuracy comparison runs per launch, then
    both launches are queued together and checked for bitwise equality.
    """
    from sgl_kernel_npu.operators.attention import qsa_prefill

    if get_skip_acc_check() is True:
        pytest.skip("Accuracy checks disabled")
    impl, impl_ref = impl_pair
    require_distinct_impls(qsa_prefill, impl, impl_ref)
    calls = []
    for shape in shapes:
        rows = shape[0]
        length = rows + 8192
        args = (*generate_data(shape, "shared", length), length, length - rows)
        result = qsa_prefill(*args, impl=impl)
        assert_accuracy(result, qsa_prefill(*args, impl=impl_ref))
        calls.append((args, result.clone()))
    queued = [(qsa_prefill(*args, impl=impl), first) for args, first in calls]
    torch.npu.synchronize()
    for result, first in queued:
        assert torch.equal(result, first)


@pytest.mark.parametrize(
    "shape, replay_mode",
    [
        pytest.param(
            shape,
            replay_mode,
            id=f"{shape_id}-{replay_id}",
            marks=(
                ()
                if shape[1:] in _DEFAULT_REGRESSION_HEADS
                else pytest.mark.extra_checks
            ),
        )
        for shape, shape_id in [*_ALL_LAYOUT_ROWS_17, ((257, 16, 2), "compact")]
        for replay_mode, replay_id in (
            ("fragmented", "replay-fragmented"),
            ("shared", "replay-shared-after-capture"),
            ("empty", "replay-empty-base"),
        )
    ],
)
def test_qsa_prefill_graph_replay(shape, replay_mode, impl_pair):
    """Capture a warmed shape, then replay it over rewritten inputs.

    Graph capture needs its own flow: the comparison runs after replaying the
    captured launch over mutated device buffers, which check_accuracy's
    repeated direct calls cannot express. The captured selection is always
    fragmented so that replaying shared or empty selections changes the
    sharing structure without recapturing.
    """
    from sgl_kernel_npu.operators.attention import qsa_prefill

    if get_skip_acc_check() is True:
        pytest.skip("Accuracy checks disabled")
    impl, impl_ref = impl_pair
    require_distinct_impls(qsa_prefill, impl, impl_ref)
    length = 257
    base = length - shape[0]
    q, k, v, blocks, table, request_row = generate_data(shape, "fragmented", length)
    # Exercise a nonzero request row and a request table with a padded stride.
    table = torch.cat((table, table, table[:, :1]), 1).repeat(2, 1)[:, :length]
    request_row = torch.tensor([1], dtype=torch.int64)
    args = (q, k, v, blocks, table, request_row, length, base)
    for _ in range(3):
        qsa_prefill(*args, impl=impl)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = qsa_prefill(*args, impl=impl)

    replay = generate_data(shape, replay_mode, length, seed=20261028)
    for device_tensor, replacement in zip((q, k, v, blocks), replay[:4]):
        device_tensor.copy_(replacement)
    table[1].copy_(replay[4][0])
    graph.replay()
    torch.npu.synchronize()
    reference = qsa_prefill(
        q, k, v, blocks, table, request_row, length, base, impl=impl_ref
    )
    assert_accuracy(out, reference)
    # The captured launch and a fresh call must agree bit for bit.
    assert torch.equal(out, qsa_prefill(*args, impl=impl))


@pytest.mark.parametrize(
    "global_heads, tp",
    [
        pytest.param(16, 2, id="whittle-tp2-local-8x1"),
        pytest.param(16, 8, id="whittle-tp8-local-2x1"),
        pytest.param(24, 4, id="qwen3.8-flash-next-tp4-local-6x1"),
        pytest.param(24, 8, id="qwen3.8-flash-next-tp8-local-3x1"),
    ],
)
def test_qsa_prefill_shards_reconstruct_global_attention(global_heads, tp, impl_pair):
    """Concatenated per-rank shards must equal the global-layout result.

    Every rank runs sequentially on one NPU, so this checks KV replication and
    output head order rather than a distributed deployment. The global-head
    reference cannot come from a single sharded call, so this test compares a
    manual concatenation instead of using check_accuracy. The 24-head global
    layouts also exercise agreement between the composed reference path and
    natively launched shards.
    """
    from sgl_kernel_npu.operators.attention import qsa_prefill

    if get_skip_acc_check() is True:
        pytest.skip("Accuracy checks disabled")
    impl, impl_ref = impl_pair
    require_distinct_impls(qsa_prefill, impl, impl_ref)
    rows, length = 17, 257
    base = length - rows
    q, k, v, blocks, table, request_row = generate_data(
        (rows, global_heads, 2), "fragmented", length
    )
    local_heads = global_heads // tp
    # Rank r owns query heads [r * local, (r + 1) * local) and the KV head
    # those belong to, replicated when tp exceeds the global KV head count.
    shards = []
    for rank in range(tp):
        kv_head = rank // (tp // 2)
        shards.append(
            qsa_prefill(
                q[:, rank * local_heads : (rank + 1) * local_heads].contiguous(),
                k[:, kv_head : kv_head + 1].contiguous(),
                v[:, kv_head : kv_head + 1].contiguous(),
                blocks,
                table,
                request_row,
                length,
                base,
                impl=impl,
            )
        )
    reference = qsa_prefill(
        q, k, v, blocks, table, request_row, length, base, impl=impl_ref
    )
    assert_accuracy(torch.cat(shards, 1), reference)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 4, 1), id="unsupported-4x1"),
        pytest.param((1, 6, 2), id="unsupported-6x2"),
        pytest.param((1, 16, 1), id="unsupported-16x1"),
        pytest.param((1, 8, 2), id="unsupported-8x2"),
    ],
)
def test_qsa_prefill_rejects_head_layouts(shape):
    """Unsupported local Q/KV head counts must be rejected before launching."""
    from sgl_kernel_npu.operators.attention import qsa_prefill

    length = 67
    inputs = generate_data(shape, "shared", length)
    with pytest.raises(ValueError, match="unsupported Q/KV heads"):
        qsa_prefill(*inputs, length, length - shape[0])


@pytest.mark.parametrize(
    "invalid, message",
    [
        pytest.param("scale-zero", "scale must be positive", id="scale-zero"),
        pytest.param("scale-nan", "scale must be positive", id="scale-nan"),
        pytest.param("scale-inf", "scale must be positive", id="scale-inf"),
        pytest.param("dtype-float32", "requires BF16", id="dtype-float32"),
        pytest.param("blocks-511", "blocks must be int32", id="blocks-511-columns"),
        pytest.param(
            "length-past-table", "length/base metadata", id="length-past-table"
        ),
        pytest.param("length-bool", "length/base metadata", id="length-bool"),
        pytest.param("base-at-int32-max", "int32 indexing", id="base-at-int32-max"),
        pytest.param(
            "table-stride-overflow", "int32 indexing", id="table-stride-overflow"
        ),
        pytest.param(
            "request-row-int32", "request row must be int64", id="request-row-int32"
        ),
        pytest.param("q-noncontiguous", "must be contiguous", id="q-noncontiguous"),
        pytest.param("table-strided", "unit column stride", id="table-column-stride"),
        pytest.param("empty-cache", "nonempty cache", id="empty-cache"),
    ],
)
def test_qsa_prefill_rejects_invalid_arguments(invalid, message):
    """Every contract violation raises ValueError for its own reason.

    The expected message is asserted so that a case cannot pass by raising
    ValueError somewhere else.
    """
    from sgl_kernel_npu.operators.attention import qsa_prefill

    length = 67
    shape = (1, 16, 2)
    q, k, v, blocks, table, request_row = generate_data(shape, "shared", length)
    base = length - shape[0]
    scale = 1 / 16
    if invalid == "scale-zero":
        scale = 0
    elif invalid == "scale-nan":
        scale = float("nan")
    elif invalid == "scale-inf":
        scale = float("inf")
    elif invalid == "dtype-float32":
        q = q.float()
    elif invalid == "blocks-511":
        blocks = blocks[:, :511].contiguous()
    elif invalid == "length-past-table":
        length = table.shape[1] + 1
    elif invalid == "length-bool":
        length = True
    elif invalid == "base-at-int32-max":
        base = (2**31 - 1) - shape[0]
    elif invalid == "table-stride-overflow":
        table = torch.empty((1,), dtype=torch.int32).as_strided((1, 1), (2**31, 1))
        length = 1
    elif invalid == "request-row-int32":
        request_row = request_row.int()
    elif invalid == "q-noncontiguous":
        q = torch.randn(shape[0], shape[1], 512, dtype=torch.bfloat16)[:, :, :256]
    elif invalid == "table-strided":
        table = torch.arange(2 * length, dtype=torch.int32).reshape(2, length).t()
    elif invalid == "empty-cache":
        k = k[:0]
        v = v[:0]
    else:
        raise ValueError(f"Unknown invalid case: {invalid}")
    with pytest.raises(ValueError, match=message):
        qsa_prefill(q, k, v, blocks, table, request_row, length, base, scale)


@pytest.mark.parametrize(
    "heads,kv_heads",
    [
        pytest.param(
            heads,
            kv_heads,
            id=f"{heads}x{kv_heads}",
            marks=(
                ()
                if (heads, kv_heads) in _DEFAULT_REGRESSION_HEADS
                else pytest.mark.extra_checks
            ),
        )
        for heads, kv_heads in [
            (16, 2),
            (8, 1),
            (6, 1),
            (3, 1),
            (2, 1),
            (24, 2),
            (12, 1),
        ]
    ],
)
@pytest.mark.parametrize("case", ["partial", "limit", "overflow", "duplicate", "empty"])
def test_qsa_prefill_block_union(heads, kv_heads, case):
    from sgl_kernel_npu.operators.attention import qsa_prefill

    require_test_impl(qsa_prefill, "ascendc")
    rows, length = 17, 8192
    inputs = generate_data((rows, heads, kv_heads), "shared", length)
    _, k, _, blocks, table, request = inputs
    # The second half can have a fully masked first tile. Include the high
    # membership bit, an incomplete final group and fragmented physical slots.
    ids = torch.randperm(1800, device="cpu").int()
    shift = {"limit": 512, "overflow": 513}.get(case, 32)
    blocks[:8] = ids[:512].npu()
    blocks[8:16] = ids[shift : shift + 512].npu()
    blocks[1] = blocks[0].flip(0)
    table[:, ::13] = -1
    if case == "overflow":
        blocks[1, 0] = ids[512].item()
    if case == "duplicate":
        blocks[15, 0] = blocks[15, 1]
    elif case == "empty":
        blocks[15].fill_(-1)

    flags = torch.zeros(rows * 16, device=blocks.device, dtype=torch.int32)
    _, _, counts = torch.ops.npu.qsa_prefill_prepare(
        blocks, table, request, flags, length, length - rows, k.shape[0]
    )
    assert (counts.flatten()[1].item() == 2) == (case in ("partial", "limit"))
    executor = check_accuracy(qsa_prefill, args=(*inputs, length, length - rows))
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize("heads,kv", [(16, 2), (8, 1)])
@pytest.mark.parametrize(
    "case",
    [
        "shared_tiles",
        "split",
        "duplicate",
        "holes",
        "empty",
        "unaligned",
        "partial_block",
    ],
)
def test_qsa_prefill_compact(heads, kv, case):
    """Exercise compact descriptors, raw slots and a partial final group."""
    from sgl_kernel_npu.operators.attention import qsa_prefill

    rows = 256 if case == "shared_tiles" else 257
    base = 32768 if case != "unaligned" else 32769
    length = base + rows
    q, k, v, blocks, table, request = generate_data((rows, heads, kv), "shared", length)
    ids = torch.randperm(8192, device="cpu")
    step = 512 if case == "split" else 2
    offsets = (torch.arange(rows, device="cpu") % 16) * step
    blocks.copy_(ids[offsets[:, None] + torch.arange(512, device="cpu")].int().npu())
    if case == "duplicate":
        blocks[::5, 3] = blocks[::5, 0]
    elif case == "holes":
        table[:, ::17] = -1
        table[:, ::31] = k.shape[0]
    elif case == "empty":
        blocks[::3].fill_(-1)
    elif case == "partial_block":
        blocks[::8, 4] = length // 4
    # Exercise the request offset and nontrivial table stride on both passes.
    table = torch.cat((table, table[:, :7]), 1).repeat(2, 1)[:, :length]
    table[0].fill_(-1)
    request.fill_(1)
    executor = check_accuracy(
        qsa_prefill, args=(q, k, v, blocks, table, request, length, base)
    )
    check_performance(executor, enable_perf=False)
