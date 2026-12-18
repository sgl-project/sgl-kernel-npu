"""BF16 Q[R,4,128] -> FP32 packed/paged scores, including exact -inf masks.

Independent per-row/head CPU FP64 reference; atol=rtol=2e-5.
Indexer heads stay four for every attention TP degree. Pages contain 16 keys.
Qwen3.8-Flash-Next: TP/attention DP/EP do not shard the replicated indexer.
SGLang qsa_indexer.py caps prefill scores at 128 MiB: M65536 gives T512,
two packed long requests give M131072/T256. CP8 of T4096 has T512 local Q
and all 1024 compressed keys. This tests its local contract, not CP transport.
Decode graph capacity is 262144 / 4 = 65536, even for short live sequences.
Verify B1/B8 * W4 gives T4/T32. All tensor values are synthetic.
"""

import pytest
import torch
from sgl_kernel_npu.operators.indexer import qsa_mqa_packed, qsa_mqa_paged, qsa_topk
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="These model operators target arch22 and arch35",
)

STANDARD = {"torch.float32": AccuracyStandard(atol=2e-5, rtol=2e-5)}
perf_shape = [
    ("packed", 4096, 1024),
    ("packed", 512, 65536),
    ("paged", 1, 65536),
    ("paged", 8, 65536),
    ("paged", 32, 65536),
]


def generate_data(kind, rows, width, scenario="edge"):
    torch.manual_seed(73)
    q = torch.randn(rows, 4, 128, dtype=torch.bfloat16)
    lengths = (
        torch.linspace(0, width, rows).to(torch.int32)
        if rows
        else torch.empty(0, dtype=torch.int32)
    )
    if rows == 1:
        lengths.fill_(width)
    if kind == "packed":
        k = torch.randn(width, 1, 128, dtype=torch.bfloat16)
        starts = torch.zeros(rows, dtype=torch.int32)
        if rows > 1:
            starts[rows // 2 :] = width // 2
            lengths[rows // 2 :] = width
        if scenario != "edge":
            starts.zero_()
            positions = torch.arange(rows, dtype=torch.int32)
            if scenario == "prefix":
                positions += width * 4 - rows
            elif scenario == "packed_prefix":
                # Two requests share the score buffer, not their key ranges.
                starts[rows // 2 :] = width // 2
                positions = positions % (rows // 2) + width // 2 * 4 - rows // 2
            elif scenario == "cp8":
                # Zigzag rank 1 gets chunks 1 and 14 of a 4096-token prefill.
                positions = torch.cat(
                    (torch.arange(256, 512), torch.arange(3584, 3840))
                ).int()
            lengths = starts + (positions + 1) // 4
        return qsa_mqa_packed, (q, k, starts, lengths)
    pages = width // 16
    cache = torch.randn(max(1, pages + 2), 16, 1, 128, dtype=torch.bfloat16)
    table = torch.arange(1, pages + 1, dtype=torch.int32).repeat(rows, 1)
    cache[0] = float("nan")  # An unused physical page must never contaminate scores.
    if scenario == "verify":
        lengths = width - 1 + ((torch.arange(rows, dtype=torch.int32) % 4 + 1) // 4)
    return qsa_mqa_paged, (q, cache, table, lengths, width)


@pytest.mark.parametrize(
    "kind,rows,width,scenario",
    [
        pytest.param(
            "packed", 4096, 1024, "prefill", id="qwen3-8-flash-next-prefill-t4096-m1024"
        ),
        pytest.param(
            "packed", 512, 65536, "prefix", id="qwen3-8-flash-next-prefix-t512-m65536"
        ),
        pytest.param(
            "packed",
            256,
            131072,
            "packed_prefix",
            id="qwen3-8-flash-next-packed-b2-prefix-t256-m131072",
        ),
        pytest.param(
            "packed",
            512,
            1024,
            "cp8",
            id="qwen3-8-flash-next-cp8-prefill-local-t512-m1024",
        ),
        pytest.param(
            "paged", 1, 65536, "decode", id="qwen3-8-flash-next-decode-b1-m65536"
        ),
        pytest.param(
            "paged", 8, 65536, "decode", id="qwen3-8-flash-next-decode-b8-m65536"
        ),
        pytest.param(
            "paged", 4, 65536, "verify", id="qwen3-8-flash-next-verify-b1-w4-t4-m65536"
        ),
        pytest.param(
            "paged",
            32,
            65536,
            "verify",
            id="qwen3-8-flash-next-verify-b8-w4-t32-m65536",
        ),
        pytest.param("packed", 0, 16, "edge", id="edge-packed-empty-queries"),
        pytest.param("paged", 0, 16, "edge", id="edge-paged-empty-queries"),
        pytest.param("packed", 3, 0, "edge", id="edge-packed-empty-keys"),
        pytest.param("paged", 3, 0, "edge", id="edge-paged-empty-keys"),
        pytest.param("packed", 33, 256, "edge", id="edge-packed-row-tail-r33"),
        pytest.param("paged", 33, 256, "edge", id="edge-paged-row-tail-r33"),
    ],
)
def test_qsa_mqa_accuracy(kind, rows, width, scenario):
    # Each query head contributes max(q @ k, 0) / sqrt(128) to the score.
    operator, args = generate_data(kind, rows, width, scenario)
    saved = [x.clone() for x in args if isinstance(x, torch.Tensor)]
    executor = check_accuracy(operator, args=args, standard=STANDARD)
    assert executor().is_contiguous()
    _assert_unchanged(args, saved)
    check_performance(executor, enable_perf=(kind, rows, width) in perf_shape)


@pytest.mark.parametrize(
    "kind,rows,width",
    [
        pytest.param("packed", 8, 1040, id="edge-packed-graph-r8-k1040"),
        pytest.param("paged", 8, 65536, id="qwen3-8-flash-next-decode-b8-m65536"),
        pytest.param(
            "paged", 32, 65536, id="qwen3-8-flash-next-verify-b8-w4-t32-m65536"
        ),
    ],
)
def test_qsa_mqa_graph_updates(kind, rows, width):
    operator, args = generate_data(kind, rows, width)
    updates = [
        lambda: args[0].mul_(-0.5),
        lambda: args[1].mul_(0.25),
        lambda: args[3].zero_(),
    ]
    if kind == "packed":
        updates[-1] = lambda: (args[2].zero_(), args[3].fill_(17))
    else:
        args[3].fill_(1024)  # Live length changes; graph capacity stays 65536.
        updates.insert(2, lambda: args[3].fill_(width))
        updates.insert(2, lambda: args[2].copy_(args[2].flip(1)))
    _check_graph_updates(operator, args, updates, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize("kind", ["packed", "paged"])
@pytest.mark.parametrize("bad", ["dtype", "heads", "metadata_dtype", "layout"])
def test_qsa_mqa_rejects_metadata(kind, bad):
    operator, values = generate_data(kind, 2, 32)
    args = list(values)
    if bad == "dtype":
        args[0] = args[0].float()
    elif bad == "heads":
        args[0] = args[0][:, :2].contiguous()
    elif bad == "metadata_dtype":
        args[3] = args[3].long()
    else:
        args[0] = torch.stack((args[0], args[0]), -1)[..., 0]
    with pytest.raises(ValueError):
        operator(*args)


@pytest.mark.extra_checks
@pytest.mark.parametrize("kind", ["packed", "paged"])
def test_qsa_mqa_normalized_cancelling_heads(kind):
    operator, inputs = generate_data(kind, 33, 1040)
    args = list(inputs)
    for index in [0, 1]:
        x = args[index].float()
        args[index] = (
            x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        ).bfloat16()
    args[0][:, 1] = -args[0][:, 0]
    args[0][:, 3] = -args[0][:, 2]
    check_accuracy(operator, args=args, standard=STANDARD)


@pytest.mark.extra_checks
def test_qsa_mqa_invalid_unused_pages():
    q = torch.zeros(6, 4, 128, dtype=torch.bfloat16)
    cache = torch.ones(4, 16, 1, 128, dtype=q.dtype)
    cache[0] = float("nan")
    lengths = torch.tensor([0, 1, 15, 16, 17, 33], dtype=torch.int32)
    table = torch.tensor([[1, 2, 3, 0]] * 6, dtype=torch.int32)
    table.masked_fill_(torch.arange(4)[None, :] * 16 >= lengths[:, None], 123456)
    check_accuracy(
        qsa_mqa_paged, args=(q, cache, table, lengths, 64), standard=STANDARD
    )


def test_qsa_mqa_paged_min_scored_len():
    """Rows with context_len <= min_scored_len skip scoring cleanly without cache reads."""
    _, args = generate_data("paged", 8, 64)
    q, cache, table, _, max_len = args
    lengths = torch.tensor(
        [0, 4, 16, 32, 33, 48, 60, 64], dtype=torch.int32, device=q.device
    )
    # Poison page tables for short rows (<= 32) and inactive tails of scored rows:
    # neither triton nor torch_native may dereference them.
    table = table.clone()
    short_rows = lengths <= 32
    table[short_rows] = 123456
    table.masked_fill_(
        torch.arange(4, device=table.device)[None, :] * 16 >= lengths[:, None], 123456
    )
    out_tri = qsa_mqa_paged(
        q, cache, table, lengths, max_len, min_scored_len=32, impl="triton"
    )
    out_ref = qsa_mqa_paged(
        q, cache, table, lengths, max_len, min_scored_len=32, impl="torch_native"
    )
    # Rows with len > min_scored_len must match torch_native exactly within tolerance.
    scored_rows = ~short_rows
    assert_accuracy(out_tri[scored_rows], out_ref[scored_rows], STANDARD)
    assert torch.isneginf(out_ref[short_rows]).all()

    for impl in ("triton", "torch_native"):
        for bad_min_len in (-1, True, 1.5):
            with pytest.raises(ValueError, match="min_scored_len"):
                qsa_mqa_paged(
                    q,
                    cache,
                    table,
                    lengths,
                    max_len,
                    min_scored_len=bad_min_len,
                    impl=impl,
                )


def test_qsa_mqa_paged_min_scored_len_small_batch_topk():
    """Small batch (R < 8) with full skipped tiles feeds cleanly into qsa_topk."""
    # R=4 (< 8) exercises _score_paged_minlen_tiles; width=1024 spans 4x256 (or 8x128)
    # tiles so row 3 (len=520) leaves at least one full trailing output tile skipped.
    _, args = generate_data("paged", 4, 1024)
    q, cache, table, _, width = args
    topk = 512
    lengths = torch.tensor([0, 128, topk, topk + 8], dtype=torch.int32, device=q.device)
    table = table.clone()
    short_rows = lengths <= topk
    table[short_rows] = 123456
    table.masked_fill_(
        torch.arange(width // 16, device=table.device)[None, :] * 16
        >= lengths[:, None],
        123456,
    )

    out_tri = qsa_mqa_paged(
        q, cache, table, lengths, width, min_scored_len=topk, impl="triton"
    )
    out_ref = qsa_mqa_paged(
        q, cache, table, lengths, width, min_scored_len=topk, impl="torch_native"
    )
    long_len = int(lengths[3].item())
    assert_accuracy(out_tri[3, :long_len], out_ref[3, :long_len], STANDARD)
    assert torch.isneginf(out_ref[short_rows]).all()

    # Verify both raw Triton output and hostile values in every skipped row / trailing
    # skipped output tile through the production qsa_topk consumer.
    out_poisoned = out_tri.clone()
    out_poisoned[0] = float("nan")
    out_poisoned[1] = 1e30
    out_poisoned[2] = 1e30
    out_poisoned[3, long_len:] = 1e30

    for scores in (out_tri, out_poisoned):
        indices = qsa_topk(scores, lengths, topk).cpu()
        assert indices.shape == (4, topk) and indices.dtype == torch.int32
        for row in range(3):
            row_len = int(lengths[row].item())
            assert torch.equal(
                indices[row, :row_len],
                torch.arange(row_len, dtype=torch.int32, device="cpu"),
            )
            assert (indices[row, row_len:] == -1).all()
        chosen = indices[3].long()
        assert ((chosen >= 0) & (chosen < long_len)).all()
        assert chosen.unique().numel() == topk
        tri_valid = out_tri[3, :long_len].cpu()
        torch.testing.assert_close(
            tri_valid[chosen].sort().values,
            tri_valid.topk(topk).values.sort().values,
            rtol=0,
            atol=0,
        )
        ref_valid = out_ref[3, :long_len].cpu()
        assert_accuracy(
            ref_valid[chosen].sort().values,
            ref_valid.topk(topk).values.sort().values,
            STANDARD,
        )


def test_qsa_mqa_paged_torch_native_no_cache_read_unscored(monkeypatch):
    """torch_native paged must not read or transfer cache for unscored rows."""

    class _ForbiddenTensor:
        def __getattr__(self, name):
            raise AssertionError(f"must not access .{name} when no rows are scored")

        def __getitem__(self, item):
            raise AssertionError("must not index tensor when no rows are scored")

    cpu_transfers = []
    orig_cpu = torch.Tensor.cpu
    orig_to = torch.Tensor.to

    def _spy_cpu(self, *args, **kwargs):
        cpu_transfers.append((self.data_ptr(), tuple(self.shape), self.dtype))
        return orig_cpu(self, *args, **kwargs)

    def _spy_to(self, *args, **kwargs):
        target = kwargs.get("device", args[0] if args else None)
        if self.device.type != "cpu" and (
            target == "cpu"
            or (isinstance(target, torch.device) and target.type == "cpu")
        ):
            cpu_transfers.append((self.data_ptr(), tuple(self.shape), self.dtype))
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", _spy_cpu)
    monkeypatch.setattr(torch.Tensor, "to", _spy_to)

    # 1. All rows unscored (via min_scored_len > 0 and via length == 0):
    #    cache and table must never be touched or transferred to CPU.
    torch.manual_seed(91)
    rows, width = 4, 64
    q = torch.randn(rows, 4, 128, dtype=torch.bfloat16)
    cache = torch.full((32, 16, 1, 128), float("nan"), dtype=torch.bfloat16)
    table = torch.tensor([[123456, -123456, 999999, -999999]] * rows, dtype=torch.int32)
    for lengths_list, min_scored_len in (([0, 4, 16, 32], 32), ([0, 0, 0, 0], 0)):
        lengths = torch.tensor(lengths_list, dtype=torch.int32)
        cpu_transfers.clear()
        out = qsa_mqa_paged(
            q,
            cache,
            table,
            lengths,
            width,
            min_scored_len=min_scored_len,
            impl="torch_native",
        )
        assert all(
            ptr not in {cache.data_ptr(), table.data_ptr()}
            for ptr, _, _ in cpu_transfers
        )
        assert all(len(shape) == 1 for _, shape, _ in cpu_transfers)
        assert out.shape == (rows, width)
        assert out.dtype == torch.float32
        assert out.device == q.device
        assert out.is_contiguous()
        assert torch.isneginf(out).all()

        # Sentinel objects guarantee zero attribute/index access on cache/table.
        out_sentinel = qsa_mqa_paged(
            q,
            _ForbiddenTensor(),
            _ForbiddenTensor(),
            lengths,
            width,
            min_scored_len=min_scored_len,
            impl="torch_native",
        )
        assert out_sentinel.shape == (rows, width)
        assert out_sentinel.dtype == torch.float32
        assert out_sentinel.device == q.device
        assert out_sentinel.is_contiguous()
        assert torch.isneginf(out_sentinel).all()

    # 2. Mixed scored and unscored rows: only the unique pages referenced by
    #    scored rows may be gathered and transferred from cache.
    rows, width = 6, 64
    q = torch.randn(rows, 4, 128, dtype=torch.bfloat16)
    cache = torch.full((32, 16, 1, 128), float("nan"), dtype=torch.bfloat16)
    active_pages = [5, 11, 27]
    for page_id in active_pages:
        cache[page_id] = torch.randn(16, 1, 128, dtype=torch.bfloat16)
    lengths = torch.tensor([0, 16, 32, 33, 0, 48], dtype=torch.int32)
    table = torch.tensor([[123456, -123456, 999999, -999999]] * rows, dtype=torch.int32)
    table[3, :3] = torch.tensor([5, 11, 27], dtype=torch.int32)
    table[5, :3] = torch.tensor([27, 5, 11], dtype=torch.int32)

    cpu_transfers.clear()
    out_ref = qsa_mqa_paged(
        q, cache, table, lengths, width, min_scored_len=32, impl="torch_native"
    )
    assert all(
        ptr not in {cache.data_ptr(), table.data_ptr()} for ptr, _, _ in cpu_transfers
    )
    cache_transfers = [shape for _, shape, _ in cpu_transfers if len(shape) == 4]
    assert cache_transfers and all(
        shape == (len(active_pages), 16, 1, 128) for shape in cache_transfers
    )
    table_transfers = [shape for _, shape, _ in cpu_transfers if len(shape) == 2]
    assert table_transfers and all(shape == (2, 3) for shape in table_transfers)

    out_tri = qsa_mqa_paged(
        q, cache, table, lengths, width, min_scored_len=32, impl="triton"
    )
    scored = lengths > 32
    assert_accuracy(out_tri[scored], out_ref[scored], STANDARD)
    assert torch.isfinite(out_ref[3, :33]).all()
    assert torch.isneginf(out_ref[3, 33:]).all()
    assert torch.isfinite(out_ref[5, :48]).all()
    assert torch.isneginf(out_ref[5, 48:]).all()
    assert torch.isneginf(out_ref[~scored]).all()


def _tensors(args):
    return [value for value in args if isinstance(value, torch.Tensor)]


def _assert_unchanged(args, saved):
    for value, before in zip(_tensors(args), saved):
        torch.testing.assert_close(value, before, atol=0, rtol=0, equal_nan=True)


def _check_graph_updates(
    operator, args, updates, *, standard=None, kwargs=None, compare=None
):
    """Capture the public default; compare each replay to an independent reference.

    updates mutate contents at stable addresses. References run outside capture.
    compare can supply a semantic comparator for nonunique TopK outputs.
    """
    kwargs = dict(kwargs or {})
    inputs = _tensors(args)
    pointers = [x.data_ptr() for x in inputs]
    for _ in range(3):
        operator(*args, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = operator(*args, **kwargs)
    for change in [None, *updates]:
        if change is not None:
            change()
        saved = [x.clone() for x in inputs]
        graph.replay()
        torch.npu.synchronize()
        if compare is None:
            reference = operator(*args, **kwargs, impl="torch_native")
            assert_accuracy(output, reference, standard)
        else:
            compare(output)
        assert [x.data_ptr() for x in inputs] == pointers
        _assert_unchanged(args, saved)
    return graph, output
