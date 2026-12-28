"""A3 INT8 candidate-limited rescoring through the public API."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators import indexer
from sgl_kernel_npu.operators.utils.cann import detect_cann_version
from sgl_kernel_npu.operators.utils.generation import is_ascend_a3

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls
from tests.python.utils.performance import check_performance

IMPL = "cann_ops_transformer_a3_int8"
perf_shape = [(1, 32768), (6, 32768)]


@pytest.fixture(autouse=True)
def require_a3():
    if detect_cann_version() != "9.2.0" or not is_ascend_a3():
        pytest.skip("Requires A3 and CANN 9.2.0")


def generate_data(rows, length):
    # Only one head contributes. Reverse the physical pages to test page translation.
    pages = (length + 63) // 64
    q = torch.zeros(rows, 32, 128, dtype=torch.int8, device="cpu")
    q[:, 0, 0] = 1
    k = torch.zeros(pages, 64, 1, 128, dtype=torch.int8, device="cpu")
    k[..., 0] = 1
    weights = -torch.ones(rows, 32, dtype=torch.float16, device="cpu")
    scales = torch.arange(1, pages * 64 + 1, device="cpu").half().view(pages, 64, 1)
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device="cpu").view(1, -1)
    args = (
        q.npu(),
        k.npu(),
        weights.npu(),
        torch.ones_like(weights).npu(),
        scales.flip(0).npu(),
        512,
        2,
    )

    common = dict(
        cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32, device="npu"),
        seqused_k=torch.tensor([length], dtype=torch.int32, device="npu"),
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=1,
    )
    return args, table.npu(), common


def generate_candidates(rows, length):
    # Block 0 is always absent. Block 1 sits just beyond the valid prefix
    # on even rows. Dense selection or ignoring the length changes the top-k.
    count = min(2047, (length - rows + 1) // 8 - 2)
    blocks = torch.full((rows, 1, 2048), -1, dtype=torch.int32, device="cpu")
    blocks[:, 0, :count] = torch.arange(2, count + 2, dtype=torch.int32, device="cpu")
    blocks[:, 0, count] = 1
    lengths = torch.full((rows, 1), count, dtype=torch.int32, device="cpu")
    lengths[1::2] += 1
    return blocks.npu(), lengths.npu()


def _selected_indices(result):
    indices, values = result
    assert indices.dtype == torch.int32 and values.numel() == 0
    selected = indices.cpu().sort(dim=-1).values
    assert (selected >= 8).all()
    assert (selected[::2] >= 16).all()
    assert (selected[1::2, 0, 0] == 8).all()
    return selected


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 32768), id="dsv41-c1-decode"),
        pytest.param((6, 32768), id="dsv41-c1-dspark-verify"),
        pytest.param((2, 529), id="distinct-valid-prefixes-on-partial-page"),
    ],
)
def test_quant_sparse_lightning_indexer(shape):
    args, table, common = generate_data(*shape)
    blocks, lengths = generate_candidates(*shape)
    impl, _ = get_test_impls()
    meta = indexer.quant_sparse_lightning_indexer_metadata(
        32,
        1,
        128,
        512,
        2,
        batch_size=1,
        impl=impl,
        candidate_block_length=lengths,
        **common,
    )
    assert meta.shape == (1024,) and meta.dtype == torch.int32
    kwargs = dict(
        common,
        block_table=table,
        candidate_block_indices=blocks,
        candidate_block_length=lengths,
        metadata=meta,
    )
    executor = check_accuracy(
        indexer.quant_sparse_lightning_indexer,
        args=args,
        kwargs=kwargs,
        result_transform=_selected_indices,
    )
    check_performance(executor, enable_perf=shape in perf_shape)


def test_source_and_consumer_cross_causal_block_boundary():
    # Last two queries cross a block boundary. Negating the weights reverses
    # the ranking, so returning the source's top-k again cannot pass.
    inputs, table, common = generate_data(2, 521)
    q, k, weights, q_scale, k_scale, topk, mode = inputs
    common.update(topk=topk, quant_mode=mode, candidate_block_size=8, impl=IMPL)
    schedule = dict(num_heads_q=32, num_heads_k=1, head_dim=128, batch_size=1)
    meta = indexer.quant_lightning_indexer_metadata(
        **schedule, candidate_topk_blocks=2048, **common
    )
    source, _, blocks, lengths = indexer.quant_lightning_indexer(
        q,
        k,
        -weights,
        q_scale,
        k_scale,
        block_table=table,
        metadata=meta,
        candidate_topk_blocks=2048,
        **common,
    )
    assert lengths.cpu().flatten().tolist() == [65, 66]
    # Move the consumer's best block just past the valid prefix in both
    # source rows. A dense scan or a scan of all 2048 entries would pick it.
    blocks = blocks.cpu()
    for row, count in enumerate((65, 66)):
        active = blocks[row, 0, :count]
        ordered = active.sort().values
        assert ordered.tolist() == list(range(count))
        active.copy_(ordered.flip(0))
    blocks, lengths = blocks.npu(), lengths - 1
    meta = indexer.quant_sparse_lightning_indexer_metadata(
        **schedule, candidate_block_length=lengths, **common
    )
    rescored, _ = indexer.quant_sparse_lightning_indexer(
        q,
        k,
        weights,
        q_scale,
        k_scale,
        block_table=table,
        metadata=meta,
        candidate_block_indices=blocks,
        candidate_block_length=lengths,
        **common,
    )
    expected = torch.arange(512, dtype=torch.int32, device="cpu").expand(2, -1)
    assert torch.equal(rescored.cpu()[:, 0].sort().values, expected + 8)
    assert torch.equal(
        source.cpu()[:, 0].sort().values, expected + expected.new_tensor([[8], [9]])
    )
