"""Sparse flash attention through the public attention interface.

The first cases reproduce the legacy test_sparse_flash_attention coverage (TND
query, paged KV, DeepSeek sparse selection). Additional cases cover the dense
KV layouts, the BSND query layout, padded top-k indices and the softmax LSE
outputs. The native kernel requires a single KV head and 512/64 head dims, so
the shapes stay inside that contract.
"""

import math

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import make_executor, require_distinct_impls
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# FP16/BF16 attention over up to 256 selected tokens accumulates more error than
# the elementwise default. The FP32 entry covers the LSE maximum/sum split,
# which differs only by the reduction order.
_STANDARD = {
    "torch.float16": AccuracyStandard(atol=2e-2, rtol=2e-2),
    "torch.bfloat16": AccuracyStandard(atol=5e-2, rtol=5e-2),
    "torch.float32": AccuracyStandard(atol=2e-2, rtol=2e-2),
}

perf_shape = [
    (torch.bfloat16, "TND", "PA_BSND"),
]

NOPE_DIM = 512
ROPE_DIM = 64
BLOCK_SIZE = 16

# DCP=2 Kimi K3.1 64K Verify rank-0 graph shape. The inputs are generated.
# The tuple is (graph rows, active rows, local KV length, selected keys, top-k width).
DCP_VERIFY_SHAPE = (80, 5, 32772, 1051, 2048)
dcp_fp32_perf_shapes = [DCP_VERIFY_SHAPE]


def _randn(generator, shape, dtype, scale=1.0):
    value = torch.randn(shape, generator=generator, device="cpu") * scale
    return value.to(dtype).npu()


def _topk_indices(generator, selected, capacity, valid):
    """Left-aligned top-k selection with trailing -1 padding."""
    indices = torch.full((1, capacity), -1, dtype=torch.int32)
    if selected:
        order = torch.randperm(valid, generator=generator, device="cpu")[:selected]
        indices[0, :selected] = order.sort().values
    return indices


def generate_data(
    dtype,
    *,
    layout_query="TND",
    layout_kv="PA_BSND",
    heads=8,
    kv_len=128,
    selected=128,
    capacity=128,
    tokens=1,
    batch=1,
    q_len=1,
    block_size=BLOCK_SIZE,
    return_softmax_lse=False,
):
    generator = torch.Generator(device="cpu").manual_seed(20261106)

    if layout_query == "TND":
        query = _randn(generator, (tokens, heads, NOPE_DIM), dtype, 0.1)
        query_rope = _randn(generator, (tokens, heads, ROPE_DIM), dtype, 0.1)
        row_indices = _topk_indices(generator, selected, capacity, kv_len)
        sparse_indices = row_indices.expand(tokens, -1).unsqueeze(1).npu().contiguous()
        data = {
            "query": query,
            "query_rope": query_rope,
            "sparse_indices": sparse_indices,
            "actual_seq_lengths_query": torch.tensor(
                [tokens], dtype=torch.int32, device="npu"
            ),
        }
    else:
        query = _randn(generator, (batch, q_len, heads, NOPE_DIM), dtype, 0.1)
        query_rope = _randn(generator, (batch, q_len, heads, ROPE_DIM), dtype, 0.1)
        row_indices = _topk_indices(generator, selected, capacity, kv_len)
        sparse_indices = (
            row_indices.expand(batch, q_len, -1).unsqueeze(2).npu().contiguous()
        )
        data = {
            "query": query,
            "query_rope": query_rope,
            "sparse_indices": sparse_indices,
        }

    if layout_kv == "PA_BSND":
        blocks = (kv_len + block_size - 1) // block_size
        physical = blocks + 1
        key = _randn(generator, (physical, block_size, 1, NOPE_DIM), dtype, 0.5)
        key_rope = _randn(generator, (physical, block_size, 1, ROPE_DIM), dtype, 0.5)
        block_table = (
            torch.stack(
                [
                    torch.randperm(physical, generator=generator, device="cpu")[:blocks]
                    for _ in range(batch)
                ]
            )
            .to(torch.int32)
            .npu()
        )
        data.update(
            {
                "key": key,
                "value": key,
                "key_rope": key_rope,
                "block_table": block_table,
                "actual_seq_lengths_kv": torch.full(
                    (batch,), kv_len, dtype=torch.int32, device="npu"
                ),
            }
        )
    elif layout_kv == "TND":
        key = _randn(generator, (kv_len, 1, NOPE_DIM), dtype, 0.5)
        key_rope = _randn(generator, (kv_len, 1, ROPE_DIM), dtype, 0.5)
        data.update(
            {
                "key": key,
                "value": key,
                "key_rope": key_rope,
                # The TND KV path reads the per-batch length unconditionally.
                "actual_seq_lengths_kv": torch.full(
                    (batch,), kv_len, dtype=torch.int32, device="npu"
                ),
            }
        )
    else:
        key = _randn(generator, (batch, kv_len, 1, NOPE_DIM), dtype, 0.5)
        key_rope = _randn(generator, (batch, kv_len, 1, ROPE_DIM), dtype, 0.5)
        data.update({"key": key, "value": key, "key_rope": key_rope})

    data.update(
        {
            "scale_value": 1.0 / math.sqrt(NOPE_DIM + ROPE_DIM),
            "sparse_block_size": 1,
            "layout_query": layout_query,
            "layout_kv": layout_kv,
            "sparse_mode": 0,
            "attention_mode": 2,
            "return_softmax_lse": return_softmax_lse,
        }
    )
    return data


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "layout_query,layout_kv",
    [("TND", "PA_BSND"), ("TND", "TND"), ("BSND", "BSND"), ("BSND", "PA_BSND")],
    ids=["tnd-pa", "tnd-dense", "bsnd-dense", "bsnd-pa"],
)
@pytest.mark.parametrize("return_softmax_lse", [False, True], ids=["out", "out+lse"])
def test_sparse_flash_attention_layouts(
    dtype, layout_query, layout_kv, return_softmax_lse
):
    """Query/KV layouts, with and without the DCP softmax LSE outputs."""
    from sgl_kernel_npu.operators.attention import sparse_flash_attention

    data = generate_data(
        dtype,
        layout_query=layout_query,
        layout_kv=layout_kv,
        batch=2 if layout_query == "BSND" else 1,
        q_len=2 if layout_query == "BSND" else 1,
        return_softmax_lse=return_softmax_lse,
    )
    executor = check_accuracy(sparse_flash_attention, kwargs=data, standard=_STANDARD)
    if executor.accuracy_checked:
        out, _, _ = executor()
        assert out.dtype == dtype
    check_performance(
        executor,
        enable_perf=return_softmax_lse
        and (dtype, layout_query, layout_kv) in perf_shape,
    )


def generate_dcp_verify_data(shape):
    rows, active_rows, kv_len, selected, capacity = shape
    data = generate_data(
        torch.bfloat16,
        tokens=rows,
        heads=12,
        kv_len=kv_len,
        selected=selected,
        capacity=capacity,
        block_size=128,
        return_softmax_lse=True,
    )
    device = data["query"].device
    # Verify treats each query as a separate request with its own KV frontier.
    data["actual_seq_lengths_query"] = torch.arange(
        1, rows + 1, dtype=torch.int32, device=device
    )
    data["actual_seq_lengths_kv"] = torch.zeros(rows, dtype=torch.int32, device=device)
    data["actual_seq_lengths_kv"][:active_rows].fill_(kv_len)
    data["block_table"] = data["block_table"].expand(rows, -1).clone()
    data["block_table"][active_rows:].zero_()
    data["query"][active_rows:].zero_()
    data["query_rope"][active_rows:].zero_()
    data["sparse_indices"][active_rows:].fill_(-1)
    return data


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((5, 5, 129, 63, 128), id="partial-kv-page"),
        pytest.param(DCP_VERIFY_SHAPE, id="kimi-k31-dcp2-64k-verify"),
    ],
)
def test_sparse_flash_attention_fp32_local_output(shape):
    from sgl_kernel_npu.operators.attention import sparse_flash_attention

    data = generate_dcp_verify_data(shape)
    active_rows = shape[1]

    def valid_statistics(result):
        out, maximum, total = result
        # Masked graph rows have zero attention mass. Only compare their output.
        return out, maximum[:, :active_rows], total[:, :active_rows]

    executor = check_accuracy(
        sparse_flash_attention,
        kwargs={**data, "return_fp32_out": True},
        impl="ascendc",
        standard=_STANDARD,
        result_transform=valid_statistics,
    )
    if executor.accuracy_checked:
        wide, maximum, total = executor()
        assert wide.dtype == maximum.dtype == total.dtype == torch.float32
        assert not torch.equal(wide, wide.bfloat16().float())

    check_performance(executor, enable_perf=shape in dcp_fp32_perf_shapes)


def test_sparse_flash_attention_fp32_output_requires_bf16():
    from sgl_kernel_npu.operators.attention import sparse_flash_attention

    data = generate_data(torch.float16)
    with pytest.raises(ValueError, match="BF16"):
        sparse_flash_attention(**data, return_fp32_out=True, impl="torch_native")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("selected", [0, 1, 127, 128], ids=str)
def test_sparse_flash_attention_padded_indices(dtype, selected):
    """Trailing -1 padding, including the all-padding zero-output branch.

    An empty row has no finite LSE, but the two generations encode that state
    differently: arch22 masks logits with the finite -2e38 sentinel and keeps a
    non-zero softmax_sum, so ``max + log(sum)`` stays -2e38; arch35 writes
    ``(0, 0)`` which yields -inf. Both mean "no attention mass", so the huge
    negative value is normalized to -inf before comparing.
    """
    from sgl_kernel_npu.operators.attention import sparse_flash_attention

    data = generate_data(
        dtype,
        layout_query="TND",
        layout_kv="PA_BSND",
        kv_len=128,
        selected=selected,
        capacity=256,
        return_softmax_lse=True,
    )
    executor = make_executor(sparse_flash_attention, kwargs=data)
    require_distinct_impls(sparse_flash_attention, executor.impl, executor.impl_ref)
    reference = sparse_flash_attention(
        *executor.args, **{**executor.keywords, "impl": executor.impl_ref}
    )
    out, softmax_max, softmax_sum = executor()

    tolerance = _STANDARD[str(dtype)]
    torch.testing.assert_close(out, reference[0], **vars(tolerance))

    lse = softmax_max.float() + torch.log(softmax_sum.float())
    lse_ref = reference[1].float() + torch.log(reference[2].float())
    assert lse.shape == lse_ref.shape
    if selected == 0:
        # No valid key in any row: collapse both encodings to -inf.
        empty_threshold = -1e30
        lse = torch.where(
            lse < empty_threshold, torch.full_like(lse, float("-inf")), lse
        )
        lse_ref = torch.where(
            lse_ref < empty_threshold, torch.full_like(lse_ref, float("-inf")), lse_ref
        )
        assert torch.isneginf(lse).all()
        assert torch.isneginf(lse_ref).all()
    torch.testing.assert_close(lse, lse_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=["bf16"])
def test_sparse_flash_attention_grouped_heads(dtype):
    """Multiple grouped query heads over a single KV head (group > 1)."""
    from sgl_kernel_npu.operators.attention import sparse_flash_attention

    data = generate_data(
        dtype,
        layout_query="TND",
        layout_kv="PA_BSND",
        heads=64,
        kv_len=256,
        selected=256,
        capacity=256,
        tokens=2,
        return_softmax_lse=True,
    )
    check_accuracy(sparse_flash_attention, kwargs=data, standard=_STANDARD)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_sparse_flash_attention_dcp_verify_split_heads(dtype):
    """DCP verify expands each query into its own row, including the 128-head split."""
    from sgl_kernel_npu.operators.attention import sparse_flash_attention
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("The split-head TND entry is specific to Ascend 950")
    data = generate_data(
        dtype,
        heads=128,
        tokens=8,
        kv_len=512,
        selected=257,
        capacity=2048,
        return_softmax_lse=True,
    )
    data["actual_seq_lengths_query"] = torch.arange(
        1, 9, device="npu", dtype=torch.int32
    )
    data["actual_seq_lengths_kv"] = data["actual_seq_lengths_kv"].repeat(8)
    data["block_table"] = data["block_table"].repeat(8, 1)
    data["sparse_indices"][0, 0, 1:].fill_(-1)
    check_accuracy(sparse_flash_attention, kwargs=data, standard=_STANDARD)


@pytest.mark.parametrize("heads", [16, 32, 64, 128])
def test_sparse_flash_attention_cce_backend(heads):
    """Raw CCE backend vs the ascendc baseline under the fixed DSA contract.

    The CCE kernel targets arch35 with the production prefill shapes: BSND
    layouts, batch 1, an 8192-token shared K/V latent, top-2048 selection and
    bf16 inputs. Both backends return (out, softmax_max, softmax_sum), so the
    outputs compare directly, including the LSE statistics.
    """
    from sgl_kernel_npu.operators.attention import sparse_flash_attention

    require_distinct_impls(sparse_flash_attention, "cce", "ascendc")

    data = generate_data(
        torch.bfloat16,
        layout_query="BSND",
        layout_kv="BSND",
        heads=heads,
        kv_len=8192,
        selected=2048,
        capacity=2048,
        q_len=2,
        return_softmax_lse=True,
    )
    check_accuracy(
        sparse_flash_attention,
        kwargs=data,
        impl="cce",
        impl_ref="ascendc",
        standard=_STANDARD,
    )


@pytest.mark.parametrize("heads", [16, 32, 64, 128])
def test_sparse_flash_attention_cce_backend_performance(heads):
    """Device-time comparison of the raw CCE backend vs the ascendc baseline.

    Profiles both backends on the same production DSA shapes (BSND layouts,
    batch 1, 8192-token shared K/V latent, top-2048 selection, bf16, 1024
    queries) and emits one CSV row per backend so the average device task
    times compare directly. Accuracy is verified before timing: the CCE
    result against the ascendc output, and the ascendc result against the
    torch native reference. Profiling is on by default for this dedicated
    comparison test; --enable-perf=false disables it.
    """
    from sgl_kernel_npu.operators.attention import sparse_flash_attention

    require_distinct_impls(sparse_flash_attention, "cce", "ascendc")

    data = generate_data(
        torch.bfloat16,
        layout_query="BSND",
        layout_kv="BSND",
        heads=heads,
        kv_len=8192,
        selected=2048,
        capacity=2048,
        q_len=1024,
        return_softmax_lse=True,
    )
    for impl, impl_ref in (("cce", "ascendc"), ("ascendc", "torch_native")):
        executor = check_accuracy(
            sparse_flash_attention,
            kwargs=data,
            impl=impl,
            impl_ref=impl_ref,
            standard=_STANDARD,
        )
        check_performance(executor, enable_perf=True)
