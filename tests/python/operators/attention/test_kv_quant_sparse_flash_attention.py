"""Packed MLA sparse attention accuracy and performance on Ascend."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

_PAGE_SIZE = 128
_TOPK = 2048
_STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=0.02, rtol=0.03),
    "torch.float32": AccuracyStandard(atol=0.02, rtol=0.02),
}
perf_shape = [(128, 4096, (2048,))]


def _hardware_kv_dtype():
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    return torch.uint8 if get_hardware().generation == Generation.ARCH35 else torch.int8


def _require_kv_dtype(kv_dtype):
    if kv_dtype != _hardware_kv_dtype():
        pytest.skip(f"{kv_dtype} packed KV is unsupported on this architecture")


def _accuracy_impls(operator):
    if get_skip_acc_check():
        pytest.skip("Accuracy checks disabled")
    impl, impl_ref = get_test_impls()
    require_distinct_impls(operator, impl, impl_ref)
    return impl, impl_ref


def _npu_impl(operator):
    impl = get_test_impls()[0]
    if impl == "torch_native":
        pytest.skip("This check requires an NPU implementation")
    require_test_impl(operator, impl)
    return impl


def generate_data(
    heads, kv_len, selected_counts, device="npu", *, kv_dtype=torch.uint8, topk=_TOPK
):
    generator = torch.Generator(device="cpu").manual_seed(929)
    tokens = len(selected_counts)
    pages = (kv_len + _PAGE_SIZE - 1) // _PAGE_SIZE
    page_shape = (pages, _PAGE_SIZE, 1)

    def randn(shape):
        return torch.randn(shape, generator=generator, device="cpu")

    query = (randn((tokens, heads, 512)) * 0.5).bfloat16()
    query_rope = (randn((tokens, heads, 64)) * 0.5).bfloat16()
    latent = randn((*page_shape, 512))
    if kv_dtype == torch.int8:
        latent = (latent * 32).round().clamp(-128, 127).to(torch.int8)
    else:
        latent = latent.to(torch.float8_e4m3fn).view(torch.uint8)
    rope = (randn((*page_shape, 64)) * 0.4).bfloat16()
    scales = torch.rand((*page_shape, 4), generator=generator, device="cpu") * 0.4 + 0.1
    if kv_dtype == torch.int8:
        scales /= 32
    packed_kv = torch.cat(
        (latent, rope.view(kv_dtype), scales.view(kv_dtype)),
        dim=-1,
    )
    page_ids = torch.arange(pages, device="cpu", dtype=torch.int32).roll(1)
    indices = torch.full((tokens, 1, topk), -1, dtype=torch.int32, device="cpu")
    for row, count in enumerate(selected_counts):
        selection = torch.randperm(kv_len, generator=generator, device="cpu")[:count]
        indices[row, 0, :count] = selection.sort().values

    return {
        "query": query.to(device),
        "query_rope": query_rope.to(device),
        "packed_kv": packed_kv.to(device),
        "sparse_indices": indices.to(device),
        "block_table": page_ids.unsqueeze(0).to(device),
        "actual_seq_lengths_query": torch.tensor(
            [tokens], dtype=torch.int32, device=device
        ),
        "actual_seq_lengths_kv": torch.tensor(
            [kv_len], dtype=torch.int32, device=device
        ),
        "scale_value": 1.0 / 24,
    }


@pytest.mark.parametrize("kv_dtype", [torch.uint8, torch.int8], ids=["e4m3", "int8"])
@pytest.mark.parametrize(
    "heads,kv_len,selected_counts",
    [
        # Representative GLM-5.2 DSA decode dimensions with a full 2048-key selection.
        pytest.param(*perf_shape[0], id="glm52-dcp-decode-topk2048-split-g"),
        # The three Q rows share a page table, including a cross-tile and an empty row.
        pytest.param(32, 260, (3, 129, 0), id="shared-page-table-short-tail-empty"),
    ],
)
def test_kv_quant_sparse_flash_attention(heads, kv_len, selected_counts, kv_dtype):
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(kv_dtype)
    data = generate_data(heads, kv_len, selected_counts, kv_dtype=kv_dtype)
    executor = check_accuracy(
        kv_quant_sparse_flash_attention, kwargs=data, standard=_STANDARD
    )
    check_performance(
        executor,
        enable_perf=kv_dtype == torch.uint8
        and (heads, kv_len, selected_counts) in perf_shape,
    )


@pytest.mark.extra_checks
def test_kv_quant_sparse_flash_attention_rejects_invalid_record_width():
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    impl = _npu_impl(kv_quant_sparse_flash_attention)
    data = generate_data(32, 1, (1,), kv_dtype=_hardware_kv_dtype())
    data["packed_kv"] = data["packed_kv"][..., :-1].contiguous()
    with pytest.raises(RuntimeError, match="packed KV must be uint8"):
        kv_quant_sparse_flash_attention(**data, impl=impl)


def _rope0_inputs(kv_dtype, topk=_TOPK):
    padded = generate_data(8, 260, (2, 129, 0), kv_dtype=kv_dtype, topk=topk)
    padded["query_rope"].zero_()
    packed = padded["packed_kv"]
    rope = packed[..., 512:640]
    rope.zero_()
    compact = dict(
        padded,
        query_rope=padded["query_rope"][..., :0],
        packed_kv=torch.cat((packed[..., :512], packed[..., 640:]), dim=-1),
    )
    return padded, compact


@pytest.mark.parametrize("return_softmax_lse", [True, False])
@pytest.mark.parametrize(
    "kv_dtype,topk",
    [
        pytest.param(torch.uint8, _TOPK, id="e4m3"),
        pytest.param(torch.int8, _TOPK, id="int8"),
        pytest.param(
            torch.uint8, 2051, id="flash-unaligned-2051", marks=pytest.mark.extra_checks
        ),
    ],
)
def test_kv_quant_sparse_flash_attention_rope0(return_softmax_lse, kv_dtype, topk):
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(kv_dtype)
    impl, impl_ref = _accuracy_impls(kv_quant_sparse_flash_attention)
    padded, compact = _rope0_inputs(kv_dtype, topk)
    options = {"return_softmax_lse": return_softmax_lse}
    padded_output = kv_quant_sparse_flash_attention(**padded, **options, impl=impl)
    compact_output = kv_quant_sparse_flash_attention(**compact, **options, impl=impl)
    torch.testing.assert_close(compact_output, padded_output, rtol=0, atol=0)
    if not return_softmax_lse:
        assert compact_output[1].numel() == compact_output[2].numel() == 0
    reference = kv_quant_sparse_flash_attention(**compact, **options, impl=impl_ref)
    assert_accuracy(compact_output, reference, standard=_STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize("kv_dtype", [torch.uint8, torch.int8], ids=["e4m3", "int8"])
def test_kv_quant_sparse_flash_attention_rope0_graph_replay(kv_dtype):
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(kv_dtype)
    if get_skip_acc_check():
        pytest.skip("Graph replay accuracy disabled")
    impl = _npu_impl(kv_quant_sparse_flash_attention)
    _, compact = _rope0_inputs(kv_dtype)

    def run():
        return kv_quant_sparse_flash_attention(
            **compact, return_softmax_lse=False, impl=impl
        )[0]

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()
    compact["sparse_indices"][0, 0, 0] = 128
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(output, run(), rtol=0, atol=0)


def _combined_q(data):
    q = torch.cat((data["query"], data["query_rope"]), dim=-1)
    query, rope = q.split((512, 64), dim=-1)
    return dict(data, query=query, query_rope=rope)


@pytest.mark.parametrize(
    "heads", [pytest.param(8, marks=pytest.mark.extra_checks), 64, 128]
)
@pytest.mark.parametrize("return_lse", [False, True])
def test_packed_fp8_causal_draft_and_verify(heads, return_lse):
    """Respect both the draft's selected prefix and the verifier's causal limit."""
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(torch.uint8)
    impl, impl_ref = _accuracy_impls(kv_quant_sparse_flash_attention)
    data = generate_data(heads, 134, (128, 134, 134, 0, 129), device="cpu")
    # One draft row reuses the first 128 tokens. The next request has four
    # queries with causal bounds 131..134, including an all-padding row.
    ids = data["sparse_indices"]
    ids[0, 0, :128] = torch.arange(128)
    ids[4, 0, :129] = torch.arange(129)
    data["block_table"] = data["block_table"].repeat(2, 1)
    data["actual_seq_lengths_query"] = torch.tensor([1, 5], dtype=torch.int32)
    data["actual_seq_lengths_kv"] = torch.tensor([134, 134], dtype=torch.int32)
    data = {k: v.npu() if torch.is_tensor(v) else v for k, v in data.items()}
    # The same shape can alternate between DCP (pre-masked) and causal FP8.
    # The first verifier row uses 134 entries in mode 0 and 131 in mode 3.
    data["return_softmax_lse"] = return_lse
    before = kv_quant_sparse_flash_attention(**data, impl=impl)
    causal = kv_quant_sparse_flash_attention(**data, sparse_mode=3, impl=impl)
    after = kv_quant_sparse_flash_attention(**data, impl=impl)
    for original, replayed in zip(before, after):
        torch.testing.assert_close(original, replayed, rtol=0, atol=0)
    for mode, actual in ((0, before), (3, causal)):
        expected = kv_quant_sparse_flash_attention(
            **data, sparse_mode=mode, impl=impl_ref
        )
        assert_accuracy(actual, expected, standard=_STANDARD)
        assert torch.count_nonzero(actual[0][3].cpu()) == 0
    if not return_lse:
        combined = kv_quant_sparse_flash_attention(
            **_combined_q(data), sparse_mode=3, impl=impl
        )
        torch.testing.assert_close(combined[0].cpu(), causal[0].cpu(), rtol=0, atol=0)


def test_packed_fp8_causal_short_decode():
    """Exercise the small single-page decode where host submission dominates."""
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(torch.uint8)
    data = generate_data(16, 128, (128,))
    data.update(sparse_mode=3, return_softmax_lse=False)
    executor = check_accuracy(
        kv_quant_sparse_flash_attention, kwargs=data, standard=_STANDARD
    )
    check_performance(executor, enable_perf=True)


@pytest.mark.extra_checks
@pytest.mark.parametrize("split_views", [False, True])
def test_packed_fp8_causal_queued_inputs(split_views):
    """Queue calls with the same shapes and changing draft prefixes and addresses."""
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(torch.uint8)
    impl, impl_ref = _accuracy_impls(kv_quant_sparse_flash_attention)
    data = generate_data(8, 2048, (2048,))
    inputs = []
    for i, valid in enumerate((0, 1, 127, 128, 129, 512, 2042, 2048)):
        query = data["query"] * (-1 if i % 2 else 1)
        rope = data["query_rope"]
        if split_views:
            # Keep a nonzero storage offset and two adjacent views of Q576.
            q = torch.cat((query, rope), dim=-1)
            query, rope = torch.cat((q, q), dim=0)[1:].split((512, 64), dim=-1)
        indices = data["sparse_indices"].clone()
        indices[..., valid:] = -1
        kv = data["packed_kv"].clone()
        inputs.append(
            dict(
                query=query,
                query_rope=rope,
                packed_kv=kv.view(torch.float8_e4m3fn) if split_views else kv,
                sparse_indices=indices,
                block_table=data["block_table"].roll(i, 1),
                actual_seq_lengths_query=data["actual_seq_lengths_query"],
                actual_seq_lengths_kv=torch.full_like(
                    data["actual_seq_lengths_kv"], min(valid + 6, 2048)
                ),
                scale_value=data["scale_value"] if i < 6 else data["scale_value"] / 2,
                sparse_mode=3,
                return_softmax_lse=False,
            )
        )

    outputs = []
    for case in inputs:
        indices = case["sparse_indices"].detach()
        args = dict(case, sparse_indices=indices)
        outputs.append(kv_quant_sparse_flash_attention(**args, impl=impl))
        # Queued descriptors must use the original shape, even if the caller
        # changes the view before the submission thread reads it.
        indices.squeeze_(1)
    assert len({out.data_ptr() for out, _, _ in outputs}) == len(outputs)
    for (out, maximum, total), case in zip(outputs, inputs):
        for stat in (maximum, total):
            assert stat.shape == (0,) and stat.dtype == torch.float32
            assert stat.device == out.device
        expected = kv_quant_sparse_flash_attention(**case, impl=impl_ref)[0]
        assert_accuracy(out, expected, standard=_STANDARD)


@pytest.mark.parametrize(
    "combined_q", [pytest.param(False, marks=pytest.mark.extra_checks), True]
)
def test_packed_fp8_causal_graph_replay(combined_q):
    """The graph must read live TND prefixes and clear skipped rows on replay."""
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(torch.uint8)
    impl, impl_ref = _accuracy_impls(kv_quant_sparse_flash_attention)
    if impl == "torch_native":
        pytest.skip("Graph replay requires an NPU implementation")
    data = generate_data(8, 134, (128,) * 4)
    data["block_table"] = data["block_table"].repeat(2, 1)
    data["actual_seq_lengths_query"] = torch.tensor([2, 4], dtype=torch.int32).npu()
    data["actual_seq_lengths_kv"] = torch.tensor([134, 134], dtype=torch.int32).npu()
    data["sparse_indices"][..., :128] = torch.arange(128, dtype=torch.int32).npu()
    data.update(sparse_mode=3, return_softmax_lse=False)
    if combined_q:
        data = _combined_q(data)

    for _ in range(3):
        kv_quant_sparse_flash_attention(**data, impl=impl)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = kv_quant_sparse_flash_attention(**data, impl=impl)[0]
    for prefix in ([0, 4], [1, 2], [3, 4], [0, 0]):
        data["actual_seq_lengths_query"].copy_(torch.tensor(prefix, dtype=torch.int32))
        graph.replay()
        actual = output.cpu()
        if prefix[-1]:
            reference = kv_quant_sparse_flash_attention(**data, impl=impl_ref)[0]
            assert_accuracy(
                actual[: prefix[-1]], reference[: prefix[-1]].cpu(), standard=_STANDARD
            )
        assert not actual[prefix[-1] :].count_nonzero()


@pytest.mark.extra_checks
def test_packed_fp8_single_tile_output_rounding():
    """The single-tile path must use the same BF16 rounding as the final cast."""
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(torch.uint8)
    if get_skip_acc_check():
        pytest.skip("Rounding accuracy disabled")
    impl = _npu_impl(kv_quant_sparse_flash_attention)
    data = generate_data(8, 2, (2,), device="cpu")
    # Equal scores give a mean exactly halfway between 1 and the next BF16.
    data["query"].zero_()
    data["query_rope"].zero_()
    packed = data["packed_kv"]
    packed[..., :512] = torch.ones(512).to(torch.float8_e4m3fn).view(torch.uint8)
    packed[..., 640:].view(torch.float32).fill_(1.0)
    packed[0, 1, :, 640:].view(torch.float32).fill_(1.0 + 2**-7)
    data = {k: v.npu() if torch.is_tensor(v) else v for k, v in data.items()}
    output = kv_quant_sparse_flash_attention(
        **data, sparse_mode=3, return_softmax_lse=False, impl=impl
    )[0]
    assert torch.all(output.cpu() == 1.0 + 2**-7)
