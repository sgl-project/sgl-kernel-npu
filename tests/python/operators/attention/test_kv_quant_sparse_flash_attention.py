"""Packed MLA sparse attention accuracy and performance on Ascend."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import require_test_impl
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


def generate_data(
    heads, kv_len, selected_counts, device="npu", *, kv_dtype=torch.uint8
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
    indices = torch.full((tokens, 1, _TOPK), -1, dtype=torch.int32, device="cpu")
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

    require_test_impl(kv_quant_sparse_flash_attention, "ascendc")
    data = generate_data(32, 1, (1,), kv_dtype=_hardware_kv_dtype())
    data["packed_kv"] = data["packed_kv"][..., :-1].contiguous()
    with pytest.raises(RuntimeError, match="packed KV must be uint8"):
        kv_quant_sparse_flash_attention(**data, impl="ascendc")


def _rope0_inputs(kv_dtype):
    padded = generate_data(8, 260, (2, 129, 0), kv_dtype=kv_dtype)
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
@pytest.mark.parametrize("kv_dtype", [torch.uint8, torch.int8], ids=["e4m3", "int8"])
def test_kv_quant_sparse_flash_attention_rope0(return_softmax_lse, kv_dtype):
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    require_test_impl(kv_quant_sparse_flash_attention, "ascendc")
    _require_kv_dtype(kv_dtype)
    padded, compact = _rope0_inputs(kv_dtype)
    options = {"return_softmax_lse": return_softmax_lse}
    padded_output = kv_quant_sparse_flash_attention(**padded, **options)
    compact_output = kv_quant_sparse_flash_attention(**compact, **options)
    torch.testing.assert_close(compact_output, padded_output, rtol=0, atol=0)
    if not return_softmax_lse:
        assert compact_output[1].numel() == compact_output[2].numel() == 0
    check_accuracy(
        kv_quant_sparse_flash_attention,
        kwargs=compact | options,
        standard=_STANDARD,
    )


def test_packed_fp8_rope0_queued_inputs():
    """Queue RoPE0 calls with new buffers and the Flash index width of 2051."""
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    require_test_impl(kv_quant_sparse_flash_attention, "ascendc")
    _require_kv_dtype(torch.uint8)
    _, compact = _rope0_inputs(torch.uint8)
    cases = []
    for i, count in enumerate((129, 0, 1, 128, 127, 129)):
        case = {k: v.clone() if torch.is_tensor(v) else v for k, v in compact.items()}
        indices = torch.nn.functional.pad(case["sparse_indices"], (0, 3), value=-1)
        indices[..., count:] = -1
        case["sparse_indices"] = indices
        case["query"].mul_(-1 if i % 2 else 1)
        case["block_table"] = case["block_table"].roll(i, 1)
        case["scale_value"] *= 0.5 if i in (3, 4) else 1.0
        cases.append(case)

    outputs = [
        kv_quant_sparse_flash_attention(**case, return_softmax_lse=False)
        for case in cases
    ]
    assert len({out.data_ptr() for out, _, _ in outputs}) == len(cases)
    for (out, maximum, total), case in zip(outputs, cases):
        assert maximum.numel() == total.numel() == 0
        expected = kv_quant_sparse_flash_attention(**case, impl="torch_native")[0]
        torch.testing.assert_close(out.cpu(), expected.cpu(), atol=0.02, rtol=0.03)


@pytest.mark.extra_checks
@pytest.mark.parametrize("kv_dtype", [torch.uint8, torch.int8], ids=["e4m3", "int8"])
def test_kv_quant_sparse_flash_attention_rope0_graph_replay(kv_dtype):
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    require_test_impl(kv_quant_sparse_flash_attention, "ascendc")
    _require_kv_dtype(kv_dtype)
    _, compact = _rope0_inputs(kv_dtype)

    def run():
        return kv_quant_sparse_flash_attention(**compact, return_softmax_lse=False)[0]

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


@pytest.mark.parametrize("heads", [8, 64, 128])
@pytest.mark.parametrize("return_lse", [False, True])
def test_packed_fp8_causal_draft_and_verify(heads, return_lse):
    """Respect both the draft's selected prefix and the verifier's causal limit."""
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(torch.uint8)
    require_test_impl(kv_quant_sparse_flash_attention, "ascendc")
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
    before = kv_quant_sparse_flash_attention(**data, impl="ascendc")
    causal = kv_quant_sparse_flash_attention(**data, sparse_mode=3, impl="ascendc")
    after = kv_quant_sparse_flash_attention(**data, impl="ascendc")
    for original, replayed in zip(before, after):
        torch.testing.assert_close(original, replayed, rtol=0, atol=0)
    for mode, actual in ((0, before), (3, causal)):
        expected = kv_quant_sparse_flash_attention(
            **data, sparse_mode=mode, impl="torch_native"
        )
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(
                result.cpu(), reference.cpu(), atol=0.02, rtol=0.03
            )
        assert torch.count_nonzero(actual[0][3].cpu()) == 0
    if not return_lse:
        combined = kv_quant_sparse_flash_attention(
            **_combined_q(data), sparse_mode=3, impl="ascendc"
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


@pytest.mark.parametrize("impl", ["auto", "ascendc"])
@pytest.mark.parametrize("split_views", [False, True])
def test_packed_fp8_causal_queued_inputs(impl, split_views):
    """Queue calls with the same shapes and changing draft prefixes and addresses."""
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(torch.uint8)
    require_test_impl(kv_quant_sparse_flash_attention, "ascendc")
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
        expected = kv_quant_sparse_flash_attention(**case, impl="torch_native")[0]
        torch.testing.assert_close(out.cpu(), expected.cpu(), atol=0.02, rtol=0.03)


@pytest.mark.parametrize("combined_q", [False, True])
def test_packed_fp8_causal_graph_replay(combined_q):
    """The graph must read live TND prefixes and clear skipped rows on replay."""
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(torch.uint8)
    require_test_impl(kv_quant_sparse_flash_attention, "ascendc")
    data = generate_data(8, 134, (128,) * 4)
    data["block_table"] = data["block_table"].repeat(2, 1)
    data["actual_seq_lengths_query"] = torch.tensor([2, 4], dtype=torch.int32).npu()
    data["actual_seq_lengths_kv"] = torch.tensor([134, 134], dtype=torch.int32).npu()
    data["sparse_indices"][..., :128] = torch.arange(128, dtype=torch.int32).npu()
    data.update(sparse_mode=3, return_softmax_lse=False)
    if combined_q:
        data = _combined_q(data)

    for _ in range(3):
        kv_quant_sparse_flash_attention(**data)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = kv_quant_sparse_flash_attention(**data)[0]
    for prefix in ([0, 4], [1, 2], [3, 4], [0, 0]):
        data["actual_seq_lengths_query"].copy_(torch.tensor(prefix, dtype=torch.int32))
        graph.replay()
        actual = output.cpu()
        if prefix[-1]:
            reference = kv_quant_sparse_flash_attention(**data, impl="torch_native")[0]
            torch.testing.assert_close(
                actual[: prefix[-1]],
                reference[: prefix[-1]].cpu(),
                atol=0.02,
                rtol=0.03,
            )
        assert not actual[prefix[-1] :].count_nonzero()


def test_packed_fp8_single_tile_output_rounding():
    """The single-tile path must use the same BF16 rounding as the final cast."""
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    _require_kv_dtype(torch.uint8)
    require_test_impl(kv_quant_sparse_flash_attention, "ascendc")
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
        **data, sparse_mode=3, return_softmax_lse=False, impl="ascendc"
    )[0]
    assert torch.all(output.cpu() == 1.0 + 2**-7)
