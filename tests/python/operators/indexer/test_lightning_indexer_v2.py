"""DeepSeek candidate selection and Qwen paged indexer coverage."""

from itertools import accumulate

import pytest
import torch
from sgl_kernel_npu.operators.indexer import (
    lightning_indexer_v2,
    lightning_indexer_v2_metadata,
    sparse_lightning_indexer,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance


@pytest.fixture(scope="module", autouse=True)
def require_cann_9_2_0():
    from sgl_kernel_npu.operators.utils.cann import detect_cann_version

    version = detect_cann_version()
    if version != "9.2.0":
        pytest.skip(f"Lightning Indexer V2 requires CANN 9.2.0 (found {version})")


def generate_test_data(nq):
    # Model dimensions only; activations are generated rather than captured:
    # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/517ef62/config.json
    # Ratio-1 source/consumer layers: H=32, D=128, TopK=512, 2048 blocks of 8.
    torch.manual_seed(42)
    q = torch.randn(1, nq, 32, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 32768, 1, 128, dtype=torch.bfloat16)
    k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype) * 128**0.5
    w = torch.randn(1, nq, 32, dtype=torch.float32) / (128 * 32) ** 0.5
    return q, k, w, 512


def canonical(outputs):
    # Upstream does not promise TopK slot order; keep values paired with indices.
    out = list(outputs)
    out[0], order = out[0].sort(dim=-1)
    if out[1].numel():
        out[1] = out[1].gather(-1, order)
    if len(out) == 4 and out[2].numel():
        out[2] = out[2].sort(dim=-1).values
    return tuple(out)


def check_operator(operator, args, kwargs, *, enable_perf=False):
    executor = make_executor(operator, args=args, kwargs=kwargs)
    if get_skip_acc_check():
        require_test_impl(operator, executor.impl)
    else:
        require_distinct_impls(operator, executor.impl, executor.impl_ref)
        actual = canonical(operator(*args, **kwargs, impl=executor.impl))
        reference = canonical(operator(*args, **kwargs, impl=executor.impl_ref))
        assert_accuracy(actual, reference)
        executor.accuracy_checked = True
    check_performance(executor, enable_perf=enable_perf)


@pytest.mark.parametrize(
    "nq",
    [
        pytest.param(16, id="DeepSeek-V4.1-Flash-chunked-prefill"),
        pytest.param(1, id="DeepSeek-V4.1-Flash-decode"),
    ],
)
@pytest.mark.parametrize(
    "operator",
    [
        pytest.param(lightning_indexer_v2, id="source"),
        pytest.param(sparse_lightning_indexer, id="consumer"),
    ],
)
def test_lightning_indexer(operator, nq):
    if get_hardware().generation == Generation.ARCH35:
        pytest.skip("Candidate block selection requires arch22")
    args = generate_test_data(nq)
    kwargs = dict(mask_mode=3, return_value=1)
    executor = make_executor(operator)
    require_test_impl(operator, executor.impl)
    if operator is lightning_indexer_v2:
        kwargs.update(candidate_topk_blocks=2048, candidate_block_size=8)
    else:
        # Reuse the source's candidates, as in subsequent model layers.
        candidates = lightning_indexer_v2(
            *args,
            mask_mode=3,
            candidate_topk_blocks=2048,
            candidate_block_size=8,
            impl=executor.impl,
        )[2]
        args += (candidates,)
        kwargs["candidate_block_size"] = 8
    check_operator(operator, args, kwargs, enable_perf=nq == 1)


@pytest.mark.parametrize("nq", [pytest.param(1, id="DeepSeek-V4.1-Flash-metadata")])
def test_lightning_indexer_metadata(nq):
    args = generate_test_data(nq)
    executor = make_executor(lightning_indexer_v2)
    require_test_impl(lightning_indexer_v2_metadata, executor.impl)
    # There is no independent backend for opaque scheduling data. Check its
    # contract, then compare the combined main call against its Torch reference.
    metadata = lightning_indexer_v2_metadata(
        32,
        1,
        128,
        512,
        batch_size=1,
        max_seqlen_q=nq,
        max_seqlen_k=32768,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=3,
        cmp_ratio=1,
        impl=executor.impl,
    )
    # LightningIndexerV2Metadata uses 8 int32 entries per AIC/AIV core.
    # The total length is rounded up to a multiple of 1024 entries.
    properties = torch.npu.get_device_properties(args[0].device)
    entries = 8 * (properties.cube_core_num + properties.vector_core_num)
    alignment = 1024
    assert metadata.dtype == torch.int32
    assert metadata.shape == ((entries + alignment - 1) // alignment * alignment,)
    check_operator(lightning_indexer_v2, args, dict(mask_mode=3, metadata=metadata))


qwen_perf_shapes = [(128, 4, 128)]  # 32 requests verifying 4 tokens each.


def generate_qwen_data(q_lens, kv_lens):
    """Pack queries and interleave the requests' physical key pages."""
    batch = len(q_lens)
    cu_q = list(accumulate(q_lens, initial=0))
    q = torch.ones(cu_q[-1], 4, 128, dtype=torch.bfloat16)
    w = torch.full(q.shape[:-1], 128**-0.5, dtype=torch.float32)
    # A 128-token page holds 32 keys after 4:1 compression.
    ratio, page_size, topk = 4, 32, 512
    pages_per_req = (max(kv_lens) // ratio + page_size - 1) // page_size
    k = torch.zeros(batch, pages_per_req * page_size, 1, 128, dtype=q.dtype)

    # With Q = 1, blocks 0..511 win until the highest-scoring block becomes
    # visible. It replaces block i in request i, so swapped pages change the result.
    k[:, :topk] = 2
    expected = torch.arange(topk, dtype=torch.int32).repeat(cu_q[-1], 1, 1)
    for i, length in enumerate(kv_lens):
        blocks, tail = divmod(length, ratio)
        k[i, i] = 1
        k[i, blocks - 1] = 3
        # The token completing the block and all tail tokens can see it.
        # For 4097..4100 tokens, only the fourth query can see block 1024.
        first_visible = max(cu_q[i], cu_q[i + 1] - tail - 1)
        expected[first_visible : cu_q[i + 1], 0, i] = blocks - 1

    k = k.view(batch, pages_per_req, page_size, 1, 128)
    k = k.transpose(0, 1).reshape(-1, page_size, 1, 128)
    pages = torch.arange(k.size(0), dtype=torch.int32).view(-1, batch).T.contiguous()
    lengths = torch.tensor(kv_lens, dtype=torch.int32)
    options = dict(
        cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32),
        seqused_k=lengths // ratio,
        cmp_residual_k=lengths % ratio,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    return (q, k, w, topk), options, pages, expected


@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        # Prefill skips the first 2051 tokens per request (at most 512 full blocks).
        pytest.param(
            (2045, 6141), (4096, 8192), id="qwen3-8-flash-next-prefill-b2-t8186"
        ),
        pytest.param(
            (1,) * 32, tuple(range(4096, 4128)), id="qwen3-8-flash-next-decode-b32"
        ),
        pytest.param(
            (4,) * 32,
            (4097, 4098, 4099, 4100) * 8,
            id="qwen3-8-flash-next-verify-b32-w4-cross-block",
        ),
    ],
)
def test_qwen_paged_indexer(q_lens, kv_lens):
    impl, _ = get_test_impls()
    require_test_impl(lightning_indexer_v2, impl)
    args, options, pages, expected = generate_qwen_data(q_lens, kv_lens)
    q, k, _, topk = args
    if get_hardware().generation == Generation.ARCH35:
        require_test_impl(lightning_indexer_v2_metadata, impl)
        options["metadata"] = lightning_indexer_v2_metadata(
            q.size(1),
            k.size(2),
            q.size(2),
            topk,
            batch_size=len(q_lens),
            impl=impl,
            **options,
        )
    options["block_table"] = pages
    executor = make_executor(lightning_indexer_v2, args=args, kwargs=options)
    if not get_skip_acc_check():
        indices, _ = executor()
        assert_accuracy(indices.sort(dim=-1).values, expected.sort(dim=-1).values)
        executor.accuracy_checked = True
    check_performance(executor, enable_perf=q.shape in qwen_perf_shapes)
