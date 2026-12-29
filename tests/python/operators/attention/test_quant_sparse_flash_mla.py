"""GLM-5.3-Flash HiF8 attention with paged, explicitly selected keys."""

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators import attention

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# (batch, query width, page size, KPool width)
shapes = [
    pytest.param((1, 1, 128, 2048), id="decode-single-key"),
    pytest.param((1, 4, 128, 2048), id="nextn-cross-page"),
    pytest.param((1, 4, 64, 2051), id="nextn-kpool-tail"),
    pytest.param((16, 1, 128, 2051), id="glm53-tp8-decode-bs16"),
    pytest.param((16, 4, 128, 2051), id="glm53-tp8-nextn-bs16"),
]
perf_shape = [(16, 1, 128, 2051), (16, 4, 128, 2051)]
standard = {"torch.bfloat16": AccuracyStandard(atol=0.02, rtol=0.01)}


def _encode(x, scale):
    return torch_npu.npu_quantize(
        x, scale.reciprocal().bfloat16(), None, torch_npu.hifloat8, -1, False
    )


def generate_data(batch, width, page_size, topk):
    heads = 16
    rows = batch * width
    # Decode covers full KPool rows. The small cases isolate page translation.
    pages = 2 if batch == 1 else (topk + page_size - 1) // page_size
    q_scale = torch.tensor([0.5], dtype=torch.float32)
    k_scale = torch.tensor([0.25], dtype=torch.float32)
    q = torch.zeros(rows, heads, 512, dtype=torch.bfloat16)
    kv = torch.zeros(batch * pages, page_size, 1, 512, dtype=torch.bfloat16)
    indices = torch.full((rows, 1, topk), -1, dtype=torch.int32)
    if batch == 1:
        q[..., 0] = 2
        kv[1, 0] = 1
        kv[0, 0] = 2
        indices[:, 0, 0] = 0
        indices[1:, 0, 1] = page_size
        kv_len = page_size + width
    else:
        torch.manual_seed(428)
        q.normal_(std=0.25)
        kv.normal_(std=0.25)
        kv_len = topk + width - 1
        indices[:] = torch.arange(topk, dtype=torch.int32)

    common = dict(
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32) * width,
        seqused_q=torch.full((batch,), width, dtype=torch.int32),
        seqused_ori_kv=torch.full((batch,), kv_len, dtype=torch.int32),
        ori_topk_length=(indices >= 0).sum(-1, dtype=torch.int32),
        cmp_ratio=1,
        ori_mask_mode=0,
        cmp_mask_mode=0,
        ori_win_left=-1,
        ori_win_right=-1,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    metadata_kwargs = dict(
        num_heads_q=heads,
        num_heads_kv=1,
        head_dim=512,
        batch_size=batch,
        max_seqlen_q=width,
        max_seqlen_ori_kv=pages * page_size,
        max_seqlen_cmp_kv=0,
        ori_topk=topk,
        cmp_topk=0,
        has_ori_kv=True,
        has_cmp_kv=False,
        **common,
    )
    kwargs = dict(
        q_descale=q_scale,
        ori_kv=_encode(kv, k_scale),
        ori_kv_descale=k_scale,
        ori_block_table=torch.arange(batch * pages, dtype=torch.int32)
        .view(batch, pages)
        .flip(1),
        ori_sparse_indices=indices,
        sinks=torch.full((heads,), torch.finfo(torch.float32).min, dtype=torch.float32),
        softmax_scale=0.5 if batch == 1 else 512**-0.5,
        topk_value_mode=1,
        return_softmax_lse=False,
        **common,
    )
    return _encode(q, q_scale), metadata_kwargs, kwargs


@pytest.mark.parametrize("shape", shapes)
def test_quant_sparse_flash_mla(shape):
    impl, _ = get_test_impls()
    producer = attention.quant_sparse_flash_mla_metadata
    require_test_impl(producer, impl)
    q, metadata_kwargs, kwargs = generate_data(*shape)
    plan = producer(impl=impl, **metadata_kwargs)
    # The independent reference uses logical lengths and ignores opaque CANN
    # bytes. Only the native reader consumes the plan under test.
    executor = check_accuracy(
        attention.quant_sparse_flash_mla,
        args=(q,),
        kwargs=dict(metadata=plan, **kwargs),
        standard=standard,
        result_transform=lambda result: result[0],  # LSE is disabled.
    )
    check_performance(executor, enable_perf=shape in perf_shape)
