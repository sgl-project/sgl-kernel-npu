"""In-place logical-to-physical KV-index conversion with graph-safe metadata."""

import importlib

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.attention import convert_kv_index
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
from sgl_kernel_npu.operators.utils.registry import UnsupportedGenerationError

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    require_test_impl,
    skip_unless_tilelang_available,
)
from tests.python.utils.performance import check_performance

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="This operator targets arch22 and arch35",
)

# (bsz, seqlen_q, topk_tokens, max_num_blocks, block_size); no model constants.
perf_shape = [(64, 1, 1024, 4096, 16)]


def generate_data(
    bsz,
    seqlen_q,
    topk_tokens,
    max_num_blocks=4096,
    block_size=16,
    *,
    seed=0,
    full_context=False,
):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    topk_idxs = torch.randint(
        0,
        max_num_blocks * block_size,
        (bsz, seqlen_q, topk_tokens),
        generator=generator,
        dtype=torch.int32,
        device="cpu",
    )
    if full_context:
        context_lens = torch.full(
            (bsz, seqlen_q),
            max_num_blocks * block_size,
            dtype=torch.int32,
            device="cpu",
        )
    else:
        # Include rows longer than topk_tokens and shorter than topk_tokens.
        context_lens = torch.randint(
            0,
            topk_tokens + 1,
            (bsz, seqlen_q),
            generator=generator,
            dtype=torch.int32,
            device="cpu",
        )
        context_lens.view(-1)[::2] = topk_tokens + 1
    # Keep physical block ids below the table width so repeated in-place calls
    # remain in-bounds during profiling warmup/active iterations.
    block_tables = torch.randint(
        0,
        max(1, max_num_blocks),
        (bsz, max_num_blocks),
        generator=generator,
        dtype=torch.int32,
        device="cpu",
    )
    return (
        topk_idxs.to("npu"),
        block_size,
        context_lens.to("npu"),
        block_tables.to("npu"),
    )


@pytest.mark.parametrize(
    "bsz,seqlen_q,topk_tokens,max_num_blocks,block_size,seed",
    [
        pytest.param(17, 1, 512, 4096, 16, 0, id="decode-b17-k512"),
        pytest.param(17, 4, 1024, 4096, 16, 1, id="verify-b17-s4-k1024"),
        pytest.param(
            64,
            1,
            1024,
            4096,
            16,
            2,
            id="perf-decode-b64-k1024",
        ),
        pytest.param(1, 1, 1, 4, 1, 3, id="edge-single-token-page-size1"),
        pytest.param(2, 3, 64, 1024, 64, 4, id="edge-block64-s3-k64"),
        pytest.param(
            1,
            2,
            4096,
            4096,
            16,
            5,
            id="edge-max-k4096",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_convert_kv_index_accuracy(
    bsz, seqlen_q, topk_tokens, max_num_blocks, block_size, seed
):
    args = generate_data(
        bsz, seqlen_q, topk_tokens, max_num_blocks, block_size, seed=seed
    )
    topk_idxs = args[0]
    pointer = topk_idxs.data_ptr()
    executor = check_accuracy(
        convert_kv_index,
        kwargs={
            "topk_idxs": args[0],
            "block_size": args[1],
            "context_lens": args[2],
            "block_tables": args[3],
        },
        mutable_kwargs=("topk_idxs",),
    )
    assert executor() is None
    assert topk_idxs.data_ptr() == pointer
    check_performance(
        executor,
        enable_perf=(bsz, seqlen_q, topk_tokens, max_num_blocks, block_size)
        in perf_shape,
    )


@skip_unless_tilelang_available()
@pytest.mark.parametrize(
    "bsz,seqlen_q,topk_tokens,max_num_blocks,block_size,seed",
    [
        pytest.param(17, 1, 512, 4096, 16, 10, id="tilelang-b17-k512"),
        pytest.param(2, 4, 1024, 4096, 16, 11, id="tilelang-s4-k1024"),
        pytest.param(1, 1, 1, 4, 1, 12, id="tilelang-edge-k1"),
    ],
)
def test_convert_kv_index_tilelang_explicit(
    bsz, seqlen_q, topk_tokens, max_num_blocks, block_size, seed
):
    args = generate_data(
        bsz, seqlen_q, topk_tokens, max_num_blocks, block_size, seed=seed
    )
    executor = check_accuracy(
        convert_kv_index,
        kwargs={
            "topk_idxs": args[0],
            "block_size": args[1],
            "context_lens": args[2],
            "block_tables": args[3],
        },
        impl="tilelang",
        impl_ref="torch_native",
        mutable_kwargs=("topk_idxs",),
    )
    assert executor() is None


@skip_unless_tilelang_available()
@pytest.mark.extra_checks
def test_convert_kv_index_masks_invalid_positions_before_gather():
    topk_idxs, block_size, context_lens, block_tables = generate_data(
        2, 3, 64, max_num_blocks=8, block_size=16, seed=13
    )
    valid_len = 17
    context_lens.fill_(valid_len)
    # Invalid positions may contain uninitialized garbage outside block_tables.
    invalid_len = topk_idxs.shape[-1] - valid_len
    garbage = torch.tensor(
        [2**30, -(2**30), 10**6], dtype=torch.int32, device=topk_idxs.device
    ).repeat(
        topk_idxs.shape[0],
        topk_idxs.shape[1],
        (invalid_len + 2) // 3,
    )[
        ..., :invalid_len
    ]
    topk_idxs[..., valid_len:] = garbage
    kwargs = {
        "topk_idxs": topk_idxs,
        "block_size": block_size,
        "context_lens": context_lens,
        "block_tables": block_tables,
    }
    check_accuracy(
        convert_kv_index,
        kwargs=kwargs,
        impl="tilelang",
        impl_ref="torch_native",
        mutable_kwargs=("topk_idxs",),
    )


@skip_unless_tilelang_available()
@pytest.mark.extra_checks
def test_convert_kv_index_graph_replay():
    topk_idxs, block_size, context_lens, block_tables = generate_data(
        2, 2, 128, max_num_blocks=64, block_size=16, seed=40
    )
    warmup = topk_idxs.clone()
    convert_kv_index(warmup, block_size, context_lens, block_tables, impl="tilelang")

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        convert_kv_index(
            topk_idxs, block_size, context_lens, block_tables, impl="tilelang"
        )
    stream.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        convert_kv_index(
            topk_idxs, block_size, context_lens, block_tables, impl="tilelang"
        )

    new_topk, _, new_context, new_tables = generate_data(
        2, 2, 128, max_num_blocks=64, block_size=16, seed=41
    )
    topk_idxs.copy_(new_topk)
    context_lens.copy_(new_context)
    block_tables.copy_(new_tables)
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()

    expected = new_topk.clone()
    convert_kv_index(expected, block_size, new_context, new_tables, impl="torch_native")
    assert torch.equal(topk_idxs, expected)


def test_convert_kv_index_tilelang_unsupported_on_arch22():
    if get_hardware().generation is not Generation.ARCH22:
        pytest.skip("arch22-only unsupported-generation check")
    topk_idxs, block_size, context_lens, block_tables = generate_data(
        2, 1, 64, max_num_blocks=64, block_size=16
    )
    with pytest.raises(UnsupportedGenerationError):
        convert_kv_index(
            topk_idxs, block_size, context_lens, block_tables, impl="tilelang"
        )


@skip_unless_tilelang_available()
def test_convert_kv_index_disable_tilelang_env_fallback(monkeypatch):
    convert_op = importlib.import_module(
        "sgl_kernel_npu.operators.attention.convert_kv_index"
    )
    from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available

    args = generate_data(4, 2, 128, max_num_blocks=512, block_size=16, seed=20)
    monkeypatch.setenv("SGL_NPU_DISABLE_TILELANG", "1")
    assert not tilelang_available()

    original = convert_op._torch_native_impl
    calls = []

    def spy(*a, **kw):
        calls.append(True)
        return original(*a, **kw)

    with monkeypatch.context() as context:
        context.setattr(convert_op, "_torch_native_impl", spy)
        context.setattr(
            convert_op,
            "_get_tilelang_mod",
            lambda: (_ for _ in ()).throw(
                AssertionError("auto must not call TileLang when disabled")
            ),
        )
        executor = check_accuracy(
            convert_kv_index,
            kwargs={
                "topk_idxs": args[0],
                "block_size": args[1],
                "context_lens": args[2],
                "block_tables": args[3],
            },
            impl="auto",
            impl_ref="torch_native",
            mutable_kwargs=("topk_idxs",),
        )
        if not executor.accuracy_checked:
            executor()
    assert calls

    check_accuracy(
        convert_kv_index,
        kwargs={
            "topk_idxs": args[0],
            "block_size": args[1],
            "context_lens": args[2],
            "block_tables": args[3],
        },
        impl="tilelang",
        impl_ref="torch_native",
        mutable_kwargs=("topk_idxs",),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("impl", ["torch_native", "tilelang"])
@pytest.mark.parametrize(
    "bad",
    [
        "topk_2d",
        "context_3d",
        "table_1d",
        "topk_dtype",
        "context_dtype",
        "table_dtype",
        "topk_noncontiguous",
        "context_noncontiguous",
        "table_noncontiguous",
        "block_size_zero",
        "batch_mismatch",
        "context_shape",
        "k_not_power_of_two",
        "k_too_large",
    ],
)
def test_convert_kv_index_rejects_invalid_metadata(bad, impl):
    if impl == "tilelang":
        from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available

        if not tilelang_available():
            pytest.skip("TileLang is unavailable")
    topk_idxs, block_size, context_lens, block_tables = generate_data(
        2, 2, 64, max_num_blocks=64, block_size=16, seed=30
    )
    if bad == "topk_2d":
        topk_idxs = topk_idxs[:, 0]
    elif bad == "context_3d":
        context_lens = context_lens.unsqueeze(-1)
    elif bad == "table_1d":
        block_tables = block_tables[0]
    elif bad == "topk_dtype":
        topk_idxs = topk_idxs.long()
    elif bad == "context_dtype":
        context_lens = context_lens.long()
    elif bad == "table_dtype":
        block_tables = block_tables.long()
    elif bad == "topk_noncontiguous":
        topk_idxs = torch.empty(
            (*topk_idxs.shape[:-1], topk_idxs.shape[-1] * 2),
            dtype=torch.int32,
            device=topk_idxs.device,
        )[..., ::2]
    elif bad == "context_noncontiguous":
        context_lens = torch.empty(
            (2, 2, 2), dtype=torch.int32, device=context_lens.device
        )[..., 0]
    elif bad == "table_noncontiguous":
        block_tables = torch.empty(
            (2, 64, 2), dtype=torch.int32, device=block_tables.device
        )[..., 0]
    elif bad == "block_size_zero":
        block_size = 0
    elif bad == "batch_mismatch":
        block_tables = torch.zeros(
            (1, 64), dtype=torch.int32, device=block_tables.device
        )
    elif bad == "context_shape":
        context_lens = torch.zeros(
            (2, 3), dtype=torch.int32, device=context_lens.device
        )
    elif bad == "k_not_power_of_two":
        topk_idxs = topk_idxs[..., :3].contiguous()
    elif bad == "k_too_large":
        topk_idxs = torch.zeros(
            (2, 2, 4096 * 2), dtype=torch.int32, device=topk_idxs.device
        )
    else:
        raise AssertionError(bad)

    with pytest.raises(ValueError):
        convert_kv_index(topk_idxs, block_size, context_lens, block_tables, impl=impl)
