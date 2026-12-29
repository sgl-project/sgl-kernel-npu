"""CPU contracts: exercise the public dispatcher, replacing only hardware and CANN."""

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[2] / "python/sgl_kernel_npu/sgl_kernel_npu"
IMPL = "cann_ops_transformer_a3_int8"
CANDIDATES = dict(candidate_topk_blocks=2048, candidate_block_size=8)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    # Use the real package exports and import-time dispatch, not an installed wheel.
    name = "_test_a3_int8_kernel"
    package = ModuleType(name)
    package.__path__ = [str(SOURCE)]
    monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "acl", None)
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))

    def load(soc=250, sdk="9.2.0"):
        (tmp_path / "version.cfg").write_text(f"version={sdk}\n")
        npu = SimpleNamespace(_C=SimpleNamespace(_npu_get_soc_version=lambda: soc))
        monkeypatch.setitem(sys.modules, "torch_npu", npu)
        ops = Mock()
        if sdk == "9.1.0":
            recipes = SimpleNamespace(
                npu_quant_lightning_indexer=ops.npu_quant_lightning_indexer,
                npu_quant_lightning_indexer_metadata=ops.npu_quant_lightning_indexer_metadata,
            )
            monkeypatch.setitem(
                sys.modules,
                f"{name}._third_party",
                SimpleNamespace(sgl_cann_recipes_infer=recipes),
            )
        else:
            monkeypatch.setitem(
                sys.modules,
                f"{name}._third_party.sgl_ops_transformer_dsv4",
                SimpleNamespace(ops=ops),
            )
        modules = {
            op: importlib.import_module(f"{name}.operators.{op}")
            for op in ("attention", "indexer", "mem_cache")
        }
        return SimpleNamespace(**modules, ops=ops)

    yield load
    for key in list(sys.modules):
        if key.startswith(name + "."):
            del sys.modules[key]


@pytest.mark.parametrize("page,slot_dtype", [(64, torch.int32), (128, torch.int64)])
def test_writer_shares_signed_cache_and_passes_sentinel(runtime, page, slot_dtype):
    api = runtime()
    cache = torch.zeros(2, page, 1, 608, dtype=torch.int8)
    x = torch.randn(3, 512, dtype=torch.bfloat16)
    slots = torch.tensor([page, -1, 0], dtype=slot_dtype)
    result = api.mem_cache.kv_compress_epilog(
        cache, x, slots, quant_mode="int8_bf16", quant_group_size=64, impl=IMPL
    )
    args, kwargs = api.ops.kv_compress_epilog.call_args
    assert result is cache and args[0].data_ptr() == cache.data_ptr()
    assert args[0].dtype == torch.uint8 and args[0].shape == cache.shape
    assert args[1] is x and args[2] is slots and slots.tolist() == [page, -1, 0]
    assert kwargs == dict(
        quant_mode="int8_bf16", quant_group_size=64, round_scale=True, x_scale=1.0
    )
    args[0][1, 0, 0, 0] = 255
    assert cache[1, 0, 0, 0] == -1


@pytest.mark.parametrize("ratio", [None, 1, 2])
def test_mla_reads_signed_kv_and_preserves_schedule(runtime, ratio):
    api = runtime()
    q = torch.empty(2, 64, 512, dtype=torch.bfloat16)
    common = dict(
        quant_mode=1,
        cmp_ratio=ratio or 1,
        layout_q="TND",
        layout_kv="PA_BBND",
        seqused_ori_kv=torch.tensor([513, 514], dtype=torch.int32),
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
        rope_head_dim=64,
    )
    pages = dict(ori_kv=torch.empty(3, 128, 1, 608, dtype=torch.int8))
    if ratio:
        pages.update(
            cmp_kv=torch.empty(3, 128 // ratio, 1, 608, dtype=torch.int8),
            cmp_sparse_indices=torch.empty(2, 1, 512, dtype=torch.int32),
        )
        common["seqused_cmp_kv"] = common["seqused_ori_kv"] // ratio
    if ratio == 2:
        common["cmp_residual_kv"] = common["seqused_ori_kv"] % ratio
    geometry = dict(
        num_heads_q=64, num_heads_kv=1, head_dim=512, has_cmp_kv=bool(ratio)
    )
    meta = api.attention.mixed_quant_sparse_flash_mla_metadata(
        impl=IMPL, **geometry, **common
    )
    api.ops.mixed_quant_sparse_flash_mla_metadata.assert_called_once_with(
        **geometry, **common
    )
    result = api.attention.mixed_quant_sparse_flash_mla(
        q, impl=IMPL, metadata=meta, **pages, **common
    )
    api.ops.mixed_quant_sparse_flash_mla.assert_called_once_with(
        q, metadata=meta, softmax_scale=1.0, **pages, **common
    )
    assert result is api.ops.mixed_quant_sparse_flash_mla.return_value


@pytest.mark.parametrize(
    "dtype,width,mode,group",
    [
        (torch.uint8, 608, "int8_bf16", 64),
        (torch.int8, 528, "int8_bf16", 64),
        (torch.int8, 608, "fp8_bf16", 64),
        (torch.int8, 608, "int8_bf16", 32),
    ],
)
def test_writer_rejects_incompatible_storage(runtime, dtype, width, mode, group):
    api = runtime()
    with pytest.raises(ValueError, match="608|int8_bf16"):
        api.mem_cache.kv_compress_epilog(
            torch.empty(1, 64, 1, width, dtype=dtype),
            None,
            None,
            impl=IMPL,
            quant_mode=mode,
            quant_group_size=group,
        )
    assert not api.ops.mock_calls


def test_no_implicit_fp8_or_quant_mode_conversion(runtime):
    api = runtime()
    cache = torch.empty(1, 64, 1, 608, dtype=torch.int8)
    with pytest.raises(RuntimeError, match="arch22"):
        api.attention.mixed_quant_sparse_flash_mla(None, ori_kv=cache)
    with pytest.raises(ValueError, match="cmp_kv"):
        api.attention.mixed_quant_sparse_flash_mla(
            None, cmp_kv=cache.view(torch.uint8), impl=IMPL
        )
    with pytest.raises(ValueError, match="quant_mode=1"):
        api.attention.mixed_quant_sparse_flash_mla_metadata(quant_mode=2, impl=IMPL)
    with pytest.raises(ValueError, match="quant_mode=2"):
        api.indexer.quant_lightning_indexer_metadata(32, 1, 128, 512, 1, impl=IMPL)
    with pytest.raises(ValueError, match="impl="):
        api.indexer.quant_lightning_indexer_metadata(32, 1, 128, 512, 2, **CANDIDATES)
    assert not api.ops.mock_calls


@pytest.mark.parametrize("consumer_impl", ["auto", IMPL])
def test_candidate_outputs_feed_new_sparse_schedule(runtime, consumer_impl):
    api = runtime()
    source, consumer = (
        api.ops.quant_lightning_indexer,
        api.ops.quant_sparse_lightning_indexer,
    )
    geometry = (32, 1, 128, 512, 2)
    inputs = tuple(object() for _ in range(5)) + geometry[-2:]
    common = dict(
        cmp_ratio=1, mask_mode=3, seqused_k=torch.tensor([1032], dtype=torch.int32)
    )
    blocks = torch.empty(1, 1, 2048, dtype=torch.int32)
    lengths = torch.tensor([[129]], dtype=torch.int32)
    source.return_value = (object(), object(), blocks, lengths)
    consumer.return_value = (object(), object())
    meta = api.indexer.quant_lightning_indexer_metadata(
        *geometry, impl=IMPL, **common, **CANDIDATES
    )
    outputs = api.indexer.quant_lightning_indexer(
        *inputs, impl=IMPL, metadata=meta, **common, **CANDIDATES
    )
    api.ops.quant_lightning_indexer_metadata.assert_called_once_with(
        *geometry, **common, **CANDIDATES
    )
    source.assert_called_once_with(*inputs, metadata=meta, **common, **CANDIDATES)
    assert outputs is source.return_value
    _, _, ids, lens = outputs
    new_meta = api.indexer.quant_sparse_lightning_indexer_metadata(
        *geometry, impl=consumer_impl, candidate_block_length=lens, **common
    )
    assert new_meta is not meta
    api.ops.quant_sparse_lightning_indexer_metadata.assert_called_once_with(
        *geometry, candidate_block_length=lengths, candidate_block_size=8, **common
    )
    rescored = api.indexer.quant_sparse_lightning_indexer(
        *inputs,
        impl=consumer_impl,
        metadata=new_meta,
        candidate_block_indices=ids,
        candidate_block_length=lens,
        **common,
    )
    consumer.assert_called_once_with(
        *inputs,
        metadata=new_meta,
        candidate_block_indices=blocks,
        candidate_block_length=lengths,
        candidate_block_size=8,
        **common,
    )
    assert rescored is consumer.return_value


@pytest.mark.parametrize(
    "soc,sdk,impl",
    [
        (250, "9.2.0", IMPL),
        (250, "9.2.0", "auto"),
        (220, "9.2.0", "cann_ops_transformers_cann920"),
        (260, "9.2.0", "auto"),
        (250, "9.3.0", "auto"),
    ],
)
def test_ordinary_compute_and_metadata_share_provider(runtime, soc, sdk, impl):
    api = runtime(soc, sdk)
    ops = api.ops
    q = torch.empty(1, 32, 128, dtype=torch.int8)
    args = (q, object(), object(), object(), object(), 512, 2)
    residual = torch.tensor([1], dtype=torch.int32)
    common = dict(cmp_ratio=2, cmp_residual_k=residual)
    ops.quant_lightning_indexer.return_value = (
        torch.tensor([3], dtype=torch.int32),
        torch.empty(0),
    )
    meta = api.indexer.quant_lightning_indexer_metadata(
        32, 1, 128, 512, 2, impl=impl, **common
    )
    indices, values = api.indexer.quant_lightning_indexer(
        *args, metadata=meta, impl=impl, **common
    )
    ops.quant_lightning_indexer_metadata.assert_called_once_with(
        32, 1, 128, 512, 2, **common
    )
    ops.quant_lightning_indexer.assert_called_once_with(*args, metadata=meta, **common)
    assert indices.item() == 3 and values.numel() == 0


@pytest.mark.parametrize(
    "soc,sdk", [(220, "9.2.0"), (260, "9.2.0"), (250, "9.1.0"), (250, "9.3.0")]
)
def test_explicit_provider_fails_closed(runtime, soc, sdk):
    api = runtime(soc, sdk)
    with pytest.raises(RuntimeError, match="A3|arch35"):
        api.indexer.quant_lightning_indexer_metadata(32, 1, 128, 512, 2, impl=IMPL)
    assert not api.ops.mock_calls


@pytest.mark.parametrize("soc,sdk", [(220, "9.2.0"), (260, "9.2.0"), (250, "9.3.0")])
def test_sparse_auto_does_not_fall_back_on_other_targets(runtime, soc, sdk):
    api = runtime(soc, sdk)
    with pytest.raises(RuntimeError, match="A3|arch35"):
        api.indexer.quant_sparse_lightning_indexer_metadata(
            32,
            1,
            128,
            512,
            2,
            candidate_block_length=torch.tensor([[1]], dtype=torch.int32),
        )
    assert not api.ops.mock_calls


def test_sparse_reference_excludes_omitted_and_expired_blocks(runtime):
    api = runtime()
    q = torch.ones(2, 1, 128, dtype=torch.int8)
    k = torch.ones(2, 64, 1, 128, dtype=torch.int8)
    scales = torch.arange(1, 129).half().view(2, 64, 1).flip(0)
    weights = torch.ones(2, 1, dtype=torch.float16)
    blocks = torch.full((2, 1, 2048), -1, dtype=torch.int32)
    blocks[:, 0, :3] = torch.tensor([1, 8, 0])
    indices, values = api.indexer.quant_sparse_lightning_indexer(
        q,
        k,
        -weights,
        weights,
        scales,
        16,
        2,
        impl="torch_native",
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
        seqused_k=torch.tensor([66], dtype=torch.int32),
        block_table=torch.tensor([[1, 0]], dtype=torch.int32),
        candidate_block_indices=blocks,
        candidate_block_length=torch.tensor([[2], [3]], dtype=torch.int32),
    )
    assert indices[0, 0].tolist() == [*range(8, 16), 64, *([-1] * 7)]
    assert indices[1, 0].tolist() == list(range(16))
    assert values.numel() == 0 and not api.ops.mock_calls


def test_legacy_arch22_indexer_needs_no_arch35_attention(runtime):
    api = runtime(250, "9.1.0")
    q = torch.empty(1, 32, 128, dtype=torch.int8)
    args = (q, object(), object(), object(), object(), 512, 2)
    common = dict(
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        seqused_k=torch.tensor([2], dtype=torch.int32),
        cmp_ratio=4,
        cmp_residual_k=torch.tensor([1], dtype=torch.int32),
    )
    api.ops.npu_quant_lightning_indexer.return_value = torch.tensor([1]), None
    meta = api.indexer.quant_lightning_indexer_metadata(32, 1, 128, 512, 2, **common)
    indices, values = api.indexer.quant_lightning_indexer(
        *args, metadata=meta, **common
    )
    assert indices.dtype == torch.int32 and values.numel() == 0
    for op in (
        api.ops.npu_quant_lightning_indexer,
        api.ops.npu_quant_lightning_indexer_metadata,
    ):
        assert op.call_args.kwargs["actual_seq_lengths_key"].tolist() == [9]
