"""Exercise CANN dispatch on CPU with the actual registry and mocked bindings."""

import importlib
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, sentinel

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[3] / "python/sgl_kernel_npu/sgl_kernel_npu"
NAMESPACE = "_sgl_cann_routing_test"
BUNDLED = "_third_party.sgl_ops_transformer.ops"
DSV4 = "_third_party.sgl_ops_transformer_dsv4.ops"
SYSTEM = "cann_ops_transformer.ops"


@pytest.fixture
def load_operator(monkeypatch):
    def load(path, arch, version):
        # Bypass wheel bootstrap and unrelated operators' hardware imports.
        # A separate namespace provides a fresh registry and binding cache per case.
        for package in ("", "operators", "operators." + path.split(".")[0]):
            name = f"{NAMESPACE}.{package}" if package else NAMESPACE
            stub = ModuleType(name)
            stub.__path__ = [str(SOURCE.joinpath(*package.split(".")))]
            monkeypatch.setitem(sys.modules, name, stub)

        def import_source(suffix):
            return importlib.import_module(f"{NAMESPACE}.operators.{suffix}")

        generation = import_source("utils.generation")
        hardware = generation.Hardware(arch, generation.generation_from_arch(arch))
        monkeypatch.setattr(generation, "get_hardware", lambda: hardware)
        monkeypatch.setattr(
            import_source("utils.cann"), "detect_cann_version", lambda: version
        )
        # A system binding imported during operator registration would fail.
        monkeypatch.setitem(sys.modules, SYSTEM, None)
        module = import_source(path)
        return module, import_source("utils.registry")

    yield load
    for name in list(sys.modules):
        if name.startswith(NAMESPACE + "."):
            del sys.modules[name]


@pytest.fixture
def binding(monkeypatch):
    def install(package, symbol, result):
        name = f"{NAMESPACE}.{package}" if package.startswith("_") else package
        parent_name, child = name.rsplit(".", 1)
        parent = ModuleType(parent_name)
        parent.__path__ = []
        module = ModuleType(name)
        kernel = Mock(return_value=result)
        setattr(module, symbol, kernel)
        setattr(parent, child, module)
        monkeypatch.setitem(sys.modules, parent_name, parent)
        monkeypatch.setitem(sys.modules, name, module)
        return kernel

    return install


@pytest.mark.parametrize(
    "arch,path,symbol,legacy",
    [
        (2201, "attention.sparse_flash_mla", "sparse_flash_mla", BUNDLED),
        (
            2201,
            "attention.sparse_flash_mla_metadata",
            "sparse_flash_mla_metadata",
            BUNDLED,
        ),
        (
            3510,
            "attention.mixed_quant_sparse_flash_mla",
            "mixed_quant_sparse_flash_mla",
            DSV4,
        ),
        (
            3510,
            "attention.mixed_quant_sparse_flash_mla_metadata",
            "mixed_quant_sparse_flash_mla_metadata",
            DSV4,
        ),
        *[
            (arch, path, symbol, DSV4)
            for arch in (2201, 3510)
            for path, symbol in (
                ("indexer.quant_lightning_indexer", "quant_lightning_indexer"),
                (
                    "indexer.quant_lightning_indexer_metadata",
                    "quant_lightning_indexer_metadata",
                ),
                ("rope.inplace_partial_rotary_mul", "inplace_partial_rotary_mul"),
                ("hyper_conn.mhc_post_dpskv4", "mhc_post"),
                ("hyper_conn.mhc_pre_dpskv4", "mhc_pre_sinkhorn"),
            )
        ],
        (3510, "mem_cache.kv_compress_epilog", "kv_compress_epilog", DSV4),
        (3510, "mem_cache.indexer_quant_cache", "indexer_quant_cache", DSV4),
    ],
)
@pytest.mark.parametrize(
    "version,impl",
    [
        ("9.2.0", "auto"),
        ("9.3.0", "auto"),
        ("9.3.0", "cann_ops_transformers_cann930"),
    ],
)
def test_released_operator_dispatch(
    load_operator, binding, arch, path, symbol, legacy, version, impl
):
    module, registry = load_operator(path, arch, version)
    operator = getattr(module, path.split(".")[-1])
    assert "cann_ops_transformers_cann930" in registry.list_impls(operator)
    package = SYSTEM if version == "9.3.0" else legacy
    q = torch.zeros((1, 1, 4))
    lse = torch.ones(1)

    if symbol.endswith("_mla"):
        kernel = binding(package, symbol, (sentinel.output, lse))
        output, empty_lse = operator(
            q, impl=impl, cu_seqlens_q_cpu=sentinel.cpu_lengths, ori_mask_mode=0
        )
        assert output is sentinel.output
        assert empty_lse.dtype == torch.float32 and empty_lse.numel() == 0
        assert "cu_seqlens_q_cpu" not in kernel.call_args.kwargs
        if symbol.startswith("mixed_quant"):
            assert kernel.call_args.kwargs["ori_win_left"] == -1
            assert kernel.call_args.kwargs["ori_win_right"] == -1
    elif symbol.endswith("_mla_metadata"):
        size = 1024 if symbol.startswith("mixed_quant") and version == "9.2.0" else 2048
        assert getattr(module, f"get_{symbol}_size")() == size
        metadata = torch.empty(size, dtype=torch.int32)
        kernel = binding(package, symbol, metadata)
        result = operator(
            impl=impl,
            num_heads_q=16,
            num_heads_kv=1,
            head_dim=512,
            seqused_ori_kv_cpu=sentinel.cpu_lengths,
            ori_mask_mode=0,
        )
        assert result is metadata
        assert "seqused_ori_kv_cpu" not in kernel.call_args.kwargs
        if symbol.startswith("mixed_quant"):
            assert kernel.call_args.kwargs["ori_win_left"] == -1
            assert kernel.call_args.kwargs["ori_win_right"] == -1
    elif symbol == "mhc_pre_sinkhorn":
        post = torch.zeros(1, 1, 2)
        comb = torch.zeros(1, 1, 4)
        kernel = binding(package, symbol, (q, post, comb))
        x = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        mixed, post, comb = operator(x, None, None, None, 2, 20, 1e-6, 1e-6, impl=impl)
        assert kernel.call_args.args[0].shape == (1, 1, 2, 4)
        assert mixed.shape == (1, 4) and mixed.dtype == x.dtype
        assert post.shape == (1, 2) and comb.shape == (1, 2, 2)
    elif symbol == "mhc_post":
        kernel = binding(package, symbol, sentinel.output)
        assert (
            operator(
                sentinel.x, sentinel.residual, sentinel.post, sentinel.comb, impl=impl
            )
            is sentinel.output
        )
        assert kernel.call_args.args == (
            sentinel.residual,
            sentinel.comb,
            sentinel.x,
            sentinel.post,
        )
    elif symbol == "quant_lightning_indexer":
        kernel = binding(package, symbol, (torch.ones(1, dtype=torch.int64), lse))
        indices, values = operator(
            q, None, None, None, None, 8, 1, impl=impl, return_value=1
        )
        assert indices.dtype == torch.int32 and values is lse
    elif symbol == "quant_lightning_indexer_metadata":
        size = 2048 if version == "9.3.0" else 1024
        assert module.get_quant_lightning_indexer_metadata_size() == size
        metadata = torch.empty(size, dtype=torch.int32)
        kernel = binding(package, symbol, metadata)
        assert operator(16, 1, 128, 8, 1, impl=impl) is metadata
        assert kernel.call_args.args == (16, 1, 128, 8, 1)
    elif symbol == "inplace_partial_rotary_mul":
        kernel = binding(package, symbol, None)
        assert operator(q, None, None, impl=impl) is q
        assert kernel.call_args.kwargs["partial_slice"] == [0, 4]
    elif symbol == "kv_compress_epilog":
        kernel = binding(package, symbol, None)
        cache = torch.zeros((1, 608), dtype=torch.int8)
        assert operator(cache, q, None, impl=impl) is cache
        assert kernel.call_args.args[0].dtype == torch.uint8
        assert kernel.call_args.kwargs["quant_mode"] == "fp8_bf16"
    else:
        kernel = binding(package, symbol, None)
        cache, scale = operator(q, lse, None, None, impl=impl)
        assert cache is q and scale is lse

    kernel.assert_called_once()


@pytest.mark.parametrize("arch", [2201, 3510])
@pytest.mark.parametrize("version", ["9.2.0", "9.3.0"])
@pytest.mark.parametrize("impl", ["auto", "cann_ops_transformer"])
@pytest.mark.parametrize(
    "path",
    ["indexer.pool_key_indexer", "hyper_conn.mhc_pre_sinkhorn", "hyper_conn.mhc_post"],
)
def test_version_independent_impl_names(
    load_operator, binding, arch, version, impl, path
):
    module, _ = load_operator(path, arch, version)
    symbol = path.split(".")[-1]
    package = (
        SYSTEM
        if version == "9.3.0" or (arch == 3510 and symbol == "pool_key_indexer")
        else BUNDLED
    )
    tensor = torch.zeros(1, 4, 16)
    if symbol == "mhc_pre_sinkhorn":
        batch = tensor.unsqueeze(1)
        kernel = binding(package, symbol, (batch, batch, batch))
        results = module.mhc_pre_sinkhorn(tensor, None, None, None, impl=impl)
        assert all(result.shape == tensor.shape for result in results)
        assert kernel.call_args.args[0].shape == (1, 1, 4, 16)
    else:
        kernel = binding(package, symbol, sentinel.output)
        assert (
            getattr(module, symbol)(None, None, None, None, impl=impl)
            is sentinel.output
        )
    kernel.assert_called_once()


@pytest.mark.parametrize(
    "arch,path,op,symbol,args",
    [
        (
            2201,
            "indexer.lightning_indexer_v2",
            "lightning_indexer_v2",
            "lightning_indexer",
            (),
        ),
        (
            2201,
            "indexer.lightning_indexer_v2_metadata",
            "lightning_indexer_v2_metadata",
            "lightning_indexer_metadata",
            (),
        ),
        (
            2201,
            "indexer.sparse_lightning_indexer",
            "sparse_lightning_indexer",
            "sparse_lightning_indexer",
            (),
        ),
        (3510, "attention.flash_mla", "flash_mla", "flash_mla", (None, None)),
        (
            3510,
            "attention.flash_mla",
            "flash_mla_metadata",
            "flash_mla_metadata",
            (None, 16, 1),
        ),
        (2201, "attention.compressor_v2", "compressor_v2", "compressor", ()),
        (3510, "attention.compressor_v2", "compressor_v2", "compressor", ()),
    ],
)
@pytest.mark.parametrize("version", ["9.2.0", "9.3.0"])
def test_retained_ops_transformer_bindings(
    load_operator, binding, arch, path, op, symbol, args, version
):
    _, registry = load_operator(path, arch, version)
    package = (
        "_third_party.sgl_ops_transformer_experimental.ops.ds41"
        if op == "compressor_v2"
        else BUNDLED
    )
    kernel = binding(package, symbol, sentinel.output)
    backend = registry.get_impl_by_name(f"{path.split('.')[0]}.{op}", "auto")
    assert backend(*args) is sentinel.output
    kernel.assert_called_once()


@pytest.mark.parametrize("version", ["9.2.0", "9.3.0"])
def test_retained_mhc_pre_bindings(load_operator, binding, version):
    module, _ = load_operator("hyper_conn.mhc_pre_dpskv4", 3510, version)
    x = torch.zeros((1, 2, 4), dtype=torch.bfloat16)
    out = torch.zeros((1, 4))
    comb = torch.zeros((1, 4))
    package = (
        "_third_party.sgl_ops_transformer_experimental.ops.mhc.mhc_pre_sinkhorn_v2"
    )
    experimental = Mock(return_value=(out, out, comb, sentinel.pre))
    builder = binding(
        f"{package}.mhc_pre_sinkhorn_v2", "mhc_pre_sinkhorn_v2_op_builder", None
    )
    builder.load.return_value.mhc_pre_sinkhorn_v2 = experimental
    recipes = binding(
        "_third_party.sgl_cann_recipes_infer",
        "npu_hc_pre_v2",
        (out, out, comb, sentinel.pre),
    )
    args = (x, None, None, None, 2, 20, 1e-6, 1e-6)
    assert module.mhc_pre_dpskv4(*args, return_pre=True)[-1] is sentinel.pre
    experimental.assert_called_once()
    assert experimental.call_args.kwargs["outFlag"] is True
    assert (
        module.mhc_pre_dpskv4(
            *args, impl="cann_recipes_infer_cann920", return_pre=True
        )[-1]
        is sentinel.pre
    )
    recipes.assert_called_once()


@pytest.mark.parametrize("version", ["9.2.0", "9.3.0"])
def test_retained_kv_compress_epilog_v2(load_operator, monkeypatch, version):
    module, _ = load_operator("mem_cache.kv_compress_epilog_v2", 3510, version)
    kernel = Mock()
    monkeypatch.setattr(
        torch.ops.sgl_cann_recipes_infer, "kv_compress_epilog_v2", kernel, raising=False
    )
    assert module.kv_compress_epilog_v2(None, None, None) is None
    kernel.assert_called_once()


@pytest.mark.parametrize("version", ["9.2.0", "9.3.0"])
def test_existing_native_moe_binding(load_operator, monkeypatch, version):
    module, _ = load_operator("moe.moe_gating_top_k", 3510, version)
    x = torch.zeros((1, 4), dtype=torch.float16)
    kernel = Mock(return_value=(torch.ones(1), torch.zeros(1), None))
    monkeypatch.setattr(torch.ops.npu, "npu_moe_gating_top_k", kernel, raising=False)
    weights, indices, scores = module.moe_gating_top_k(x, 1)
    assert weights.dtype == x.dtype
    assert indices.dtype == torch.int32
    assert scores.numel() == 0
    kernel.assert_called_once()
