"""Basic routing and packaging contracts for the native 910B INT8 candidate extension."""

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "python/sgl_kernel_npu/sgl_kernel_npu"


@pytest.fixture
def modules():
    namespace = "_qli_cpu_test"
    packages = {}
    for suffix in (
        "",
        ".operators",
        ".operators.indexer",
        ".implementation",
        ".implementation.torch_native",
        ".implementation.torch_native.indexer",
    ):
        module = ModuleType(namespace + suffix)
        module.__path__ = (
            [str(PACKAGE.joinpath(*suffix.strip(".").split(".")))]
            if suffix
            else [str(PACKAGE)]
        )
        packages[module.__name__] = module

    # Avoid initializing the runtime hardware registry in a CPU process.
    def identity(*args, **kwargs):
        return lambda f: f

    packages[namespace + ".operators.utils.registry"] = SimpleNamespace(
        register_impl=identity, register_operator=identity, get_impl_by_name=None
    )
    with patch.dict(sys.modules, packages):
        yield importlib.import_module(
            namespace + ".operators.indexer.quant_lightning_indexer"
        )


def inputs():
    return (
        torch.ones(1, 32, 128, dtype=torch.int8),
        torch.ones(1, 64, 1, 128, dtype=torch.int8),
        torch.ones(1, 32, dtype=torch.float16),
        torch.ones(1, 32, dtype=torch.float16),
        torch.ones(1, 64, 1, dtype=torch.float16),
        4,
        2,
    ), {}


def test_public_route_reuses_existing_upstream_operators(modules):
    calls = []
    indices = torch.zeros(1, 1, 4, dtype=torch.int32)
    values = torch.empty(0, dtype=torch.bfloat16)
    candidates = torch.zeros(1, 1, 2048, dtype=torch.int32)

    def make_op(name, result):
        def invoke(*args, **kwargs):
            calls.append((name, kwargs))
            return result

        return invoke

    ops = SimpleNamespace(
        quant_lightning_indexer=make_op("ordinary", (indices, values)),
        quant_lightning_indexer_candidate=make_op(
            "source", (indices, values, candidates)
        ),
        quant_sparse_lightning_indexer=make_op("consumer", (indices, values)),
    )
    args, common = inputs()
    route = modules._arch22_quant_lightning_indexer
    assert len(route(ops, *args, **common)) == 2
    for mode, name in ((1, "source"), (2, "consumer"), (3, "ordinary")):
        result = route(
            ops,
            *args,
            **common,
            candidate_mode=mode,
            candidate_topk_index=candidates if mode == 2 else None,
        )
        assert len(result) == 3 and calls[-1][0] == name
        assert "candidate_mode" not in calls[-1][1]
        if mode == 1:
            assert result[2] is candidates
        else:
            assert result[2].numel() == 0
    assert calls[1][1]["candidate_topk_blocks"] == 2048
    assert calls[2][1]["candidate_topk_index"] is candidates


def test_public_wrapper_keeps_legacy_pair_and_explicit_mode_triple(
    modules, monkeypatch
):
    indices = torch.tensor([[[2, 1]]], dtype=torch.int32)
    values = torch.empty(0)
    blocks = torch.tensor([[[0]]], dtype=torch.int32)
    monkeypatch.setattr(
        modules,
        "get_impl_by_name",
        lambda *args: lambda *a, **kw: (indices, values, blocks),
    )
    args, _ = inputs()
    assert len(modules.quant_lightning_indexer(*args)) == 2
    for mode in (1, 2, 3):
        triple = modules.quant_lightning_indexer(*args, candidate_mode=mode)
        assert len(triple) == 3 and triple[2] is blocks


def test_910b_native_plan(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "python/sgl_kernel_npu"))
    monkeypatch.syspath_prepend(str(ROOT))
    from build_tools.third_party import resolve_plan

    monkeypatch.delenv("SGL_KERNEL_NPU_910B_NATIVE", raising=False)
    plain = resolve_plan("9.2.0", "2201", 1)
    assert all(
        x["soc"] == "ascend910_93" and x["name"] != "sgl_ops_transformer_g64"
        for x in plain
    )
    monkeypatch.setenv("SGL_KERNEL_NPU_910B_NATIVE", "1")
    for version in ("9.2.0", "9.2.1"):
        plan = resolve_plan(version, "2201", 1)
        assert len(plan) == 5
        assert all(
            x["soc"] == "ascend910b" and x["cann_version"] == version for x in plan
        )
        for op in (
            "quant_lightning_indexer_v2",
            "quant_lightning_indexer_v2_metadata",
            "quant_sparse_lightning_indexer",
        ):
            (vendor,) = [x for x in plan if op in x["ops"]]
            assert vendor["a3_indexer_bindings"]
        (mla,) = [x for x in plan if "mixed_quant_sparse_flash_mla" in x["ops"]]
        assert (
            mla["has_aicpu"] and "mixed_quant_sparse_flash_mla_metadata" in mla["ops"]
        )
        assert "--ops=mixed_quant_sparse_flash_mla" in mla["commands"][1]


def test_910b_candidate_requires_both_device_and_complete_vendor(modules, monkeypatch):
    check = modules.supports_candidate_indexer
    monkeypatch.setattr(modules, "detect_cann_version", lambda: "9.2.0")
    model = "Ascend910B4"
    package = SimpleNamespace()
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda: model)),
    )
    monkeypatch.setitem(sys.modules, "sgl_kernel_npu", package)
    assert not check()
    item = dict(
        name="sgl_ops_transformer_experimental",
        soc="ascend910b",
        a3_indexer_bindings=True,
        ops=["quant_lightning_indexer_v2", "quant_lightning_indexer_v2_metadata"],
    )
    package._manifest = {"third_party": [item]}
    assert not check()
    item["ops"].append("quant_sparse_lightning_indexer")
    assert check()
    model = "Ascend950"
    assert not check()
    model = "Ascend910B2"
    item["soc"] = "ascend910_93"
    assert not check()

    item["soc"] = "ascend910b"
    monkeypatch.setattr(modules, "detect_cann_version", lambda: "9.3.0")
    assert not check()


@pytest.mark.parametrize(
    "version,arch", [("9.3.0", "2201"), ("9.2.0", "3510"), ("9.1.0", "2201")]
)
def test_native_build_rejects_wrong_target(version, arch, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "python/sgl_kernel_npu"))
    monkeypatch.syspath_prepend(str(ROOT))
    from build_tools.third_party import resolve_plan

    monkeypatch.setenv("SGL_KERNEL_NPU_910B_NATIVE", "1")
    with pytest.raises(ValueError, match="910B"):
        resolve_plan(version, arch)


def test_g64_token_range_patch(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "python/sgl_kernel_npu"))
    monkeypatch.syspath_prepend(str(ROOT))
    from build_tools.third_party import get_adapter

    patch_source = get_adapter("ops_transformer").fix_arch22_float_casts
    path = (
        tmp_path
        / "attention/mixed_quant_sparse_flash_mla/op_kernel/arch22/mixed_quant_sparse_flash_mla_int8_csa_input.h"
    )
    path.parent.mkdir(parents=True)
    path.write_text(
        "minToken = static_cast<float>(tokenStart);\nmaxToken = static_cast<float>(tokenStart + count - 1U);\n"
    )
    patch_source(tmp_path)
    fixed = path.read_text()
    assert fixed.count("static_cast<float>(static_cast<int32_t>(") == 2
    patch_source(tmp_path)
    assert path.read_text() == fixed
    path.write_text("unrecognized version")
    with pytest.raises(RuntimeError, match="token-range"):
        patch_source(tmp_path)


def test_910b_dispatches_metadata_and_compute_together(modules, monkeypatch):
    meta = importlib.import_module(
        "_qli_cpu_test.operators.indexer.quant_lightning_indexer_metadata"
    )
    monkeypatch.setattr(modules, "detect_cann_version", lambda: "9.2.1")
    monkeypatch.setattr(meta, "detect_cann_version", lambda: "9.2.1")
    monkeypatch.setattr(modules, "supports_candidate_indexer", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "_qli_cpu_test._third_party.sgl_ops_transformer_experimental",
        SimpleNamespace(ops=object()),
    )
    out = torch.zeros(1, 1, 4, dtype=torch.int32)
    plan = torch.ones(1024, dtype=torch.int32)
    ops = SimpleNamespace(
        quant_lightning_indexer_metadata=lambda *args, **kwargs: plan,
        quant_lightning_indexer=lambda *args, **kwargs: (out, torch.empty(0)),
    )
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops)
    assert meta._cann_quant_lightning_indexer_metadata(32, 1, 128, 512, 2) is plan
    args, _ = inputs()
    result = modules._cann_quant_lightning_indexer(
        *args, metadata=plan, candidate_mode=3
    )
    assert len(result) == 3 and result[0] is out
    monkeypatch.setattr(modules, "supports_candidate_indexer", lambda: False)
    with pytest.raises(RuntimeError, match="910B"):
        modules._cann_quant_lightning_indexer(*args, candidate_mode=3)


@pytest.mark.parametrize("ratio", [1, 2])
def test_reference_consumer_masks_unselected_and_dirty_blocks(modules, ratio):
    reference = importlib.import_module(
        "_qli_cpu_test.implementation.torch_native.indexer.quant_lightning_indexer"
    ).quant_lightning_indexer
    args, _ = inputs()
    # The eight visible blocks have disjoint, monotone score ranges.
    args[1][0, :, 0, 0] = torch.arange(64, dtype=torch.int8)
    opts = dict(
        block_table=torch.tensor([[0]], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        seqused_k=torch.tensor([64], dtype=torch.int32),
        cmp_residual_k=torch.tensor([1], dtype=torch.int32) if ratio == 2 else None,
        cmp_ratio=ratio,
    )
    ordinary, _ = reference(*args, **opts)
    source, _, blocks = reference(*args, candidate_mode=1, **opts)
    assert torch.equal(source, ordinary)
    assert source.flatten().tolist() == [63, 62, 61, 60]
    assert blocks[0, 0, :8].tolist() == list(reversed(range(8)))
    assert (blocks[..., 8:] == -1).all()
    blocks.fill_(-1)
    blocks[0, 0, :4] = torch.tensor([1, 1, -2, 99])
    consumer, _, _ = reference(
        *args, candidate_mode=2, candidate_topk_index=blocks, **opts
    )
    assert consumer.flatten().tolist() == [15, 14, 13, 12]
    with pytest.raises(ValueError, match="INT32"):
        reference(*args, candidate_mode=2, candidate_topk_index=blocks.long(), **opts)


def test_910b_aicpu_libraries_are_distinct(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "python/sgl_kernel_npu"))
    monkeypatch.syspath_prepend(str(ROOT))
    from build_tools.third_party import get_adapter

    adapter = get_adapter("ops_transformer")
    original = "libtransformer_aicpu_kernels.so"
    libraries = set()
    for suffix in ("", "_experimental", "_g64"):
        name = "sgl_ops_transformer" + suffix
        vendor = tmp_path / name
        cpu = vendor / "op_impl/cpu"
        registry = cpu / "config/cust_aicpu_kernel.json"
        binary = cpu / "aicpu_kernel/impl" / original
        opapi = vendor / "op_api/lib/libcust_opapi.so"
        for path in (registry, binary, opapi):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
        registry.write_text(
            json.dumps({"Metadata": {"opInfo": {"kernelSo": original}}})
        )
        item = dict(name=name, soc="ascend910b", has_aicpu=True, ops=["metadata"])
        adapter.isolate_arch22_metadata(vendor, item)
        adapter.inspect_vendor(vendor, item)
        library = json.loads(registry.read_text())["Metadata"]["opInfo"]["kernelSo"]
        assert binary.with_name(library).read_bytes() == name.encode()
        assert library not in libraries
        libraries.add(library)
    assert original in libraries
