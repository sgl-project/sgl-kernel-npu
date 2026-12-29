"""CANN 9.2.0 wheel and dispatch checks that do not need a toolkit or NPU."""

import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
OPS = {"quant_sparse_flash_mla", "quant_sparse_flash_mla_metadata"}


@pytest.fixture
def cann920(tmp_path, monkeypatch):
    # Exercise SDK detection in both the build tools and the runtime wrapper.
    (tmp_path / "version.cfg").write_text("version=9.2.0\n")
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))


@pytest.mark.parametrize("arch", ["3510", "2201"])
def test_cann920_wheel_plan(cann920, arch):
    output = subprocess.check_output(
        [sys.executable, "setup.py", "--arch-version", arch, "--plan"],
        cwd=ROOT,
        text=True,
    )
    plan = json.loads(output)
    assert plan and all(item["cann_version"] == "9.2.0" for item in plan)
    providers = [item for item in plan if OPS.intersection(item["ops"])]
    if arch == "2201":
        assert not providers
        return

    (provider,) = providers
    assert provider["python_package"] == "sgl_ops_transformer"
    assert provider["soc"] == "ascend950"
    assert provider["python_bindings"] and provider["has_aicpu"]
    for flag in ("--pkg", "--torch_extension"):
        command = next(cmd for cmd in provider["commands"] if flag in cmd)
        selected = next(arg for arg in command if arg.startswith("--ops="))
        assert OPS <= set(selected.split("=", 1)[1].split(","))


@pytest.fixture
def bindings(cann920, monkeypatch):
    # Isolate registration from any installed NPU wheel in the test process.
    src = ROOT / "python/sgl_kernel_npu/sgl_kernel_npu"
    package = "_qsmla_test"
    for suffix in (
        "",
        ".operators",
        ".operators.attention",
        ".operators.utils",
        "._third_party",
    ):
        module = ModuleType(package + suffix)
        module.__path__ = [str(src.joinpath(*suffix.split(".")[1:]))]
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def load(path):
        return importlib.import_module(package + ".operators." + path)

    try:
        gen = load("utils.generation")
        monkeypatch.setattr(
            gen, "get_hardware", lambda: gen.Hardware(3510, gen.Generation.ARCH35)
        )
        ops = SimpleNamespace(**{name: Mock() for name in OPS})
        monkeypatch.setitem(
            sys.modules,
            package + "._third_party.sgl_ops_transformer",
            SimpleNamespace(ops=ops),
        )
        yield (
            load("attention.quant_sparse_flash_mla"),
            load("attention.quant_sparse_flash_mla_metadata"),
            load("attention.sparse_flash_mla_metadata"),
            ops,
        )
    finally:
        for name in list(sys.modules):
            if name.startswith((package + ".operators.", package + ".implementation")):
                sys.modules.pop(name)


@pytest.mark.parametrize("cores, size", [((24, 48), 1024), ((64, 128), 2048)])
def test_cann920_paired_dispatch(bindings, monkeypatch, cores, size):
    wrapper, metadata, sizing, ops = bindings
    monkeypatch.setattr(sizing, "_get_available_core_counts", lambda device: cores)
    assert wrapper.detect_cann_version() == "9.2.0"
    assert metadata._bindings is wrapper._bindings
    assert metadata.get_quant_sparse_flash_mla_metadata_size() == size
    plan = metadata.quant_sparse_flash_mla_metadata(batch_size=2)
    ops.quant_sparse_flash_mla_metadata.assert_called_once_with(
        quant_mode=1, batch_size=2
    )
    assert plan is ops.quant_sparse_flash_mla_metadata.return_value
    q = object()
    wrapper.quant_sparse_flash_mla(q, metadata=plan)
    ops.quant_sparse_flash_mla.assert_called_once_with(q, quant_mode=1, metadata=plan)


def test_cann920_system_pair_uses_its_own_metadata_size(bindings, monkeypatch):
    wrapper, metadata, sizing, ops = bindings
    del ops.quant_sparse_flash_mla, ops.quant_sparse_flash_mla_metadata
    native = SimpleNamespace(**{name: Mock() for name in OPS}, QSMLA_METADATA_SIZE=1024)
    monkeypatch.setitem(
        sys.modules,
        "cann_ops_transformer.ops.attention.quant_sparse_flash_mla.quant_sparse_flash_mla",
        native,
    )
    monkeypatch.setattr(sizing, "_get_available_core_counts", lambda device: (64, 128))
    assert metadata.get_quant_sparse_flash_mla_metadata_size() == 1024
    plan = metadata.quant_sparse_flash_mla_metadata(batch_size=2)
    native.quant_sparse_flash_mla_metadata.assert_called_once_with(
        quant_mode=1, batch_size=2
    )
    wrapper.quant_sparse_flash_mla(42, metadata=plan)
    native.quant_sparse_flash_mla.assert_called_once_with(
        42, quant_mode=1, metadata=plan
    )


def test_cann920_incomplete_wheel(bindings):
    _, metadata, _, ops = bindings
    del ops.quant_sparse_flash_mla_metadata
    with pytest.raises(RuntimeError, match=r"9\.2\.0.*quant_sparse_flash_mla_metadata"):
        metadata.get_quant_sparse_flash_mla_metadata_size()
    ops.quant_sparse_flash_mla.assert_not_called()


def test_reference_paged_hif8_attention(bindings):
    """Exact HiF8 bytes exercise scale direction, page order and live rows."""
    torch = pytest.importorskip("torch")
    wrapper, metadata, _, ops = bindings
    common = dict(
        cu_seqlens_q=torch.tensor([0, 3], dtype=torch.int32),
        seqused_q=torch.tensor([2], dtype=torch.int32),
        seqused_ori_kv=torch.tensor([2], dtype=torch.int32),
        ori_topk_length=torch.tensor([[1], [2], [1]], dtype=torch.int32),
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    plan = metadata.quant_sparse_flash_mla_metadata(
        num_heads_q=1,
        num_heads_kv=1,
        head_dim=512,
        batch_size=1,
        ori_topk=2,
        impl="torch_native",
        **common,
    )
    # 0x20 encodes 4 and 0x28 encodes 8. Reversed pages give V=[1, 2].
    q = torch.zeros(3, 1, 512, dtype=torch.uint8)
    q[..., 0] = 0x20
    kv = (
        torch.tensor([0x28, 0x20], dtype=torch.uint8)
        .view(2, 1, 1, 1)
        .expand(2, 1, 1, 512)
    )
    output, lse = wrapper.quant_sparse_flash_mla(
        q,
        q_descale=torch.tensor([0.5]),
        ori_kv=kv,
        ori_kv_descale=torch.tensor([0.25]),
        ori_block_table=torch.tensor([[1, 0]], dtype=torch.int32),
        ori_sparse_indices=torch.tensor(
            [[[0, 1]], [[0, 1]], [[1, -1]]], dtype=torch.int32
        ),
        metadata=plan,
        softmax_scale=0.5,
        return_softmax_lse=True,
        impl="torch_native",
        **common,
    )
    expected = torch.tensor([1.0, 1.7310586, 0.0], dtype=torch.bfloat16)
    torch.testing.assert_close(output, expected.view(3, 1, 1).expand_as(output))
    torch.testing.assert_close(lse.flatten(), torch.tensor([1.0, 2.3132617, 0.0]))
    ops.quant_sparse_flash_mla_metadata.assert_not_called()
    ops.quant_sparse_flash_mla.assert_not_called()
