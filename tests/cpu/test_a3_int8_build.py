"""Offline coverage of the 9.2-only vendor, including the wheel's JIT inputs."""

import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROVIDER = "sgl_ops_transformer_a3_int8"
BINDINGS = {
    "kv_compress_epilog",
    "mixed_quant_sparse_flash_mla",
    "quant_lightning_indexer_v2",
    "quant_sparse_lightning_indexer",
}


@pytest.fixture
def third_party(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / "python/sgl_kernel_npu"))
    from build_tools import third_party

    return third_party


def test_one_owner_for_compute_and_aicpu_metadata(third_party):
    plan = third_party.resolve_plan("9.2.0", "2201", 16)
    (item,) = [unit for unit in plan if unit["name"] == PROVIDER]
    assert item["commit"] == "38233565698a34a89e3c0840e06918339c15d3f7"
    assert item["writer_commit"] == "5294da103c330727ae1487284d75f42389d18a97"
    assert item["soc"] == "ascend910_93" and item["has_aicpu"]
    assert set(item["ops"]) == BINDINGS | {
        "mixed_quant_sparse_flash_mla_metadata",
        "quant_lightning_indexer_v2_metadata",
        "quant_sparse_lightning_indexer_metadata",
    }
    for other in plan:
        if other is not item:
            assert not set(other["ops"]).intersection(item["ops"])
    package, bindings = item["commands"]
    assert "--ops=" + ",".join(item["ops"]) in package
    assert (
        set(next(a for a in bindings if a.startswith("--ops="))[6:].split(","))
        == BINDINGS
    )
    (legacy,) = [unit for unit in plan if unit["name"] == "sgl_ops_transformer_dsv4"]
    assert not legacy["has_aicpu"]


@pytest.mark.parametrize(
    "sdk,arch",
    [
        ("9.1.0", 2201),
        ("9.1.0", 3510),
        ("9.2.0", 3510),
        ("9.3.0", 2201),
        ("9.3.0", 3510),
    ],
)
def test_other_builds_do_not_gain_the_private_vendor(third_party, sdk, arch):
    plan = third_party.resolve_plan(sdk, arch)
    assert all(item["name"] != PROVIDER for item in plan)
    if sdk == "9.2.0":
        (legacy,) = [
            unit for unit in plan if unit["name"] == "sgl_ops_transformer_dsv4"
        ]
        assert (
            legacy["has_aicpu"]
            and "quant_lightning_indexer_v2_metadata" in legacy["ops"]
        )


@pytest.mark.parametrize("omit_cpp", [False, True])
def test_stage_private_torch_and_jit_names(third_party, tmp_path, omit_cpp):
    (item,) = [
        unit
        for unit in third_party.resolve_plan("9.2.0", 2201)
        if unit["name"] == PROVIDER
    ]
    adapter = third_party.get_adapter(item["builder"])
    upstream = "cann_ops_transformer_" + item["vendor_name"]
    wheel = tmp_path / "bindings.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for op in BINDINGS:
            archive.writestr(
                f"{upstream}/ops/attention/{op}/__init__.py",
                f"from {upstream}.op_builder import OpBuilder\n",
            )
            if not omit_cpp or op != "quant_lightning_indexer_v2":
                archive.writestr(
                    f"{upstream}/csrc/attention/{op.removesuffix('_v2')}.cpp",
                    "// fixture",
                )
        archive.writestr(
            f"{upstream}/op_builder/builder.py",
            """
from torch.library import Library
from torch.utils.cpp_extension import load
lib = Library("cann_ops_transformer", "DEF")
ns = torch.ops.cann_ops_transformer
schema = "cann_ops_transformer::" + op
jit = load(name=self.name, sources=[])
cache = _get_build_directory(self.name, False)
lock = "%s.compile.lock" % self.name
so = "%s.so" % self.name
cached = _import_module_from_library(self.name, cache, True)
""",
        )
    if omit_cpp:
        with pytest.raises(RuntimeError, match="quant_lightning_indexer_v2"):
            adapter.stage_python(wheel, item, tmp_path)
        return
    adapter.stage_python(wheel, item, tmp_path)
    staged = tmp_path / "_third_party" / PROVIDER
    builder = (staged / "op_builder/builder.py").read_text()
    assert "torch.ops." + PROVIDER in builder and PROVIDER + "::" in builder
    assert "cann_ops_transformer" not in builder
    assert builder.count(PROVIDER + "_") == 5  # load, lookup, lock, .so, cache hit
    for op in BINDINGS:
        init = (staged / "ops/attention" / op / "__init__.py").read_text()
        assert f"from sgl_kernel_npu._third_party.{PROVIDER}.op_builder" in init
