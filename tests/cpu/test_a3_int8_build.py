"""The CANN 9.2 DSV4 vendor ships one binding per compute and metadata pair."""

import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROVIDER = "sgl_ops_transformer_dsv4"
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


@pytest.mark.parametrize("arch", [2201, 3510])
def test_shared_dsv4_compute_and_metadata(third_party, arch):
    plan = third_party.resolve_plan("9.2.0", arch, 16)
    (item,) = [unit for unit in plan if unit["name"] == PROVIDER]
    assert item["has_aicpu"] and item["isolate_bindings"]
    compute = BINDINGS | {"mhc_pre_sinkhorn", "mhc_post", "inplace_partial_rotary_mul"}
    if arch == 3510:
        compute = compute - {"quant_sparse_lightning_indexer"} | {"indexer_quant_cache"}
    metadata = {
        op + "_metadata"
        for op in compute
        if op in BINDINGS and op != "kv_compress_epilog"
    }
    assert set(item["ops"]) == compute | metadata
    for op in compute.intersection(BINDINGS) | metadata:
        assert [unit["name"] for unit in plan if op in unit["ops"]] == [PROVIDER]
    package, bindings = item["commands"]
    assert "--ops=" + ",".join(item["ops"]) in package
    assert (
        set(next(a for a in bindings if a.startswith("--ops="))[6:].split(","))
        == compute
    )


@pytest.mark.parametrize(
    "sdk,arch", [("9.1.0", 2201), ("9.1.0", 3510), ("9.3.0", 2201), ("9.3.0", 3510)]
)
def test_other_sdks_do_not_enable_int8_backports(third_party, sdk, arch):
    for item in third_party.resolve_plan(sdk, arch):
        assert "a3_int8_writer_commit" not in item
        assert "quant_sparse_lightning_indexer" not in item["ops"]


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
        categories = dict.fromkeys(BINDINGS, "attention")
        categories.update(
            mhc_pre_sinkhorn="mhc",
            mhc_post="mhc",
            inplace_partial_rotary_mul="posembedding",
        )
        for op, category in categories.items():
            if not omit_cpp or op != "quant_lightning_indexer_v2":
                archive.writestr(
                    f"{upstream}/csrc/{category}/{op.removesuffix('_v2')}.cpp",
                    "// fixture",
                )
            archive.writestr(
                f"{upstream}/ops/{category}/{op}/__init__.py",
                f"from {upstream}.op_builder import OpBuilder\n",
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
