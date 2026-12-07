from pathlib import Path
from textwrap import dedent
from zipfile import ZipFile

import pytest


@pytest.fixture
def ops_transformer(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root / "python/sgl_kernel_npu"))
    from build_tools.third_party import get_adapter

    return get_adapter("ops_transformer")


@pytest.mark.parametrize(
    ("name", "vendor_layout"),
    [("sgl_ops_transformer", False), ("sgl_ops_transformer_experimental", True)],
)
def test_stage_python_isolates_torch_bindings(
    tmp_path, ops_transformer, name, vendor_layout
):
    vendor = f"vendor_{name}"
    upstream = (
        f"cann_ops_transformer_{vendor}" if vendor_layout else "cann_ops_transformer"
    )
    qualified = f"sgl_kernel_npu._third_party.{name}"
    op_path = (
        "ops/attention/flash_mla/__init__.py" if vendor_layout else "ops/flash_mla.py"
    )
    wheel = tmp_path / "ops.whl"
    binding = dedent(
        f"""\
        from {upstream}.op_builder.builder import OpBuilder
        from torch.library import Library as TorchLibrary

        NAMESPACE = "cann_ops_transformer"
        OP_NAMESPACE: str = '{upstream}'
        LIBRARY_NAME = "cann_ops_transformer"
        lib = torch.library.Library("cann_ops_transformer", "DEF")
        fragment = TorchLibrary('{upstream}', "FRAGMENT")
        op = torch.ops.cann_ops_transformer.flash_mla
        metadata = getattr(torch.ops, "{upstream}").flash_mla_metadata
        fake = torch.library.register_fake("cann_ops_transformer::flash_mla")
        kernel = torch.library.register_kernel('{upstream}::' + "flash_mla")
        snapshot = torch.utils.cpp_extension.load("flash_mla")
        prefixed = torch.utils.cpp_extension.load(name="{vendor}_flash_mla")
        package = sys.modules["cann_ops_transformer"]
        label = "cann_ops_transformer"
        # torch.library.Library("cann_ops_transformer", "DEF")
        """
    )
    builder = dedent(
        """\
        from torch.utils.cpp_extension import load

        class OpBuilder:
            def load(self):
                lock = "%s.compile.lock" % self.name
                fprint = "%s.compile.fprint" % self.name
                return load(name=self.name)

            def _try_load_cached(self):
                directory = _get_build_directory(self.name, False)
                filename = "%s.so" % self.name
                return _import_module_from_library(self.name, directory, True)

            def _is_op_registered(self):
                return hasattr(torch.ops.cann_ops_transformer, self.name)
        """
    )
    with ZipFile(wheel, "w") as archive:
        archive.writestr(f"{upstream}/{op_path}", binding)
        archive.writestr(f"{upstream}/op_builder/builder.py", builder)
        archive.writestr(
            f"{upstream}/csrc/attention/flash_mla.cpp",
            f"TORCH_LIBRARY({upstream}, m) {{}}\n"
            "// TORCH_LIBRARY(cann_ops_transformer, m) {}\n",
        )
        archive.writestr(
            f"{upstream}/csrc/attention/flash_mla.h",
            "TORCH_LIBRARY_IMPL(\n    cann_ops_transformer, PrivateUse1, m) {}\n",
        )

    package = tmp_path / "sgl_kernel_npu"
    ops_transformer.stage_python(
        wheel,
        {
            "name": name,
            "python_package": name,
            "vendor_name": vendor,
            "ops": ["flash_mla"],
        },
        package,
    )
    staged = package / "_third_party" / name
    exported_module = "attention.flash_mla" if vendor_layout else "flash_mla"
    assert (
        (staged / "ops/__init__.py")
        .read_text()
        .startswith(f"from .{exported_module} import *")
    )
    source = (staged / op_path).read_text()
    compile(source, op_path, "exec")
    assert f"from {qualified}.op_builder.builder import OpBuilder" in source
    assert f"NAMESPACE = {name!r}" in source
    assert f"OP_NAMESPACE: str = {name!r}" in source
    assert f"LIBRARY_NAME = {name!r}" in source
    assert f'torch.library.Library({name!r}, "DEF")' in source
    assert f'TorchLibrary({name!r}, "FRAGMENT")' in source
    assert f"torch.ops.{name}.flash_mla" in source
    assert f"getattr(torch.ops, {name!r}).flash_mla_metadata" in source
    assert f"torch.library.register_fake({name + '::flash_mla'!r})" in source
    assert f"torch.library.register_kernel({name + '::'!r} +" in source
    assert f"cpp_extension.load({name + '_flash_mla'!r})" in source
    assert f'cpp_extension.load(name="{vendor}_flash_mla")' in source
    assert 'sys.modules["cann_ops_transformer"]' in source
    assert 'label = "cann_ops_transformer"' in source
    assert '# torch.library.Library("cann_ops_transformer", "DEF")' in source

    cached_builder = (staged / "op_builder/builder.py").read_text()
    compile(cached_builder, "builder.py", "exec")
    extension = f"({name + '_'!r} + (self.name))"
    assert f"load(name={extension})" in cached_builder
    assert f"_get_build_directory({extension}, False)" in cached_builder
    assert (
        f"_import_module_from_library({extension}, directory, True)" in cached_builder
    )
    for suffix in ("compile.lock", "compile.fprint", "so"):
        assert f'"%s.{suffix}" % {extension}' in cached_builder
    assert f"hasattr(torch.ops.{name}, self.name)" in cached_builder
    assert (staged / "csrc/attention/flash_mla.cpp").read_text() == (
        f"TORCH_LIBRARY({name}, m) {{}}\n"
        "// TORCH_LIBRARY(cann_ops_transformer, m) {}\n"
    )
    assert (staged / "csrc/attention/flash_mla.h").read_text() == (
        f"TORCH_LIBRARY_IMPL(\n    {name}, PrivateUse1, m) {{}}\n"
    )
