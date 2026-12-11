"""Isolate the main arch35 dense binding from toolkit Torch/JIT registrations."""

import ast
import shutil


DENSE_NAMESPACE = "sgl_kernel_npu_dense_flash_attn"
DENSE_BUILDER = "dense_flash_attn_op_builder"
DENSE_COMMIT = "d2f3da154d26a02e220dbd224f74dd1e5368b925"


def _replace(source, old, new, count):
    """Reject upstream drift instead of producing a partially isolated binding."""
    if source.count(old) != count:
        raise RuntimeError("Unexpected pinned dense FlashAttn source: " + old)
    return source.replace(old, new)


def _require_init(path, expected):
    if ast.dump(ast.parse(path.read_text())) != ast.dump(ast.parse(expected)):
        raise RuntimeError("Unexpected pinned dense FlashAttn initializer: " + str(path))


def _isolate_builder(source):
    for kind in ("DEF", "FRAGMENT"):
        source = _replace(
            source,
            'Library("cann_ops_transformer", "' + kind + '")',
            'Library("' + DENSE_NAMESPACE + '", "' + kind + '")',
            1,
        )
    # The pinned nested-name lookup names the namespace in its docstring and
    # the object it traverses. Keep both isolated, with an exact drift check.
    source = _replace(
        source, "torch.ops.cann_ops_transformer", "torch.ops." + DENSE_NAMESPACE, 2
    )
    # self.name remains the schema/operator name. Only the extension identity
    # changes, including every route that can reuse a cached .so or its locks.
    prefix = DENSE_NAMESPACE + "_" + DENSE_COMMIT[:12] + "_"
    source = _replace(
        source,
        "self.name = name",
        'self.name = name\n        self._extension_name = "' + prefix + '" + name',
        1,
    )
    for old, count in (
        ("self.name in OpBuilder._loaded_ops", 2),
        ("OpBuilder._loaded_ops[self.name]", 4),
        ('"%s.compile.lock" % self.name', 1),
        ('"%s.compile.fprint" % self.name', 1),
        ("name=self.name,", 1),
        ("_get_build_directory(self.name, False)", 2),
        ('"%s.so" % self.name', 1),
        ("_import_module_from_library(self.name, build_dir, True)", 1),
    ):
        source = _replace(
            source, old, old.replace("self.name", "self._extension_name"), count
        )
    source = _replace(
        source,
        "digest = hashlib.sha1()",
        "digest = hashlib.sha1()\n        digest.update(self._extension_name.encode())",
        1,
    )
    # A new unhandled use of self.name could reintroduce a shared cache path.
    tree = ast.parse(source)
    name_uses = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr == "name"
    ]
    if len(name_uses) != 2:
        raise RuntimeError("Unexpected pinned dense FlashAttn builder name use")
    return source


def isolate_dense_flash_attn(destination, item, qualified):
    """Rewrite only the d2f3da main-profile arch35 dense pair for CANN >= 9.2.0.

    Both ops are defined by flash_attn.py. A sibling builder package keeps its
    library object, loaded-op table and JIT artifacts separate while preserving
    the original package-relative C++ and header paths.
    """
    if (
        item.get("name") != "sgl_ops_transformer"
        or item.get("python_package") != "sgl_ops_transformer"
        or str(item.get("arch_version")) != "3510"
        or tuple(map(int, item["cann_version"].split("."))) < (9, 2, 0)
    ):
        return
    dense_ops = {"flash_attn", "flash_attn_metadata"}
    selected = dense_ops.intersection(item["ops"])
    if not selected:
        return
    if selected != dense_ops or item.get("commit") != DENSE_COMMIT:
        raise RuntimeError("Dense FlashAttn isolation requires the pinned complete pair")

    binding = destination / "ops/attention/flash_attn"
    shared_builder = destination / "op_builder"
    private_builder = destination / DENSE_BUILDER
    if private_builder.exists():
        raise RuntimeError("Dense FlashAttn private builder already exists")
    for directory, expected in (
        (binding, {"__init__.py", "flash_attn.py", "graph_convert_flash_attn.py"}),
        (shared_builder, {"__init__.py", "builder.py"}),
    ):
        actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*.py")}
        if actual != expected:
            raise RuntimeError(
                "Unexpected pinned dense FlashAttn package: " + str(directory)
            )
    _require_init(
        shared_builder / "__init__.py",
        "from .builder import OpBuilder, get_as_library\n",
    )
    _require_init(
        binding / "__init__.py",
        '__all__ = ["flash_attn", "flash_attn_metadata"]\n'
        "from .flash_attn import flash_attn, flash_attn_metadata\n"
        "from . import graph_convert_flash_attn\n",
    )

    builder_source = _isolate_builder((shared_builder / "builder.py").read_text())
    source = (binding / "flash_attn.py").read_text()
    source = _replace(
        source,
        "from " + qualified + ".op_builder import OpBuilder, get_as_library",
        "from " + qualified + "." + DENSE_BUILDER + " import OpBuilder, get_as_library",
        1,
    )
    source = _replace(source, "cann_ops_transformer::", DENSE_NAMESPACE + "::", 3)
    source = _replace(
        source, "torch.ops.cann_ops_transformer.", "torch.ops." + DENSE_NAMESPACE + ".", 2
    )
    converter = binding / "graph_convert_flash_attn.py"
    converter_source = _replace(
        converter.read_text(),
        "torch.ops.cann_ops_transformer.flash_attn.default",
        "torch.ops." + DENSE_NAMESPACE + ".flash_attn.default",
        1,
    )
    for updated in (builder_source, source, converter_source):
        ast.parse(updated)
        if (
            "torch.ops.cann_ops_transformer" in updated
            or "cann_ops_transformer::" in updated
        ):
            raise RuntimeError("Unisolated pinned dense FlashAttn namespace reference")

    # Validate every rewrite before changing staged files. The shared builder,
    # other bindings and all C++ sources are left as staged from the upstream wheel.
    shutil.copytree(shared_builder, private_builder)
    (private_builder / "builder.py").write_text(builder_source)
    (binding / "flash_attn.py").write_text(source)
    converter.write_text(converter_source)
