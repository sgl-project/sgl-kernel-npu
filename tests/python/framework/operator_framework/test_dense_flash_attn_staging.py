"""Dense-only wheel rewrites; staged bindings are inspected without importing them."""

import ast
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[4]
UPSTREAM = "cann_ops_transformer_vendor_sgl_ops_transformer"
NAMESPACE = "sgl_kernel_npu_dense_flash_attn"
PRIVATE_BUILDER = "dense_flash_attn_op_builder"
PIN = "d2f3da154d26a02e220dbd224f74dd1e5368b925"
QUALIFIED = "sgl_kernel_npu._third_party.sgl_ops_transformer"

# These inert source fixtures retain the pinned builder's registration and JIT
# paths. They are wheel inputs, never imported as Torch/NPU operator modules.
BUILDER_SOURCE = '''\
import hashlib
import os
import torch
from torch.library import Library
from torch.utils.cpp_extension import load

_as_library = None

def get_as_library():
    global _as_library
    if _as_library is None:
        try:
            _as_library = Library("cann_ops_transformer", "DEF")
        except RuntimeError:
            _as_library = Library("cann_ops_transformer", "FRAGMENT")
    return _as_library

class OpBuilder:
    _loaded_ops = {}

    def __init__(self, name, category=None):
        self.name = name
        self.category = category

    def _is_op_registered(self):
        """Return True if ``self.name`` is already in torch.ops.cann_ops_transformer.

        Names may be nested (e.g. ``ds41.indexer_prologue_qw``). ``hasattr(ns, "a.b")``
        is always False for such names, so walk each segment instead. Matching the
        dispatcher layout avoids re-``define`` after a failed import left the schema
        registered but dropped the OpBuilder instance.
        """
        obj = torch.ops.cann_ops_transformer
        for part in self.name.split("."):
            if not hasattr(obj, part):
                return False
            obj = getattr(obj, part)
        return True

    def _ensure_initialized(self):
        self._package_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if not self._is_op_registered():
            self.register_schema(self.schema())
            self.register_meta()

    def get_absolute_paths(self, paths):
        return [os.path.join(self._package_path, path) for path in paths]

    def load(self, verbose=True):
        if self.name in OpBuilder._loaded_ops:
            return OpBuilder._loaded_ops[self.name]
        ext_dir = os.path.expanduser(os.environ.get("TORCH_EXTENSIONS_DIR", "~/.cache/torch_extensions"))
        lock_path = os.path.join(ext_dir, "%s.compile.lock" % self.name)
        fprint_path = os.path.join(ext_dir, "%s.compile.fprint" % self.name)
        from ..utils.arg_check import wrap_op_module
        with open(lock_path, "w") as lock_file:
            if self.name in OpBuilder._loaded_ops:
                return OpBuilder._loaded_ops[self.name]
            self._remove_stale_torch_lock()
            op_module = self._try_load_cached(wrap_op_module, fprint_path)
            if op_module is not None:
                return op_module
            op_module = load(
                name=self.name,
                sources=self.get_absolute_paths(self.sources()),
            )
            op_module = wrap_op_module(op_module)
            OpBuilder._loaded_ops[self.name] = op_module
            self._record_sources_fingerprint(fprint_path)
            return op_module

    def _try_load_cached(self, wrap_op_module, fprint_path):
        from torch.utils.cpp_extension import _get_build_directory, _import_module_from_library
        build_dir = _get_build_directory(self.name, False)
        so_path = os.path.join(build_dir, "%s.so" % self.name)
        if not os.path.isfile(so_path):
            return None
        op_module = _import_module_from_library(self.name, build_dir, True)
        op_module = wrap_op_module(op_module)
        OpBuilder._loaded_ops[self.name] = op_module
        return op_module

    def _compute_sources_fingerprint(self):
        digest = hashlib.sha1()
        for src in self.get_absolute_paths(self.sources()):
            digest.update(src.encode())
        return digest.hexdigest()

    def _remove_stale_torch_lock(self):
        from torch.utils.cpp_extension import _get_build_directory
        build_dir = _get_build_directory(self.name, False)
        torch_lock = os.path.join(build_dir, "lock")
'''

BINDING_SOURCE = '''\
import torch
from torch.library import impl
from cann_ops_transformer.op_builder import OpBuilder, get_as_library

FA_METADATA_OP_NAME = "flash_attn_metadata"

class FlashAttenOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("flash_attn", category="attention")

    def sources(self):
        return ["csrc/attention/flash_attn.cpp"]

    def schema(self):
        return [
            "flash_attn_metadata(int num_heads_q, int num_heads_kv, int head_dim, *, "
            "int? head_dim_v=None, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_kv=None, "
            "Tensor? seqused_q=None, Tensor? seqused_kv=None, int? batch_size=None, "
            "int? max_seqlen_q=None, int? max_seqlen_kv=None, int? mask_mode=None, "
            "int? win_left=None, int? win_right=None, str? layout_q=None, str? layout_kv=None, "
            "str? layout_out=None, bool is_grad_enabled=False, float dropout_p=0.0) -> Tensor",
            "flash_attn(Tensor q, Tensor k, Tensor v, Tensor? block_table=None, "
            "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_kv=None, Tensor? seqused_q=None, "
            "Tensor? seqused_kv=None, Tensor? sinks=None, Tensor? attn_mask=None, "
            "Tensor? metadata=None, float softmax_scale=1.0, int mask_mode=0, "
            "int win_left=-1, int win_right=-1, int max_seqlen_q=-1, int max_seqlen_kv=-1, "
            'str layout_q="BSND", str layout_kv="BSND", str layout_out="BSND", '
            "bool return_softmax_lse=False, float dropout_p=0.0, "
            "Tensor? seed=None, Tensor? offset=None) -> (Tensor, Tensor)",
        ]

    def register_meta(self):
        @torch.library.register_fake("cann_ops_transformer::flash_attn_metadata")
        def metadata_meta(*args, **kwargs):
            pass
        @torch.library.register_fake("cann_ops_transformer::flash_attn")
        def attention_meta(*args, **kwargs):
            pass

flash_attn_op_builder = FlashAttenOpBuilder()
flash_attn_op_builder._ensure_initialized()

@impl(get_as_library(), FA_METADATA_OP_NAME, "PrivateUse1")
def flash_attn_metadata(*args, **kwargs):
    return flash_attn_op_builder.load().flash_attn_metadata(*args, **kwargs)

@torch.library.register_kernel("cann_ops_transformer::" + FA_METADATA_OP_NAME, None)
def flash_attn_metadata_fallback(*args, **kwargs):
    pass

@impl(get_as_library(), flash_attn_op_builder.name, "PrivateUse1")
def flash_attn(*args, **kwargs):
    return flash_attn_op_builder.load().flash_attn(*args, **kwargs)

flash_attn = torch.ops.cann_ops_transformer.flash_attn
flash_attn_metadata = torch.ops.cann_ops_transformer.flash_attn_metadata
'''

CONVERTER_SOURCE = '''\
import torch
@register_fx_node_ge_converter(torch.ops.cann_ops_transformer.flash_attn.default)
def convert_flash_attn(*args, **kwargs):
    raise AssertionError("GE not supported!")
'''

OTHER_SOURCE = '''\
from cann_ops_transformer.op_builder import OpBuilder, get_as_library
flash_mla = torch.ops.cann_ops_transformer.flash_mla
'''


@pytest.fixture(scope="session", autouse=True)
def npu_runtime():
    """Override the framework bootstrap: these staging contracts need no NPU."""
    return SimpleNamespace(
        source=PROJECT_ROOT / "python/sgl_kernel_npu/sgl_kernel_npu"
    )


@pytest.fixture
def staging(monkeypatch, tmp_path):
    # Load build helpers only; fail if staging accidentally imports a runtime.
    for name in ("acl", "torch_npu", "sgl_kernel_npu"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "python/sgl_kernel_npu"))
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    name = "_dense_staging_" + uuid4().hex
    spec = importlib.util.spec_from_file_location(
        name, PROJECT_ROOT / "third_party/ops_transformer/build.py"
    )
    adapter = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, adapter)
    spec.loader.exec_module(adapter)
    files = {
        "__init__.py": "# upstream discovery\n",
        "ops/__init__.py": "# upstream discovery\n",
        "ops/attention/__init__.py": "# category\n",
        "op_builder/__init__.py": "from .builder import OpBuilder, get_as_library\n",
        "op_builder/builder.py": BUILDER_SOURCE,
        "ops/attention/flash_attn/__init__.py": (
            '__all__ = ["flash_attn", "flash_attn_metadata"]\n'
            "from .flash_attn import flash_attn, flash_attn_metadata\n"
            "from . import graph_convert_flash_attn\n"
        ),
        "ops/attention/flash_attn/flash_attn.py": BINDING_SOURCE,
        "ops/attention/flash_attn/graph_convert_flash_attn.py": CONVERTER_SOURCE,
        "ops/attention/flash_mla/__init__.py": "from .flash_mla import flash_mla\n",
        "ops/attention/flash_mla/flash_mla.py": OTHER_SOURCE,
        "utils/arg_check.py": "def wrap_op_module(module): return module\n",
        "csrc/attention/flash_attn.cpp": "// fixture: original C++ payload\n",
        "common/aclnn_common.h": "// fixture: original header payload\n",
    }
    item = {
        "name": "sgl_ops_transformer",
        "python_package": "sgl_ops_transformer",
        "vendor_name": "vendor_sgl_ops_transformer",
        "arch_version": "3510",
        "cann_version": "9.2.0",
        "commit": PIN,
        "ops": ["flash_attn", "flash_attn_metadata", "flash_mla"],
    }
    package = tmp_path / "sgl_kernel_npu"

    def stage():
        wheel = tmp_path / "upstream.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            for relative, source in files.items():
                archive.writestr(UPSTREAM + "/" + relative, source)
        adapter.stage_python(wheel, item, package)
        return package / "_third_party" / item["python_package"]

    return SimpleNamespace(files=files, item=item, stage=stage, package=package)


@pytest.mark.parametrize("cann_version", ["9.2.0", "9.2.1", "9.3.0", "9.10.0"])
def test_dense_staging_isolates_registration_exports_and_converter(
    staging, cann_version
):
    staging.item["cann_version"] = cann_version
    destination = staging.stage()
    binding_dir = destination / "ops/attention/flash_attn"
    binding = (binding_dir / "flash_attn.py").read_text()
    converter = (binding_dir / "graph_convert_flash_attn.py").read_text()
    builder = (destination / PRIVATE_BUILDER / "builder.py").read_text()

    assert (
        f"from {QUALIFIED}.{PRIVATE_BUILDER} import OpBuilder, get_as_library"
        in binding
    )
    assert f'Library("{NAMESPACE}", "DEF")' in builder
    assert f'Library("{NAMESPACE}", "FRAGMENT")' in builder
    for op in ("flash_attn", "flash_attn_metadata"):
        assert f"{op} = torch.ops.{NAMESPACE}.{op}" in binding
        assert f'@torch.library.register_fake("{NAMESPACE}::{op}")' in binding
    assert (
        f'@torch.library.register_kernel("{NAMESPACE}::" + FA_METADATA_OP_NAME, None)'
        in binding
    )
    assert f"torch.ops.{NAMESPACE}.flash_attn.default" in converter
    for source in (binding, converter, builder):
        ast.parse(source)
        assert "torch.ops.cann_ops_transformer" not in source
        assert "cann_ops_transformer::" not in source

    # Schema literals and C++ symbol/source names must survive unchanged.
    original_class = next(
        n for n in ast.parse(BINDING_SOURCE).body if isinstance(n, ast.ClassDef)
    )
    staged_class = next(
        n for n in ast.parse(binding).body if isinstance(n, ast.ClassDef)
    )
    for method in ("schema", "sources", "__init__"):
        before = next(n for n in original_class.body if n.name == method)
        after = next(n for n in staged_class.body if n.name == method)
        assert ast.dump(before) == ast.dump(after)


def test_dense_staging_preserves_shared_builder_other_ops_and_native_payload(staging):
    destination = staging.stage()
    for relative, original in staging.files.items():
        if relative in {
            "__init__.py",
            "ops/__init__.py",
            "ops/attention/flash_attn/flash_attn.py",
            "ops/attention/flash_attn/graph_convert_flash_attn.py",
        }:
            continue
        expected = original.replace(
            "from cann_ops_transformer.", f"from {QUALIFIED}."
        )
        assert (destination / relative).read_text() == expected, relative
    assert (destination / PRIVATE_BUILDER / "__init__.py").read_bytes() == (
        destination / "op_builder/__init__.py"
    ).read_bytes()
    assert (destination / "ops/__init__.py").read_text() == (
        "from .attention.flash_attn import *  # noqa: F403\n"
        "from .attention.flash_mla import *  # noqa: F403\n"
    )


def test_private_jit_identity_covers_build_cache_import_locks_and_fingerprints(staging):
    destination = staging.stage()
    source = (destination / PRIVATE_BUILDER / "builder.py").read_text()
    tree = ast.parse(source)
    methods = {
        node.name: node
        for cls in tree.body
        if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
    }
    assert f'self._extension_name = "{NAMESPACE}_{PIN[:12]}_" + name' in source
    assert "self.name = name" in source
    assert f"obj = torch.ops.{NAMESPACE}" in source
    assert 'for part in self.name.split("."):' in source
    assert "if not self._is_op_registered():" in source
    assert "from ..utils.arg_check import wrap_op_module" in source
    for method in ("load", "_try_load_cached", "_remove_stale_torch_lock"):
        node = methods[method]
        assert not any(
            isinstance(part, ast.Attribute)
            and isinstance(part.value, ast.Name)
            and part.value.id == "self"
            and part.attr == "name"
            for part in ast.walk(node)
        ), method
    assert '"%s.compile.lock" % self._extension_name' in source
    assert '"%s.compile.fprint" % self._extension_name' in source
    assert "name=self._extension_name," in source
    assert source.count("_get_build_directory(self._extension_name, False)") == 2
    assert '"%s.so" % self._extension_name' in source
    assert (
        "_import_module_from_library(self._extension_name, build_dir, True)" in source
    )
    assert "digest.update(self._extension_name.encode())" in source
    assert (
        "self._package_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))"
        in source
    )


@pytest.mark.parametrize("external_first", [True, False])
def test_old_toolkit_and_private_dispatcher_schemas_coexist_in_both_orders(
    staging, external_first, tmp_path
):
    destination = staging.stage()
    binding = ast.parse(
        (destination / "ops/attention/flash_attn/flash_attn.py").read_text()
    )
    builder = ast.parse((destination / PRIVATE_BUILDER / "builder.py").read_text())
    namespaces = {
        node.args[0].value
        for node in ast.walk(builder)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Library"
    }
    assert len(namespaces) == 1
    schema_method = next(
        node for node in ast.walk(binding)
        if isinstance(node, ast.FunctionDef) and node.name == "schema"
    )
    declarations = ast.literal_eval(
        next(node.value for node in schema_method.body if isinstance(node, ast.Return))
    )
    exports = "\n".join(
        ast.unparse(node)
        for node in binding.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"flash_attn", "flash_attn_metadata"}
    )
    # Isolated interpreters own real CPU Torch dispatcher registrations. Execute
    # only the two staged export assignments, never the binding, native loader,
    # or an operator. The old schema reproduces the toolkit's missing fields.
    script = '''\
import json
import sys
import torch

case = json.loads(sys.argv[1])
schemas = case["schemas"]
legacy = [schema.replace("int? head_dim_v=None, ", "").replace(
    ", bool is_grad_enabled=False", ""
).replace(
    ", float dropout_p=0.0", ""
).replace(
    ", Tensor? seed=None, Tensor? offset=None", ""
) for schema in schemas]
order = [("cann_ops_transformer", legacy), (case["namespace"], schemas)]
if not case["external_first"]:
    order.reverse()
libraries = []
for namespace, declarations in order:
    library = torch.library.Library(namespace, "DEF")
    libraries.append(library)
    for declaration in declarations:
        library.define(declaration)

exports = {"torch": torch}
exec(case["exports"], exports)
old = torch.ops.cann_ops_transformer.flash_attn_metadata.default._schema
new = exports["flash_attn_metadata"].default._schema
assert len(old.arguments) == 16, old
assert len(new.arguments) == 19, new
assert new.name == "sgl_kernel_npu_dense_flash_attn::flash_attn_metadata", new
assert {"head_dim_v", "is_grad_enabled", "dropout_p"}.issubset(arg.name for arg in new.arguments)
assert not {"head_dim_v", "is_grad_enabled", "dropout_p"}.intersection(arg.name for arg in old.arguments)
for name in ("flash_attn", "flash_attn_metadata"):
    private = exports[name]
    shared = getattr(torch.ops.cann_ops_transformer, name)
    assert private is not shared
    assert private is getattr(torch.ops.sgl_kernel_npu_dense_flash_attn, name)
attention = exports["flash_attn"].default._schema
legacy_attention = torch.ops.cann_ops_transformer.flash_attn.default._schema
assert {"dropout_p", "seed", "offset"}.issubset(arg.name for arg in attention.arguments)
assert not {"dropout_p", "seed", "offset"}.intersection(arg.name for arg in legacy_attention.arguments)
assert "torch_npu" not in sys.modules
assert "sgl_kernel_npu" not in sys.modules
'''
    result = subprocess.run(
        [
            sys.executable, "-c", script,
            json.dumps({
                "namespace": namespaces.pop(),
                "schemas": declarations,
                "exports": exports,
                "external_first": external_first,
            }),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "changes",
    [
        {"arch_version": "2201"},
        {"arch_version": "2201", "cann_version": "9.10.0"},
        {"cann_version": "9.1.0"},
        {"cann_version": "9.1.99"},
        {
            "name": "sgl_ops_transformer_experimental",
            "python_package": "sgl_ops_transformer_experimental",
        },
        {
            "name": "sgl_ops_transformer_dsv4",
            "python_package": "sgl_ops_transformer_dsv4",
        },
        {"ops": ["flash_mla"]},
    ],
)
def test_other_profiles_and_selections_keep_upstream_namespace(staging, changes):
    staging.item.update(changes)
    destination = staging.stage()
    assert not (destination / PRIVATE_BUILDER).exists()
    qualified = "sgl_kernel_npu._third_party." + staging.item["name"]
    for relative in (
        "op_builder/builder.py",
        "ops/attention/flash_attn/flash_attn.py",
        "ops/attention/flash_attn/graph_convert_flash_attn.py",
        "ops/attention/flash_mla/flash_mla.py",
    ):
        expected = staging.files[relative].replace(
            "from cann_ops_transformer.", "from " + qualified + "."
        )
        assert (destination / relative).read_text() == expected


def test_invalid_staging_cann_version_propagates(staging):
    staging.item["cann_version"] = "invalid-version"
    with pytest.raises(ValueError):
        staging.stage()

    destination = staging.package / "_third_party/sgl_ops_transformer"
    assert not (destination / PRIVATE_BUILDER).exists()


@pytest.mark.parametrize(
    "change",
    [
        "pin", "pair", "builder", "fake", "converter", "extra-name-use",
        "builder-init", "binding-init", "extra-file", "registered-namespace",
    ],
)
def test_unexpected_pinned_source_fails_before_private_files_are_written(staging, change):
    if change == "pin":
        staging.item["commit"] = "f" * 40
    elif change == "pair":
        staging.item["ops"].remove("flash_attn_metadata")
    elif change == "extra-file":
        staging.files["ops/attention/flash_attn/extra.py"] = "# unexpected\n"
    else:
        relative, old, new = {
            "builder": (
                "op_builder/builder.py", "name=self.name,", "name=self.name + '_drift',"
            ),
            "registered-namespace": (
                "op_builder/builder.py", "obj = torch.ops.cann_ops_transformer",
                "obj = torch.ops.unexpected",
            ),
            "fake": (
                "ops/attention/flash_attn/flash_attn.py",
                "cann_ops_transformer::flash_attn_metadata",
                "changed::flash_attn_metadata",
            ),
            "converter": (
                "ops/attention/flash_attn/graph_convert_flash_attn.py",
                "flash_attn.default", "flash_attn.other",
            ),
            "extra-name-use": (
                "op_builder/builder.py", "torch_lock = ",
                "shared_cache = self.name\n        torch_lock = ",
            ),
            "builder-init": (
                "op_builder/__init__.py", "from .builder",
                "from cann_ops_transformer.op_builder.builder",
            ),
            "binding-init": (
                "ops/attention/flash_attn/__init__.py", "from .flash_attn",
                "from cann_ops_transformer.ops.attention.flash_attn.flash_attn",
            ),
        }[change]
        staging.files[relative] = staging.files[relative].replace(old, new)
    with pytest.raises(RuntimeError, match="[Dd]ense FlashAttn"):
        staging.stage()
    destination = staging.package / "_third_party/sgl_ops_transformer"
    assert not (destination / PRIVATE_BUILDER).exists()
    assert "torch.ops.cann_ops_transformer.flash_attn" in (
        destination / "ops/attention/flash_attn/flash_attn.py"
    ).read_text()


def test_dense_profile_matches_validated_pin_and_arch22_selection():
    profile = json.loads(
        (PROJECT_ROOT / "third_party/profiles/cann-9.2.0/ops_transformer.json").read_text()
    )
    assert profile["commit"] == PIN
    assert {"flash_attn", "flash_attn_metadata"}.issubset(profile["ops"]["arch35"])
    assert not {"flash_attn", "flash_attn_metadata"}.intersection(profile["ops"]["arch22"])
