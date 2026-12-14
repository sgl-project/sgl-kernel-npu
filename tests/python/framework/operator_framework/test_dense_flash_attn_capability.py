"""Isolated capability contracts; no NPU runtime or attention execution.

Unlike the positive device-accuracy cases in operators/attention/test_flash_attn.py,
these tests load the real capability helpers with simulated wheel metadata and
backend modules. The local runtime fixture overrides the framework's NPU bootstrap.
"""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
from torch._C import parse_schema

# The pinned d2f3da154d26 binding contract, parsed without registering any op.
_SCHEMAS = [
    "flash_attn(Tensor q, Tensor k, Tensor v, Tensor? block_table=None, "
    "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_kv=None, Tensor? seqused_q=None, "
    "Tensor? seqused_kv=None, Tensor? sinks=None, Tensor? attn_mask=None, "
    "Tensor? metadata=None, float softmax_scale=1.0, int mask_mode=0, "
    "int win_left=-1, int win_right=-1, int max_seqlen_q=-1, int max_seqlen_kv=-1, "
    'str layout_q="BSND", str layout_kv="BSND", str layout_out="BSND", '
    "bool return_softmax_lse=False, float dropout_p=0.0, "
    "Tensor? seed=None, Tensor? offset=None) -> (Tensor, Tensor)",
    "flash_attn_metadata(int num_heads_q, int num_heads_kv, int head_dim, *, "
    "int? head_dim_v=None, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_kv=None, "
    "Tensor? seqused_q=None, Tensor? seqused_kv=None, int? batch_size=None, "
    "int? max_seqlen_q=None, int? max_seqlen_kv=None, int? mask_mode=None, "
    "int? win_left=None, int? win_right=None, str? layout_q=None, str? layout_kv=None, "
    "str? layout_out=None, bool is_grad_enabled=False, float dropout_p=0.0) -> Tensor",
]


@pytest.fixture(scope="session", autouse=True)
def npu_runtime():
    """Supply only the source path required by the existing package_factory."""
    return SimpleNamespace(
        source=Path(__file__).resolve().parents[4]
        / "python"
        / "sgl_kernel_npu"
        / "sgl_kernel_npu"
    )


@pytest.fixture
def capability(package_factory, npu_runtime, monkeypatch, tmp_path, request):
    # Any accidental runtime import fails instead of initializing an installed
    # package. package_factory loads generation.py without running parent init.
    # CPU PyTorch's schema parser is allowed; no dispatcher registration or NPU
    # module import is needed by these tests.
    for name in ("acl", "torch_npu", "sgl_kernel_npu"):
        monkeypatch.setitem(sys.modules, name, None)
    package = package_factory()
    generation = package.generation
    arch_id = getattr(request, "param", 3510)
    hardware = Mock(
        return_value=generation.Hardware(
            arch_id, generation.generation_from_arch(arch_id)
        )
    )
    monkeypatch.setattr(generation, "get_hardware", hardware)

    # Reuse the real leaf modules and registry, but never execute production
    # operators/__init__.py, utils/__init__.py or attention/__init__.py.
    for suffix in ("operators", "operators.utils", "operators.attention"):
        name = f"{package.namespace}.{suffix}"
        parent = ModuleType(name)
        parent.__package__ = name
        parent.__path__ = [str(npu_runtime.source.joinpath(*suffix.split(".")))]
        monkeypatch.setitem(sys.modules, name, parent)
    module = package.import_module("operators.attention.flash_attn")
    hardware.reset_mock()  # Registry initialization already consulted the mock.
    sdk = Mock(return_value="9.2.0")
    monkeypatch.setattr(module, "detect_cann_version", sdk)

    wheel = tmp_path / "sgl_kernel_npu"
    wheel.mkdir()
    monkeypatch.setattr(
        module, "__file__", str(wheel / "operators/attention/flash_attn.py")
    )
    dependency = {
        "name": "sgl_ops_transformer",
        "python_package": "sgl_ops_transformer",
        "arch_version": str(arch_id),
        "cann_version": "9.2.0",
        "ops": ["flash_attn", "flash_attn_metadata"],
        "python_bindings": True,
        "binding": "upstream_jit",
    }
    manifest = {
        "schema_version": 1,
        "arch_version": str(arch_id),
        "third_party": [dependency],
    }
    manifest_path = wheel / "_build_manifest.json"

    def write_manifest():
        manifest_path.write_text(json.dumps(manifest))

    ops_name = "sgl_kernel_npu._third_party.sgl_ops_transformer.ops"
    binding_name = ops_name + ".attention.flash_attn.flash_attn"
    ops, extension = ModuleType(ops_name), ModuleType("simulated_dense_extension")
    computations = []
    for target in (ops, extension):
        for name in ("flash_attn", "flash_attn_metadata"):
            function = Mock(
                name=name,
                side_effect=AssertionError("Capability queries must not execute ops"),
            )
            setattr(target, name, function)
            computations.append(function)
    load = Mock(return_value=extension)
    binding = ModuleType(binding_name)
    schemas = list(_SCHEMAS)
    binding.flash_attn_op_builder = SimpleNamespace(load=load, schema=lambda: schemas)
    for name, declaration in zip(module._EXPORTS, schemas):
        function = getattr(ops, name)
        function.default = SimpleNamespace(
            _schema=parse_schema(f"{module._TORCH_NAMESPACE}::{declaration}")
        )
        setattr(binding, name, function)

    def resolve(name):
        if name == ops_name:
            return ops
        if name == binding_name:
            return binding
        raise AssertionError(f"Unexpected backend import or fallback: {name}")

    importer = Mock(side_effect=resolve)
    # Replace this leaf's importlib reference, not the global import machinery.
    monkeypatch.setattr(module, "importlib", SimpleNamespace(import_module=importer))
    yield SimpleNamespace(
        module=module,
        generation=generation,
        hardware=hardware,
        sdk=sdk,
        wheel=wheel,
        manifest=manifest,
        dependency=dependency,
        manifest_path=manifest_path,
        write_manifest=write_manifest,
        ops=ops,
        extension=extension,
        importer=importer,
        load=load,
        ops_name=ops_name,
        binding_name=binding_name,
        binding=binding,
        schemas=schemas,
    )
    for function in computations:
        function.assert_not_called()


@pytest.mark.parametrize(
    "absence",
    [
        "manifest",
        "main-profile",
        "flash_attn",
        "flash_attn_metadata",
        "vendor-only",
        "profile-cann-version",
    ],
)
def test_optional_pair_absence_needs_no_sdk_or_backend(capability, absence):
    if absence == "main-profile":
        capability.manifest["third_party"] = [{"name": "sgl_ops_transformer_dsv4"}]
    elif absence in ("flash_attn", "flash_attn_metadata"):
        capability.dependency["ops"].remove(absence)
    elif absence == "vendor-only":
        capability.dependency["python_bindings"] = False
        capability.dependency["binding"] = "vendor_only"
    elif absence == "profile-cann-version":
        capability.dependency["cann_version"] = "9.1.0"
    if absence != "manifest":
        capability.write_manifest()
    capability.sdk.side_effect = RuntimeError("SDK is deliberately not initialized")

    assert capability.module.supports_dense_flash_attn_sinks() is False

    capability.sdk.assert_not_called()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize("version", ["9.2.0", "9.2.1", "9.3.0", "9.10.0"])
def test_arch35_and_supported_cann_versions_load_packaged_pair(capability, version):
    capability.dependency["cann_version"] = version
    capability.sdk.return_value = version
    capability.write_manifest()

    assert capability.module.supports_dense_flash_attn_sinks() is True

    capability.sdk.assert_called_once_with()
    capability.load.assert_called_once_with()
    for impl in ("auto", "cann_ops_transformers_cann920"):
        for op, expected in (
            ("flash_attn", capability.module._cann_impl),
            ("flash_attn_metadata", capability.module._cann_metadata),
        ):
            registered = capability.module.get_impl_by_name(f"attention.{op}", impl)
            assert registered is expected


@pytest.mark.parametrize("capability", [2201], indirect=True)
@pytest.mark.parametrize("impl", ["auto", "cann_ops_transformers_cann920"])
@pytest.mark.parametrize("op", ["flash_attn", "flash_attn_metadata"])
def test_arch22_is_rejected_before_sdk_or_backend(capability, impl, op):
    # Keep the manifest eligible so only the runtime architecture rejects it.
    capability.manifest["arch_version"] = "3510"
    capability.dependency["arch_version"] = "3510"
    capability.write_manifest()
    capability.sdk.side_effect = AssertionError("ARCH22 must not query the SDK")

    assert capability.module.supports_dense_flash_attn_sinks() is False
    with pytest.raises(RuntimeError, match="generation=arch22") as caught:
        capability.module.get_impl_by_name(f"attention.{op}", impl)

    assert type(caught.value).__name__ == "UnsupportedGenerationError"
    assert caught.value.supported_generations == frozenset(
        {capability.generation.Generation.ARCH35}
    )
    capability.sdk.assert_not_called()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize(
    "packaged_version,runtime_version",
    [("9.2.0", "9.10.0"), ("9.10.0", "9.2.0")],
)
def test_packaged_and_runtime_versions_need_not_match(
    capability, packaged_version, runtime_version
):
    capability.dependency["cann_version"] = packaged_version
    capability.sdk.return_value = runtime_version
    capability.write_manifest()

    assert capability.module.supports_dense_flash_attn_sinks() is True
    capability.load.assert_called_once_with()


@pytest.mark.parametrize("target", ["manifest", "dependency"])
def test_packaged_pair_requires_arch35_before_sdk_or_backend(capability, target):
    getattr(capability, target)["arch_version"] = "2201"
    capability.write_manifest()
    capability.sdk.side_effect = AssertionError("ARCH22 wheel must not query the SDK")

    assert capability.module.supports_dense_flash_attn_sinks() is False

    capability.sdk.assert_not_called()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize("version", ["8.3.0", "9.1.0", "9.1.99"])
def test_older_runtime_does_not_load_backend(capability, version):
    capability.write_manifest()
    capability.sdk.return_value = version

    assert capability.module.supports_dense_flash_attn_sinks() is False

    capability.sdk.assert_called_once_with()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize("target", ["runtime", "profile"])
def test_invalid_cann_version_is_not_optional_absence(capability, target):
    if target == "runtime":
        capability.sdk.return_value = "invalid-version"
    else:
        capability.dependency["cann_version"] = "invalid-version"
    capability.write_manifest()

    with pytest.raises(ValueError):
        capability.module.supports_dense_flash_attn_sinks()

    if target == "profile":
        capability.sdk.assert_not_called()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize(
    "version,supported",
    [
        ("9.2.0", True),
        ("9.2.1", True),
        ("9.3.0", True),
        ("9.10.0", True),
        ("8.3.0", False),
        ("9.1.0", False),
        ("9.1.99", False),
    ],
)
def test_direct_dispatch_cann_version_guard(capability, version, supported):
    capability.sdk.return_value = version
    if supported:
        assert capability.module._require_cann_version() is None
    else:
        with pytest.raises(RuntimeError, match="Dense FlashAttn requires CANN"):
            capability.module._require_cann_version()

    capability.sdk.assert_called_once_with()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize("detector", ["hardware", "sdk"])
def test_detection_failure_is_not_optional_absence(capability, detector):
    capability.write_manifest()
    error = RuntimeError(f"{detector} detection failed")
    getattr(capability, detector).side_effect = error

    with pytest.raises(RuntimeError) as caught:
        capability.module.supports_dense_flash_attn_sinks()

    assert caught.value is error
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize("damage", ["invalid-json", "bundle-without-manifest"])
def test_corrupt_packaging_is_not_optional_absence(capability, damage):
    if damage == "invalid-json":
        capability.manifest_path.write_text("{")
        expected_error = json.JSONDecodeError
    else:
        (capability.wheel / "_third_party/sgl_ops_transformer").mkdir(parents=True)
        expected_error = RuntimeError

    with pytest.raises(expected_error):
        capability.module.supports_dense_flash_attn_sinks()

    capability.sdk.assert_not_called()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize(
    "python_bindings,binding",
    [(True, "vendor_only"), (False, "upstream_jit"), (True, "unknown_binding")],
    ids=["python-marked-vendor-only", "vendor-marked-python", "unknown-binding"],
)
def test_invalid_binding_manifest_propagates(capability, python_bindings, binding):
    capability.dependency.update(python_bindings=python_bindings, binding=binding)
    capability.write_manifest()

    with pytest.raises(RuntimeError):
        capability.module.supports_dense_flash_attn_sinks()

    capability.sdk.assert_not_called()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize(
    "failure", ["missing-bundle", "missing-dependency", "import-error"]
)
def test_declared_bundle_import_errors_propagate(capability, failure):
    capability.write_manifest()
    if failure == "import-error":
        error = ImportError("undefined symbol in bundled extension")
    else:
        name = (
            capability.ops_name
            if failure == "missing-bundle"
            else "bundled_extension_dependency"
        )
        error = ModuleNotFoundError("declared backend cannot be imported", name=name)
    capability.importer.side_effect = error

    with pytest.raises(type(error)) as caught:
        capability.module.supports_dense_flash_attn_sinks()

    assert caught.value is error
    capability.importer.assert_called_once_with(capability.ops_name)
    capability.load.assert_not_called()


@pytest.mark.parametrize("target", ["ops", "extension"])
@pytest.mark.parametrize("export", ["flash_attn", "flash_attn_metadata"])
def test_declared_pair_requires_both_python_and_native_exports(
    capability, target, export
):
    capability.write_manifest()
    delattr(getattr(capability, target), export)

    with pytest.raises(AttributeError, match=export):
        capability.module.supports_dense_flash_attn_sinks()

    if target == "ops":
        capability.load.assert_not_called()
    else:
        capability.load.assert_called_once_with()


def test_native_loader_error_propagates_and_can_retry(capability):
    capability.write_manifest()
    error = RuntimeError("native bridge ABI mismatch")
    capability.load.side_effect = error

    with pytest.raises(RuntimeError) as caught:
        capability.module.supports_dense_flash_attn_sinks()
    assert caught.value is error
    capability.load.assert_called_once_with()

    capability.load.side_effect = None
    assert capability.module.supports_dense_flash_attn_sinks() is True
    assert capability.module.supports_dense_flash_attn_sinks() is True
    assert capability.load.call_count == 2  # Failure is retried; success is cached.


def test_success_resolves_both_exports_and_caches_native_loading(capability):
    capability.write_manifest()

    assert capability.module.supports_dense_flash_attn_sinks() is True
    assert capability.module.supports_dense_flash_attn_sinks() is True

    assert capability.importer.call_args_list == [
        call(capability.ops_name),
        call(capability.binding_name),
    ]
    capability.load.assert_called_once_with()


@pytest.mark.parametrize("export", ["flash_attn", "flash_attn_metadata"])
@pytest.mark.parametrize(
    "damage", ["external-namespace", "missing-schema", "argument-type", "return-type"]
)
def test_dispatcher_abi_failures_precede_native_loading(capability, export, damage):
    capability.write_manifest()
    function = getattr(capability.ops, export)
    schema = str(function.default._schema)
    if damage == "external-namespace":
        schema = schema.replace(capability.module._TORCH_NAMESPACE, "cann_ops_transformer")
    elif damage == "missing-schema":
        function.default = None
    elif damage == "argument-type":
        declaration = _SCHEMAS[capability.module._EXPORTS.index(export)]
        declaration = declaration.replace(
            "float softmax_scale=1.0", "int softmax_scale=1"
        ).replace("int num_heads_q", "float num_heads_q")
        schema = f"{capability.module._TORCH_NAMESPACE}::{declaration}"
    else:
        schema = schema.replace("-> (Tensor, Tensor)", "-> Tensor").replace(
            "-> Tensor", "-> Tensor[]"
        )
    if damage != "missing-schema":
        function.default._schema = parse_schema(schema)

    with pytest.raises(RuntimeError, match="dispatcher ABI mismatch"):
        capability.module.supports_dense_flash_attn_sinks()
    capability.load.assert_not_called()


@pytest.mark.parametrize("old_binding", [False, True])
def test_legacy_16_argument_metadata_is_not_reported_available(capability, old_binding):
    capability.write_manifest()
    declaration = (
        capability.schemas[1]
        .replace("int? head_dim_v=None, ", "")
        .replace(", bool is_grad_enabled=False", "")
        .replace(", float dropout_p=0.0", "")
    )
    capability.ops.flash_attn_metadata.default._schema = parse_schema(
        f"{capability.module._TORCH_NAMESPACE}::{declaration}"
    )
    if old_binding:
        # A stale staged builder must not legitimize an equally stale dispatcher.
        capability.schemas[1] = declaration
    with pytest.raises(RuntimeError, match="dispatcher ABI mismatch"):
        capability.module.supports_dense_flash_attn_sinks()
    capability.load.assert_not_called()


@pytest.mark.parametrize("old_binding", [False, True])
@pytest.mark.parametrize("export", ["flash_attn", "flash_attn_metadata"])
def test_previous_pin_without_dropout_is_not_reported_available(
    capability, export, old_binding
):
    capability.write_manifest()
    index = capability.module._EXPORTS.index(export)
    declaration = capability.schemas[index].replace(", float dropout_p=0.0", "")
    declaration = declaration.replace(", Tensor? seed=None, Tensor? offset=None", "")
    getattr(capability.ops, export).default._schema = parse_schema(
        f"{capability.module._TORCH_NAMESPACE}::{declaration}"
    )
    if old_binding:
        # An old builder and its dispatcher must not pass as the current pair.
        capability.schemas[index] = declaration
    with pytest.raises(RuntimeError, match="dispatcher ABI mismatch"):
        capability.module.supports_dense_flash_attn_sinks()
    capability.load.assert_not_called()


@pytest.mark.parametrize("damage", ["default", "keyword-only", "export-identity"])
def test_metadata_contract_and_export_identity_are_checked(capability, damage):
    capability.write_manifest()
    function = capability.ops.flash_attn_metadata
    if damage == "export-identity":
        capability.binding.flash_attn_metadata = Mock()
    else:
        schema = str(function.default._schema)
        schema = (
            schema.replace("is_grad_enabled=False", "is_grad_enabled=True")
            if damage == "default"
            else schema.replace("*, ", "")
        )
        function.default._schema = parse_schema(schema)
    with pytest.raises(RuntimeError, match="dispatcher ABI mismatch"):
        capability.module.supports_dense_flash_attn_sinks()
    capability.load.assert_not_called()


@pytest.fixture
def metadata_dispatch(capability, monkeypatch):
    backend = Mock(return_value=object())
    lookup = Mock(return_value=backend)
    monkeypatch.setattr(capability.module, "get_impl_by_name", lookup)
    return backend, lookup


@pytest.mark.parametrize("explicit_dropout", [False, True])
def test_attention_forwards_dropout_defaults_and_explicit_parameters(
    capability, metadata_dispatch, explicit_dropout
):
    backend, lookup = metadata_dispatch
    inputs = (object(), object(), object())
    seed, offset = object(), object()
    parameters = dict(dropout_p=0.25, seed=seed, offset=offset) if explicit_dropout else {}

    result = capability.module.flash_attn(*inputs, **parameters)

    lookup.assert_called_once_with("attention.flash_attn", "auto")
    assert result is backend.return_value
    assert backend.call_args.args == inputs
    arguments = backend.call_args.kwargs
    assert arguments["dropout_p"] == (0.25 if explicit_dropout else 0.0)
    assert arguments["seed"] is (seed if explicit_dropout else None)
    assert arguments["offset"] is (offset if explicit_dropout else None)
    assert arguments["return_softmax_lse"] is False


def test_metadata_forwards_explicit_dropout(capability, metadata_dispatch):
    backend, lookup = metadata_dispatch
    result = capability.module.flash_attn_metadata(
        16,
        2,
        64,
        batch_size=2,
        max_seqlen_q=8,
        max_seqlen_kv=65,
        dropout_p=0.25,
    )

    lookup.assert_called_once_with("attention.flash_attn_metadata", "auto")
    assert result is backend.return_value
    assert backend.call_args.kwargs["dropout_p"] == 0.25


@pytest.mark.parametrize("layout", [None, "BSND", "BNSD"])
def test_metadata_without_length_tensors_defaults_to_no_mask(
    capability, metadata_dispatch, layout
):
    backend, lookup = metadata_dispatch
    result = capability.module.flash_attn_metadata(
        16,
        2,
        64,
        batch_size=2,
        max_seqlen_q=8,
        max_seqlen_kv=65,
        layout_q=layout,
        layout_kv=layout,
        layout_out=layout,
    )
    lookup.assert_called_once_with("attention.flash_attn_metadata", "auto")
    assert result is backend.return_value
    backend.assert_called_once_with(
        16,
        2,
        64,
        head_dim_v=-1,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        seqused_q=None,
        seqused_kv=None,
        batch_size=2,
        max_seqlen_q=8,
        max_seqlen_kv=65,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        layout_q=layout or "BSND",
        layout_kv=layout or "BSND",
        layout_out=layout or "BSND",
        is_grad_enabled=False,
        dropout_p=0.0,
    )


@pytest.mark.parametrize("mask_mode,win_left,win_right", [(3, -1, -1), (4, 127, 0)])
@pytest.mark.parametrize("explicit_maxima", [False, True])
def test_metadata_paged_lengths_preserve_explicit_mask_and_maxima(
    capability, metadata_dispatch, mask_mode, win_left, win_right, explicit_maxima
):
    backend, _ = metadata_dispatch
    cu_q, used_q, used_kv = object(), object(), object()
    maxima = dict(max_seqlen_q=8, max_seqlen_kv=128) if explicit_maxima else {}
    capability.module.flash_attn_metadata(
        16,
        2,
        64,
        head_dim_v=64,
        batch_size=2,
        cu_seqlens_q=cu_q,
        seqused_q=used_q,
        seqused_kv=used_kv,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_out="TND",
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        **maxima,
    )
    arguments = backend.call_args.kwargs
    assert arguments["cu_seqlens_q"] is cu_q
    assert arguments["seqused_q"] is used_q
    assert arguments["seqused_kv"] is used_kv
    assert arguments["cu_seqlens_kv"] is None
    assert arguments["max_seqlen_q"] == (8 if explicit_maxima else -1)
    assert arguments["max_seqlen_kv"] == (128 if explicit_maxima else -1)
    assert arguments["head_dim_v"] == 64
    assert arguments["mask_mode"] == mask_mode
    assert arguments["win_left"] == win_left
    assert arguments["win_right"] == win_right


def test_metadata_dense_used_lengths_allow_native_sentinels(capability, metadata_dispatch):
    backend, _ = metadata_dispatch
    used_q, used_kv = object(), object()
    capability.module.flash_attn_metadata(16, 2, 64, seqused_q=used_q, seqused_kv=used_kv)
    arguments = backend.call_args.kwargs
    assert arguments["seqused_q"] is used_q
    assert arguments["seqused_kv"] is used_kv
    assert arguments["batch_size"] == -1
    assert arguments["max_seqlen_q"] == -1
    assert arguments["max_seqlen_kv"] == -1
    assert arguments["mask_mode"] == 0


@pytest.mark.parametrize(
    "overrides,missing",
    [
        ({"layout_q": "TND"}, "cu_seqlens_q"),
        ({"layout_kv": "TND"}, "cu_seqlens_kv"),
        ({"layout_kv": "PA_BBND"}, "seqused_kv"),
        ({"layout_kv": "PA_BNBD"}, "seqused_kv"),
        ({"layout_kv": "PA_NZ"}, "seqused_kv"),
        ({"batch_size": None}, "batch_size"),
        ({"max_seqlen_q": None}, "max_seqlen_q"),
        ({"max_seqlen_q": -1}, "max_seqlen_q"),
        ({"max_seqlen_kv": None}, "max_seqlen_kv"),
        ({"max_seqlen_kv": -1}, "max_seqlen_kv"),
    ],
)
def test_metadata_missing_layout_lengths_fail_before_native_dispatch(
    capability, metadata_dispatch, overrides, missing
):
    backend, lookup = metadata_dispatch
    arguments = dict(batch_size=2, max_seqlen_q=8, max_seqlen_kv=65)
    arguments.update(overrides)
    with pytest.raises(ValueError, match=missing):
        capability.module.flash_attn_metadata(16, 2, 64, **arguments)
    lookup.assert_not_called()
    backend.assert_not_called()
