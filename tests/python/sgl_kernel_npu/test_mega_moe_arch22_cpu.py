"""CPU-only checks for the vendored arch22 MegaMoE wrapper and upstream parity."""

import ast
import importlib.util
import shutil
import subprocess
import sys
import typing
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
WRAPPER_PATH = (
    ROOT / "python/sgl_kernel_npu/sgl_kernel_npu/operators/moe/mega_moe_arch22.py"
)
UPSTREAM_ROOT = ROOT.parent / "ops-transformer"
UPSTREAM_WRAPPER = UPSTREAM_ROOT / "mc2/mega_moe/torch_extension/mega_moe.py"
SYNC_SCRIPT = ROOT / "scripts/mega_moe_arch22/sync_from_upstream.py"
LAYOUT_TEST = ROOT / "tests/csrc/mega_moe_arch22/test_layout.cpp"
ARCH22_KERNEL = ROOT / "csrc/moe/mega_moe_arch22/op_kernel/arch22"
ACL_HOLDERS_TEST = ROOT / "tests/csrc/mega_moe_arch22/test_acl_holders.cpp"
ACL_HOLDERS_PKG = ROOT / "csrc/moe/mega_moe_arch22"
MOCK_ACL_INCLUDE = ROOT / "tests/csrc/mega_moe_arch22/mock_acl"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def wrapper():
    return _load_module("mega_moe_arch22_cpu", WRAPPER_PATH)


@pytest.fixture(scope="module")
def upstream_wrapper():
    if not UPSTREAM_WRAPPER.is_file():
        pytest.skip("ops-transformer checkout not available")
    tree = ast.parse(UPSTREAM_WRAPPER.read_text(encoding="utf-8"))
    wanted = {
        "_CLAMP_DEFAULT",
        "_ALPHA_DEFAULT",
        "_BETA_DEFAULT",
        "_ALLOWED_ACTIVATION_KEYS",
        "_normalize_activation_params",
    }
    nodes = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) in wanted for t in node.targets)
        )
        or (isinstance(node, ast.FunctionDef) and node.name in wanted)
    ]
    module = ast.Module(body=nodes, type_ignores=[])
    namespace = {"Dict": typing.Dict, "List": typing.List, "Optional": typing.Optional}
    exec(compile(module, str(UPSTREAM_WRAPPER), "exec"), namespace)
    return type("UpstreamActivation", (), namespace)


@pytest.mark.parametrize(
    "activation,clamp,params",
    [
        ("swiglu", None, None),
        ("swiglu", 0.0, None),
        ("swiglu", -1.0, None),
        ("swiglu", float("nan"), None),
        ("swiglu", 2.5, {}),
        ("swiglustep", None, None),
        ("swiglustep", 1.25, {}),
        ("swigluoai", None, None),
        ("swigluoai", 3.0, {"alpha": 1.5}),
        ("swigluoai", 0.0, {"alpha": 2.0, "beta": -0.5}),
        ("situglu", None, None),
        ("situglu", 9.9, {"beta": 4.0}),
        ("situglu", None, {"beta": 2.0, "linear_beta": 0.75}),
    ],
)
def test_activation_params_match_upstream(
    wrapper, upstream_wrapper, activation, clamp, params
):
    expected = upstream_wrapper._normalize_activation_params(activation, clamp, params)
    actual = wrapper._normalize_activation_params(activation, clamp, params)
    assert actual == expected
    assert all(isinstance(v, float) for v in actual)


@pytest.mark.parametrize(
    "activation,clamp,params",
    [
        ("gelu", 1.0, None),
        ("swiglu", None, {"alpha": 1.0}),
        ("swigluoai", None, {"beta": 1.0, "gamma": 2.0}),
        ("situglu", None, {"alpha": 1.0}),
    ],
)
def test_invalid_activation_params_match_upstream(
    wrapper, upstream_wrapper, activation, clamp, params
):
    with pytest.raises(ValueError):
        upstream_wrapper._normalize_activation_params(activation, clamp, params)
    with pytest.raises(ValueError):
        wrapper._normalize_activation_params(activation, clamp, params)


def test_support_gate(wrapper, monkeypatch):
    monkeypatch.setattr(wrapper, "is_arch22_ascendc_available", lambda: True)
    assert wrapper.check_arch22_ascendc_supported() is None
    assert wrapper.check_arch22_ascendc_supported(activation="swigluoai") is None
    assert "not supported on arch22" in wrapper.check_arch22_ascendc_supported(
        activation="gelu"
    )
    assert "scales" in wrapper.check_arch22_ascendc_supported(scales=torch.empty(1))
    assert "FP8/FP4" in wrapper.check_arch22_ascendc_supported(weight1_type=23)
    assert "FP8/FP4" in wrapper.check_arch22_ascendc_supported(
        weight2_type=torch.float8_e4m3fn
    )
    assert "shared FP8/FP4" in wrapper.check_arch22_ascendc_supported(
        shared_expert_quant_out_dtype=torch.float8_e4m3fn,
        shared_l1_weights=[torch.empty(1)],
    )
    assert (
        wrapper.check_arch22_ascendc_supported(
            shared_expert_quant_out_dtype=torch.bfloat16,
            shared_l1_weights=[torch.empty(1)],
        )
        is None
    )

    monkeypatch.setattr(wrapper, "is_arch22_ascendc_available", lambda: False)
    assert "not built" in wrapper.check_arch22_ascendc_supported()


def test_torch_adapter_schema_matches_python_kwargs():
    import re

    source = (ROOT / "csrc/moe/mega_moe_arch22/torch_adapter.cpp").read_text()
    pos = source.index("sgl_mega_moe(Tensor context")
    start = source.rindex('"', 0, pos)
    end = source.index('-> (Tensor, Tensor)"', pos) + len('-> (Tensor, Tensor)"')
    literals = re.findall(r'"((?:[^"\\]|\\.)*)"', source[start:end])
    schema_text = "".join(literals)
    parsed = torch._C.parse_schema(schema_text)
    assert len(parsed.arguments) == 35
    for token in (
        "float[]? activation_params=None",
        "int combine_comm_mode=0",
        "int topk_weights_type=0",
        "int rank_num_per_server=2",
        "float activation_clamp=-1.0",
        "int dispatch_quant_out_dtype=28",
        "int shared_expert_quant_out_dtype=28",
    ):
        assert token in schema_text

    schema_names = [arg.name for arg in parsed.arguments]
    tree = ast.parse(WRAPPER_PATH.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "sgl_mega_moe"
    ]
    assert len(calls) == 1
    call = calls[0]
    positional = [
        ("sym_buffer.context", "context"),
        ("x", "x"),
        ("topk_ids", "topk_ids"),
        ("topk_weights", "topk_weights"),
        ("l1_weights", "weight1"),
        ("l2_weights", "weight2"),
        ("sym_buffer.num_experts", "moe_expert_num"),
        ("sym_buffer.ep_world_size", "ep_world_size"),
        ("sym_buffer.ccl_buffer_size", "ccl_buffer_size"),
    ]
    assert [ast.unparse(arg) for arg in call.args] == [expr for expr, _ in positional]
    assert [name for _, name in positional] == schema_names[: len(positional)]
    kw_names = [kw.arg for kw in call.keywords]
    assert len(kw_names) == len(set(kw_names))
    for name in kw_names:
        assert name in schema_names, f"{name} missing from torch_adapter schema"


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, 28),
        (torch.int8, 2),
        (torch.float16, 1),
        (torch.bfloat16, 27),
        (1, 2),
        (5, 1),
        (15, 27),
        (28, 28),
    ],
)
def test_quant_out_dtype_to_ge(wrapper, value, expected):
    assert wrapper._quant_out_dtype_to_ge(value) == expected


@pytest.mark.parametrize("value", [torch.float32, 99, True, "int8"])
def test_quant_out_dtype_to_ge_rejects_invalid(wrapper, value):
    with pytest.raises((TypeError, ValueError)):
        wrapper._quant_out_dtype_to_ge(value)


@pytest.mark.skipif(
    not UPSTREAM_WRAPPER.is_file(), reason="ops-transformer checkout not available"
)
def test_vendored_sources_in_sync():
    result = subprocess.run(
        [
            sys.executable,
            str(SYNC_SCRIPT),
            "--verify",
            "--upstream",
            str(UPSTREAM_ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Verified" in result.stdout


@pytest.mark.skipif(shutil.which("clang++") is None, reason="clang++ not installed")
def test_cpp_layout_parity(tmp_path):
    binary = tmp_path / "test_layout"
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-Wno-logical-op-parentheses",
            "-I",
            str(ARCH22_KERNEL),
            str(LAYOUT_TEST),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert "test_layout OK" in result.stdout


@pytest.mark.skipif(shutil.which("clang++") is None, reason="clang++ not installed")
def test_cpp_acl_holders_deferred_lifetime(tmp_path):
    from torch.utils import cpp_extension

    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    include_flags = [
        flag for path in cpp_extension.include_paths() for flag in ("-I", path)
    ]
    binary = tmp_path / "test_acl_holders"
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-Wno-deprecated-declarations",
            "-I",
            str(ACL_HOLDERS_PKG),
            "-I",
            str(MOCK_ACL_INCLUDE),
            *include_flags,
            str(ACL_HOLDERS_TEST),
            "-L",
            str(torch_lib),
            f"-Wl,-rpath,{torch_lib}",
            "-lc10",
            "-ltorch_cpu",
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert "test_acl_holders OK" in result.stdout
