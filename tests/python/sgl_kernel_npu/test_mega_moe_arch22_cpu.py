"""CPU-only checks for the vendored arch22 MegaMoE wrapper and upstream parity."""

import ast
import importlib.util
import shutil
import subprocess
import sys
import types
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
WORKER_PATH = ROOT / "tests/python/operators/moe/mega_moe_arch22_worker.py"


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


@pytest.fixture()
def worker_module(monkeypatch):
    fake_torch_npu = types.ModuleType("torch_npu")
    fake_torch_npu.get_npu_format = lambda tensor: 2
    fake_torch_npu.npu_format_cast = lambda tensor, fmt: tensor
    fake_torch_npu.npu = types.SimpleNamespace(
        config=types.SimpleNamespace(allow_internal_format=True)
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

    fake_cann_pkg = types.ModuleType("cann_ops_transformer")
    fake_cann_ops = types.ModuleType("cann_ops_transformer.ops")
    fake_cann_ops.get_symm_buffer_for_mega_moe = lambda *a, **kw: None
    fake_cann_ops.mega_moe = lambda *a, **kw: None
    fake_cann_pkg.ops = fake_cann_ops
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", fake_cann_pkg)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", fake_cann_ops)

    fake_sgl_pkg = types.ModuleType("sgl_kernel_npu")
    fake_sgl_operators = types.ModuleType("sgl_kernel_npu.operators")
    fake_sgl_moe = types.ModuleType("sgl_kernel_npu.operators.moe")
    fake_sgl_moe.mega_moe = lambda *a, **kw: None
    fake_sgl_operators.moe = fake_sgl_moe
    fake_sgl_pkg.operators = fake_sgl_operators
    monkeypatch.setitem(sys.modules, "sgl_kernel_npu", fake_sgl_pkg)
    monkeypatch.setitem(sys.modules, "sgl_kernel_npu.operators", fake_sgl_operators)
    monkeypatch.setitem(sys.modules, "sgl_kernel_npu.operators.moe", fake_sgl_moe)

    return _load_module("mega_moe_arch22_worker_cpu", WORKER_PATH)


def _pack_fp32_scale(scale):
    return scale.view(torch.int32).to(torch.int64).view(torch.uint64)


def _unpack_fp32_scale(bits):
    return bits.view(torch.int64).to(torch.int32).view(torch.float32)


def _single_ffn(x_row, w1, w2, b1=None, b2=None):
    h = x_row.float() @ w1.float()
    if b1 is not None:
        h = h + b1.float()
    gate, up = h.chunk(2, dim=-1)
    act = torch.nn.functional.silu(gate) * up
    out = act @ w2.float()
    if b2 is not None:
        out = out + b2.float()
    return out


@pytest.mark.parametrize("quant_mode", ["bf16", "w8a8"])
def test_dense_reference_matches_global_moe(worker_module, monkeypatch, quant_mode):
    ep = 2
    local_experts = 3
    hidden, inter, topk = 16, 8, 2
    rows_per_rank = [4, 3]
    max_rows = max(rows_per_rank)
    is_quant = quant_mode == "w8a8"

    def make_quant_expert(seed):
        gen = torch.Generator().manual_seed(seed)
        w1 = torch.randint(-8, 9, (hidden, 2 * inter), generator=gen, dtype=torch.int8)
        w2 = torch.randint(-8, 9, (inter, hidden), generator=gen, dtype=torch.int8)
        s1 = (torch.rand(2 * inter, generator=gen) * 0.02 + 0.005).float()
        s2 = (torch.rand(hidden, generator=gen) * 0.02 + 0.005).float()
        b1 = torch.randn(2 * inter, generator=gen).float() * 0.01
        b2 = torch.randn(hidden, generator=gen).float() * 0.01
        return w1, w2, _pack_fp32_scale(s1), _pack_fp32_scale(s2), b1, b2

    rank_inputs = []
    rank_experts = []
    rank_shared = []
    for r in range(ep):
        rows = rows_per_rank[r]
        gen = torch.Generator().manual_seed(500 + r)
        x = torch.randn(rows, hidden, generator=gen).bfloat16()
        ids = torch.randint(
            0, ep * local_experts, (rows, topk), generator=gen, dtype=torch.int32
        )
        ids[0, 0] = 0
        ids[0, 1] = ep * local_experts - 1
        weights = torch.softmax(torch.randn(rows, topk, generator=gen), dim=-1)
        active = torch.tensor([1, 0, 1, 1][:rows], dtype=torch.int8)
        experts = []
        for i in range(local_experts):
            if is_quant:
                experts.append(make_quant_expert(700 + r * 10 + i))
            else:
                eg = torch.Generator().manual_seed(700 + r * 10 + i)
                w1 = (torch.randn(hidden, 2 * inter, generator=eg) * 0.1).bfloat16()
                w2 = (torch.randn(inter, hidden, generator=eg) * 0.1).bfloat16()
                experts.append((w1, w2, None, None, None, None))
        if is_quant:
            sw1, _, ss1, _, sb1, _ = make_quant_expert(900 + r)
            sb2 = (
                torch.randn(
                    hidden, generator=torch.Generator().manual_seed(960 + r)
                ).float()
                * 0.01
            )
        else:
            sg = torch.Generator().manual_seed(900 + r)
            sw1 = (torch.randn(hidden, 2 * inter, generator=sg) * 0.1).bfloat16()
            ss1 = sb1 = sb2 = None
        sw2 = (
            torch.randn(inter, hidden, generator=torch.Generator().manual_seed(950 + r))
            * 0.1
        ).bfloat16()
        rank_inputs.append((x, ids, weights, active))
        rank_experts.append(experts)
        rank_shared.append((sw1, sw2, ss1, sb1, sb2))

    expected = []
    for r in range(ep):
        x, ids, weights, active = rank_inputs[r]
        exp = torch.zeros(x.shape[0], hidden)
        for t in range(x.shape[0]):
            for k in range(topk):
                if active[t] == 0:
                    continue
                owner, li = divmod(int(ids[t, k]), local_experts)
                w1, w2, s1, s2, b1, b2 = rank_experts[owner][li]
                if is_quant:
                    w1 = w1.float() * _unpack_fp32_scale(s1)[None, :]
                    w2 = w2.float() * _unpack_fp32_scale(s2)[None, :]
                exp[t] += weights[t, k].float() * _single_ffn(x[t], w1, w2, b1, b2)
            sw1, sw2, ss1, sb1, sb2 = rank_shared[r]
            if is_quant:
                sw1 = sw1.float() * _unpack_fp32_scale(ss1)[None, :]
            exp[t] += _single_ffn(x[t], sw1, sw2, sb1, sb2)
        expected.append(exp)

    partials = {}
    state = {"rank": 0, "total": None}

    def fake_all_reduce(tensor, op=None, group=None):
        if tensor.numel() == 1:
            tensor.fill_(max_rows)
        elif state["total"] is not None:
            tensor.copy_(state["total"])
        else:
            partials[state["rank"]] = tensor.clone()

    def fake_all_gather(out_list, tensor, group=None):
        index_by_dtype = {
            torch.bfloat16: 0,
            torch.int64: 1,
            torch.float32: 2,
            torch.int8: 3,
        }
        idx = index_by_dtype[tensor.dtype]
        for r in range(ep):
            src_t = rank_inputs[r][idx]
            padded = torch.zeros_like(tensor)
            padded[: src_t.shape[0]] = src_t
            out_list[r].copy_(padded)

    monkeypatch.setattr(worker_module.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(worker_module.dist, "all_gather", fake_all_gather)

    def run_ref(r):
        x, ids, weights, active = rank_inputs[r]
        experts = rank_experts[r]
        sw1, sw2, ss1, sb1, sb2 = rank_shared[r]
        return worker_module.dense_reference(
            x,
            ids.long(),
            weights.float(),
            [e[0] for e in experts],
            [e[1] for e in experts],
            ep,
            r,
            "swiglu",
            None,
            {},
            s1_list=[e[2] for e in experts] if is_quant else None,
            s2_list=[e[3] for e in experts] if is_quant else None,
            b1_list=[e[4] for e in experts] if is_quant else None,
            b2_list=[e[5] for e in experts] if is_quant else None,
            sw1_list=[sw1],
            sw2_list=[sw2],
            ss1_list=[ss1] if is_quant else None,
            sb1_list=[sb1] if is_quant else None,
            sb2_list=[sb2] if is_quant else None,
            active_mask=active,
        )

    for r in range(ep):
        state["rank"] = r
        run_ref(r)
    state["total"] = partials[0] + partials[1]
    for r in range(ep):
        state["rank"] = r
        actual = run_ref(r)
        torch.testing.assert_close(actual, expected[r], atol=2e-4, rtol=2e-4)
