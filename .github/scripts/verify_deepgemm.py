"""Check the installed DeepGEMM wheel on a release runner without an NPU."""

import inspect
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory


def verify_headers(source, package):
    # Nested JIT headers are only read on the first device launch.
    include = source / "deep_gemm" / "include"
    headers = list(include.rglob("*.hpp"))
    if not headers:
        raise FileNotFoundError(f"No DeepGEMM JIT headers in {include}")
    for header in headers:
        installed = package / "include" / header.relative_to(include)
        if installed.read_bytes() != header.read_bytes():
            raise ValueError(f"JIT header differs from source: {installed}")


def verify_install(source, target):
    sys.path.insert(0, str(target))
    import deep_gemm as dg
    import torch

    package = target / "deep_gemm"
    assert Path(dg.__file__).parent == package
    assert Path(dg._C.__file__).parent == package
    assert dg.__version__ == version("sgl-deepgemm-ascend")
    torch_version = torch.__version__.split("+", 1)[0]
    has_syrk = os.environ["CANN_VERSION"] != "9.2.0"
    variant = "full" if has_syrk else "cann92.nosyrk"
    assert dg.__version__.endswith(f".torch{torch_version}.{variant}")
    stubs = (package / "_C.pyi").read_text()
    for name, expected in (("batched_syrk", has_syrk), ("batched_symm", True)):
        assert hasattr(dg._C, name) == expected, name
        assert hasattr(dg, name) == expected, name
        assert (f"def {name}(" in stubs) == expected, name
    verify_headers(source, package)

    for op in (
        dg.SymmBuffer.transform_weights,
        dg.transform_weights_for_mega_moe,
        dg.mega_mhc,
        dg.bf16_mega_gate,
        dg.bf16_gemm_nt,
        dg.fp8_gemm_nt,
        dg.fp8_fp4_gemm_nt,
        dg.m_grouped_fp8_gemm_nt_contiguous,
        dg.fp8_einsum,
        dg.transform_sf_into_required_layout,
        dg.tf32_hc_prenorm_gemm,
        dg.get_paged_mqa_logits_metadata,
        dg.fp8_fp4_paged_mqa_logits,
        dg.get_paged_sparse_mqa_logits_metadata,
        dg.fp8_fp4_paged_sparse_mqa_logits,
        dg.experimental.v41f_qkv_lora,
        dg.experimental.v41f_wv_o_proj,
    ):
        assert callable(op), op
    parameters = inspect.signature(dg.fp8_fp4_mega_moe).parameters
    for arg in ("shared_routed_post_scale", "num_ai_cores"):
        assert arg in parameters
        assert arg in dg._C.fp8_fp4_mega_moe.__doc__
    print("DeepGEMM import OK", platform.machine(), dg.__version__)


if __name__ == "__main__":
    source, wheel = sys.argv[1:]
    with TemporaryDirectory() as target:
        pip = [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps"]
        subprocess.run([*pip, "--target", target, wheel], check=True)
        verify_install(Path(source), Path(target))
