"""Shared helpers for LoRA sgemmc tests."""

import pytest

torch = pytest.importorskip("torch")


def skip_bf16_model_scale_timeout(case, dtype, op_name):
    """Skip the known BF16 model-scale timeout on CANN 9.2.x and 9.3.x."""
    if case["name"] != "model-scale-all-ranks" or dtype != torch.bfloat16:
        return
    try:
        from sgl_kernel_npu.operators.utils.cann import detect_cann_version

        version = detect_cann_version()
    except RuntimeError:
        return
    if version.startswith(("9.2.", "9.3.")):
        pytest.skip(
            f"{op_name} BF16 model-scale-all-ranks skipped due to a known "
            "AICore timeout (507014) on arch35 with CANN 9.2.x or 9.3.x"
        )
