"""Shared helpers for LoRA sgemmc tests."""

import pytest

torch = pytest.importorskip("torch")


def skip_cann_9_2_bf16_model_scale(case, dtype, op_name):
    """Skip the BF16 model-scale case until sgemmc is fixed on CANN 9.2.x."""
    if case["name"] != "model-scale-all-ranks" or dtype != torch.bfloat16:
        return
    try:
        from sgl_kernel_npu.operators.utils.cann import detect_cann_version

        cann_9_2 = detect_cann_version().startswith("9.2.")
    except RuntimeError:
        cann_9_2 = False
    if cann_9_2:
        pytest.skip(
            f"{op_name} BF16 model-scale-all-ranks hits AICore timeout on CANN 9.2.x"
        )
