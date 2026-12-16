"""Exercise short contexts, causal boundaries, padding and multi-core row reuse."""

import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance


@pytest.mark.parametrize("rows", [1, 16, 129])
def test_longcat_restore_windows(rows):
    from sgl_kernel_npu.operators.indexer import longcat_restore_windows

    ends = [65540, 0, 15, 16, 1039, 1040, 1041, 2047, 2048, 66560]
    visible = torch.tensor(
        [ends[i % len(ends)] for i in range(rows)], dtype=torch.int32
    )
    indices = torch.arange(1024, dtype=torch.int32).repeat(rows, 1, 1)
    indices[:, 0, 0] = -1
    indices[:, 0, 1] = visible - 1
    scores = torch.arange(1024, dtype=torch.float32).repeat(rows, 1, 1)
    args = tuple(t.npu() for t in (indices, scores, visible))
    executor = check_accuracy(longcat_restore_windows, args=args)
    check_performance(executor, enable_perf=rows == 16)


@pytest.mark.extra_checks
def test_invalid_window_inputs():
    from sgl_kernel_npu.operators.indexer import longcat_restore_windows

    indices = torch.zeros((2, 1, 1024), dtype=torch.int32)
    visible = torch.zeros(2, dtype=torch.int32)
    with pytest.raises(ValueError, match="visible"):
        longcat_restore_windows(indices, indices.float(), visible[:1])
    with pytest.raises(TypeError, match="float32"):
        longcat_restore_windows(indices, indices.half(), visible)
    with pytest.raises(ValueError, match="indices"):
        longcat_restore_windows(indices[..., :512], indices.float(), visible)
