# SPDX-License-Identifier: Apache-2.0

"""Representative grid sizes and BF16 inputs for vision operator tests."""

import pytest

torch = pytest.importorskip("torch")

# The 2400 x 1700 and 574 x 424 images in SGLang #59860.
# The first TP4 rank owns 2,148 queries of the larger grid.
SMALL_ROWS = 34 * 46
FULL_ROWS = 78 * 110
LOCAL_ROWS = 2148
HIDDEN_SIZE = 1024


def generate_data(tokens, width):
    torch.npu.manual_seed(42)
    return torch.randn(tokens, width, dtype=torch.bfloat16)
