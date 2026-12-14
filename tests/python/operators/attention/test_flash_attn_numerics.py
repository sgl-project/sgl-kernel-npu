"""Additional dense FlashAttn numerical coverage with the logical-KV oracle.

The registered extra_checks marker keeps long KV cases out of default CI.
From the repository root, select each group independently with:

    pytest tests/python/operators/attention/test_flash_attn_numerics.py::TestLongKVFullAttention -m extra_checks
    pytest tests/python/operators/attention/test_flash_attn_numerics.py::TestLongKVSlidingWindowAttention -m extra_checks
    pytest tests/python/operators/attention/test_flash_attn_numerics.py::TestSlidingWindowSinkWeights

The original Full/SWA suites and their W=128 endpoint cases remain unchanged.
"""

import math

import pytest
import torch

from tests.python.operators.attention.test_flash_attn import (
    _assert_output,
    _logical_inputs,
    _pack_pages,
    _run_attention,
    dense_flash_attn_available,  # noqa: F401
)


# One verified local-head geometry keeps this opt-in matrix bounded: two KV
# lengths crossed with decode and prefix chunk, separately for Full and SWA.
LONG_KV_CASES = [
    pytest.param(1, 2049, id="decode-q1-kv2049"),
    pytest.param(8, 2049, id="prefix-q8-kv2049"),
    pytest.param(1, 16384, id="decode-q1-kv16384"),
    pytest.param(8, 16384, id="prefix-q8-kv16384"),
]


def _check_long_kv(q_length, kv_length, record_property, *, sliding_window):
    logical = _logical_inputs((16, 2), (q_length,), (kv_length,), seed=20261201)
    # Reuse the shuffled, noncontiguous physical pages with poisoned gaps; the
    # FP32 oracle still reads only the independent logical CPU BF16 KV tensors.
    output = _run_attention(
        logical,
        _pack_pages(logical),
        sliding_window=sliding_window,
        explicit_lengths=True,
    )
    _assert_output(output, logical, record_property, sliding_window=sliding_window)


@pytest.mark.extra_checks
class TestLongKVFullAttention:
    @pytest.mark.parametrize("q_length,kv_length", LONG_KV_CASES)
    def test_long_kv(self, q_length, kv_length, record_property):
        _check_long_kv(q_length, kv_length, record_property, sliding_window=False)


@pytest.mark.extra_checks
class TestLongKVSlidingWindowAttention:
    @pytest.mark.parametrize("q_length,kv_length", LONG_KV_CASES)
    def test_long_kv(self, q_length, kv_length, record_property):
        _check_long_kv(q_length, kv_length, record_property, sliding_window=True)


class TestSlidingWindowSinkWeights:
    def test_single_visible_token_nonzero_sinks(self, record_property):
        # With one visible KV and Q=K=0, the output is 1 / (1 + exp(sink)).
        # Ignoring nonzero sinks would incorrectly return 0.5 for both heads.
        logical = _logical_inputs((2, 1), (1,), (1,), zeros=True)
        logical.values[0].fill_(1.0)
        logical.sinks[0] = math.log(3.0)
        logical.sinks[1] = -math.log(3.0)
        output = _run_attention(logical, _pack_pages(logical), sliding_window=True)
        actual = _assert_output(output, logical, record_property, sliding_window=True)
        expected = torch.empty(logical.q.shape, dtype=torch.float32, device="cpu")
        expected[:, 0, :] = 0.25
        expected[:, 1, :] = 0.75
        # Both targets are exactly representable in BF16. Keep this assertion
        # exact, independent of the general BF16 tolerance and numerical oracle.
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
