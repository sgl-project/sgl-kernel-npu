"""Unit tests for the torch_native causal_conv1d_fn implementation."""

import importlib.util
import itertools
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
CAUSAL_CONV1D_FN_PATH = (
    ROOT
    / "python/sgl_kernel_npu/sgl_kernel_npu/implementation/torch_native/mamba/causal_conv1d_fn.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "causal_conv1d_fn_native_cpu", CAUSAL_CONV1D_FN_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MOD = _load_module()
causal_conv1d_fn = _MOD.causal_conv1d_fn
causal_conv1d_fn_native = _MOD.causal_conv1d_fn_native
prepare_data = _MOD.prepare_data


def _single_step_decode_ref(x_step, conv_state, weight, bias, activation):
    """Reference single-token causal conv1d decode step."""
    window = torch.cat([conv_state, x_step.unsqueeze(-1)], dim=-1)
    out = (window.float() * weight.float()).sum(dim=-1)
    if bias is not None:
        out = out + bias.float()
    if activation in ("silu", "swish"):
        out = F.silu(out)
    return out.to(x_step.dtype), window[:, 1:].to(conv_state.dtype)


def _reference_prefill_per_request(
    x_pad,
    weight,
    bias,
    seqlens,
    cache_indices,
    has_initial_state,
    conv_states,
    activation,
):
    """Run each sequence independently to produce gold outputs and final states."""
    batch, dim, max_t = x_pad.shape
    width = weight.shape[1]
    state_len = width - 1
    out_ref = torch.zeros_like(x_pad)
    states_ref = conv_states.clone()

    for idx in range(batch):
        length = int(seqlens[idx].item())
        seg = x_pad[idx, :, :length]
        slot = int(cache_indices[idx].item())
        use_init = (
            bool(has_initial_state[idx].item())
            if has_initial_state is not None
            else False
        )
        init = (
            states_ref[slot].clone()
            if use_init
            else torch.zeros((dim, state_len), dtype=x_pad.dtype)
        )
        ext = torch.cat([init, seg], dim=-1)
        out_i = F.conv1d(
            ext.unsqueeze(0).float(),
            weight.unsqueeze(1).float(),
            bias.float() if bias is not None else None,
            padding=0,
            groups=dim,
        ).squeeze(0)
        if activation in ("silu", "swish"):
            out_i = F.silu(out_i)
        out_ref[idx, :, :length] = out_i.to(x_pad.dtype)
        states_ref[slot] = ext[:, -state_len:].to(conv_states.dtype)

    return out_ref, states_ref


class TestCausalConv1dFnNative(unittest.TestCase):
    def test_mixed_cached_and_fresh_prefill_then_decode_unit_weights(self):
        """Fresh row in a mixed batch must save trailing tokens and decode accurately."""
        width = 4
        dim = 1
        weight = torch.ones((dim, width), dtype=torch.float32)
        bias = None

        # Row 0 has cached history [10, 20, 30]; row 1 is fresh with [1, 2, 3, 4].
        conv_states = torch.zeros((4, dim, width - 1), dtype=torch.float32)
        conv_states[0, 0] = torch.tensor([10.0, 20.0, 30.0])
        conv_states[2, 0] = torch.tensor([99.0, 99.0, 99.0])

        x_pad = torch.tensor(
            [[[40.0, 50.0, 0.0, 0.0]], [[1.0, 2.0, 3.0, 4.0]]], dtype=torch.float32
        )
        query_start_loc = torch.tensor([0, 2, 6], dtype=torch.long)
        cache_indices = torch.tensor([0, 2], dtype=torch.long)
        has_initial_state = torch.tensor([True, False], dtype=torch.bool)

        x_pad_out, initial_states, seqlens, _ = prepare_data(
            x_pad,
            weight,
            query_start_loc,
            cache_indices,
            has_initial_state,
            conv_states,
        )
        out, final_states = causal_conv1d_fn_native(
            x_pad_out,
            weight,
            bias,
            seqlens=seqlens,
            has_initial_state=has_initial_state,
            initial_states=initial_states,
            return_final_states=True,
            activation=None,
        )
        conv_states.index_copy_(0, cache_indices, final_states)

        torch.testing.assert_close(out[0, 0, :2], torch.tensor([100.0, 140.0]))
        torch.testing.assert_close(out[1, 0, :4], torch.tensor([1.0, 3.0, 6.0, 10.0]))
        torch.testing.assert_close(conv_states[0, 0], torch.tensor([30.0, 40.0, 50.0]))
        torch.testing.assert_close(conv_states[2, 0], torch.tensor([2.0, 3.0, 4.0]))

        # Next decode token 5 for the fresh request must yield 2 + 3 + 4 + 5 = 14.
        decode_out, next_state = _single_step_decode_ref(
            torch.tensor([5.0]), conv_states[2], weight, bias, activation=None
        )
        torch.testing.assert_close(decode_out, torch.tensor([14.0]))
        torch.testing.assert_close(next_state[0], torch.tensor([3.0, 4.0, 5.0]))

    def test_mixed_batch_matches_separate_prefill_and_decode_grid(self):
        """Compare batched prefill + decode against per-request reference (288 cases)."""
        widths = [2, 3, 4]
        flag_patterns = [
            None,
            (False, False),
            (True, False),
            (False, True),
            (True, True),
            (True, False, True),
        ]
        seq_patterns = [
            "short_and_long",
            "exact_and_short",
            "long_and_long",
            "single_and_medium",
        ]
        activations = [None, "silu"]
        dtypes = [torch.float32, torch.bfloat16]

        for width, has_init_flags, seq_pattern, activation, dtype in itertools.product(
            widths, flag_patterns, seq_patterns, activations, dtypes
        ):
            with self.subTest(
                width=width,
                has_init_flags=has_init_flags,
                seq_pattern=seq_pattern,
                activation=activation,
                dtype=dtype,
            ):
                gen = torch.Generator().manual_seed(17)
                dim = 8
                batch = 2 if has_init_flags is None else len(has_init_flags)
                lengths = {
                    "short_and_long": [1, width + 3, 2],
                    "exact_and_short": [width - 1, 1, width],
                    "long_and_long": [width + 2, width + 5, width + 1],
                    "single_and_medium": [1, width, width - 1],
                }[seq_pattern][:batch]

                max_t = max(lengths)
                x_pad = torch.zeros((batch, dim, max_t), dtype=dtype)
                for idx, length in enumerate(lengths):
                    x_pad[idx, :, :length] = torch.randn(
                        (dim, length), generator=gen, dtype=torch.float32
                    ).to(dtype)

                weight = torch.randn(
                    (dim, width), generator=gen, dtype=torch.float32
                ).to(dtype)
                bias = torch.randn((dim,), generator=gen, dtype=torch.float32).to(dtype)

                num_slots = batch + 3
                conv_states_init = torch.randn(
                    (num_slots, dim, width - 1), generator=gen, dtype=torch.float32
                ).to(dtype)
                cache_indices = torch.tensor(
                    [num_slots - 1 - i for i in range(batch)], dtype=torch.long
                )
                query_start_loc = torch.tensor(
                    [0] + [sum(lengths[: i + 1]) for i in range(batch)],
                    dtype=torch.long,
                )
                has_initial_state = (
                    None
                    if has_init_flags is None
                    else torch.tensor(has_init_flags, dtype=torch.bool)
                )

                conv_states_actual = conv_states_init.clone()
                x_pad_out, initial_states, seqlens, _ = prepare_data(
                    x_pad,
                    weight,
                    query_start_loc,
                    cache_indices,
                    has_initial_state,
                    conv_states_actual,
                )
                out_actual, final_states = causal_conv1d_fn_native(
                    x_pad_out,
                    weight,
                    bias,
                    seqlens=seqlens,
                    has_initial_state=has_initial_state,
                    initial_states=initial_states,
                    return_final_states=True,
                    activation=activation,
                )
                conv_states_actual.index_copy_(0, cache_indices, final_states)

                out_ref, states_ref = _reference_prefill_per_request(
                    x_pad=x_pad,
                    weight=weight,
                    bias=bias,
                    seqlens=seqlens,
                    cache_indices=cache_indices,
                    has_initial_state=has_initial_state,
                    conv_states=conv_states_init,
                    activation=activation,
                )

                atol = 1e-4 if dtype == torch.float32 else 2e-2
                rtol = 1e-4 if dtype == torch.float32 else 2e-2
                for idx, length in enumerate(lengths):
                    torch.testing.assert_close(
                        out_actual[idx, :, :length],
                        out_ref[idx, :, :length],
                        atol=atol,
                        rtol=rtol,
                    )
                torch.testing.assert_close(
                    conv_states_actual, states_ref, atol=atol, rtol=rtol
                )

                next_tokens = torch.randn(
                    (batch, dim), generator=gen, dtype=torch.float32
                ).to(dtype)
                for idx in range(batch):
                    slot = int(cache_indices[idx].item())
                    dec_actual, dec_state_actual = _single_step_decode_ref(
                        next_tokens[idx],
                        conv_states_actual[slot],
                        weight,
                        bias,
                        activation,
                    )
                    dec_ref, dec_state_ref = _single_step_decode_ref(
                        next_tokens[idx], states_ref[slot], weight, bias, activation
                    )
                    torch.testing.assert_close(
                        dec_actual, dec_ref, atol=atol, rtol=rtol
                    )
                    torch.testing.assert_close(
                        dec_state_actual, dec_state_ref, atol=atol, rtol=rtol
                    )

    def test_varlen_causal_conv1d_fn_npu(self):
        """End-to-end varlen mixed-batch check when running on Ascend NPU."""
        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            self.skipTest("Ascend NPU is not available")

        device = torch.device("npu")
        width, dim = 4, 8
        weight = torch.ones((dim, width), dtype=torch.float32, device=device)
        conv_states = torch.zeros(
            (4, dim, width - 1), dtype=torch.float32, device=device
        )
        conv_states[0] = torch.tensor([10.0, 20.0, 30.0], device=device)
        conv_states[2] = torch.tensor([99.0, 99.0, 99.0], device=device)

        x = (
            torch.tensor(
                [[40.0, 50.0, 1.0, 2.0, 3.0, 4.0]], dtype=torch.float32, device=device
            )
            .expand(dim, -1)
            .contiguous()
        )
        query_start_loc = torch.tensor([0, 2, 6], dtype=torch.int32, device=device)
        cache_indices = torch.tensor([0, 2], dtype=torch.int32, device=device)
        has_initial_state = torch.tensor([True, False], dtype=torch.bool, device=device)

        out = causal_conv1d_fn(
            x=x,
            weight=weight,
            bias=None,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            conv_states=conv_states,
            activation=None,
        )
        expected_out = torch.tensor(
            [[100.0, 140.0, 1.0, 3.0, 6.0, 10.0]], device=device
        ).expand(dim, -1)
        torch.testing.assert_close(out, expected_out)
        torch.testing.assert_close(
            conv_states[2],
            torch.tensor([2.0, 3.0, 4.0], device=device).expand(dim, -1),
        )


if __name__ == "__main__":
    unittest.main()
