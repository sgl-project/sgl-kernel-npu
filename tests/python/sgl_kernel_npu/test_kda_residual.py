"""Checks for the opt-in 950DT KDA_RESIDUAL build."""
import os

import pytest
import torch

from sgl_kernel_npu.operators.attention.kda import fused_kda
from test_fused_kda import case

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops.cce, "fused_kda")
    or "residual" not in str(torch.ops.cce.fused_kda.default._schema),
    reason="requires KDA_RESIDUAL=1",
)


def decode(kw, bits):
    main = kw["state"].cpu().float()
    if not bits:
        return main
    # Each uint16 word stores two or four KV rows at one V coordinate.
    words = kw["residual"].cpu().view(torch.int16).int()
    lanes = 16 // bits
    code = torch.stack([(words >> (i * bits)) & ((1 << bits) - 1) for i in range(lanes)], 2)
    signed = torch.where(code >= (1 << (bits - 1)), code - (1 << bits), code)
    delta = signed.view(*main.shape[:2], lanes, -1, 64).transpose(2, 3)
    delta = delta.reshape_as(main).transpose(-1, -2)
    return (main.view(torch.int32) + (delta << (16 - bits))).view(torch.float32)


@pytest.mark.parametrize("mode", ("r2", "r4", "fp16", "dither"))
def test_trajectory(mode):
    bits = {"r2": 2, "r4": 4}.get(mode, 0)
    _, kw = case(3, 3, 1, True, True, -5.)
    if bits:
        kw["residual"] = torch.zeros(5, 3, 2048 * bits, device="npu", dtype=torch.uint8)
    elif mode == "fp16":
        kw["state"] = kw["state"].half()
    else:
        kw["dither"] = True
    saved = {k: kw[k].clone() for k in ("state", "conv_state", "residual") if k in kw}
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        fused_kda(**kw)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            out = fused_kda(**kw)
        for key in saved:
            kw[key].copy_(saved[key])
        for step in range(5):
            kw["qkv"].neg_()
            ref_args = {k: v for k, v in kw.items() if k not in ("residual", "dither")}
            ref_args["conv_state"] = kw["conv_state"].clone()
            ref_args["state"] = decode(kw, bits).transpose(-1, -2).contiguous().npu().transpose(-1, -2)
            ref = fused_kda(**ref_args)
            graph.replay()
            stream.synchronize()
            torch.testing.assert_close(out.cpu(), ref.cpu(), atol=0.008, rtol=0.015)
            torch.testing.assert_close(kw["conv_state"].cpu(), ref_args["conv_state"].cpu(), atol=0, rtol=0)
            # Compare every recovered value to the exact input of the writeback.
            tol = 0.008 if mode == "dither" else (0.0005 if mode == "fp16" else 2.0 ** (-8 - bits))
            torch.testing.assert_close(decode(kw, bits), ref_args["state"].cpu(), atol=1e-6, rtol=tol)
            if bits == 4:
                # Check all bits, including ties and carries into the BF16 base.
                raw = ref_args["state"].cpu().view(torch.int32)
                bias = 0x800 if os.getenv("KDA_FAST_R4") == "1" else 0x7ff + ((raw >> 12) & 1)
                exact = (raw + bias) & ~0xfff
                torch.testing.assert_close(decode(kw, bits).view(torch.int32), exact, atol=0, rtol=0)
                expected_main = (exact + 0x8000) & ~0xffff
                torch.testing.assert_close(kw["state"].cpu().float().view(torch.int32),
                                           expected_main, atol=0, rtol=0)
            for key, initial in saved.items():
                torch.testing.assert_close(kw[key].cpu()[[0, 1, 4]], initial.cpu()[[0, 1, 4]], atol=0, rtol=0)


@pytest.mark.parametrize("bad", ("shape", "layout", "dtype", "verify", "both"))
def test_invalid(bad):
    _, kw = case(1, 1, 2 if bad == "verify" else 1, bad != "dtype", bad != "layout", -5.)
    kw["residual"] = torch.zeros(3, 1, 4095 if bad == "shape" else 4096, device="npu", dtype=torch.uint8)
    with pytest.raises(RuntimeError):
        fused_kda(**kw, dither=bad == "both")
