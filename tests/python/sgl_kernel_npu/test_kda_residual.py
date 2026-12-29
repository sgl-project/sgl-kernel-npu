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
    phase = any(os.getenv(f"KDA_{key}_R4") == "1" for key in ("PHASE", "LANE", "NARROW", "PACKED"))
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
            if bits == 4 and phase:
                tol *= 2
            torch.testing.assert_close(decode(kw, bits), ref_args["state"].cpu(), atol=1e-6, rtol=tol)
            if bits == 4 and phase:
                # The phase can choose either adjacent grid point. One threshold
                # must explain every K row and both V halves of each lane.
                raw = ref_args["state"].cpu().view(torch.int32)
                actual = decode(kw, bits).view(torch.int32)
                floor = raw & ~0xfff
                assert torch.all((actual == floor) | (actual == floor + 4096))
                rem = raw & 0xfff
                def lanes(t):
                    return t.view(*t.shape[:2], 2, 64, 128).transpose(2, 3).flatten(-2)
                up = lanes(torch.where(actual != floor, 4096 - rem, 0)).amax(-1)
                down = lanes(torch.where(actual == floor, 4095 - rem, 4095)).amin(-1)
                assert torch.all(up <= down)
                if os.getenv("KDA_NARROW_R4") == "1":
                    assert torch.all((up <= 3071) & (down >= 1024))
                expected_main = (actual + 0x8000) & ~0xffff
                torch.testing.assert_close(kw["state"].cpu().float().view(torch.int32),
                                           expected_main, atol=0, rtol=0)
            elif bits == 4:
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


@pytest.mark.parametrize("dtype", (torch.int32, torch.int64))
def test_r4_bank_reuse(dtype):
    # >5 waves on 64 AIVs. A single request fits entirely in one wave.
    batch, heads = 7, 49
    _, kw = case(batch, heads, 1, True, True, -5.)
    kw["indices"] = kw["indices"].to(dtype)
    kw["residual"] = torch.zeros(batch + 2, heads, 8192, device="npu", dtype=torch.uint8)
    keys = ("conv_state", "state", "residual")
    baseline = {k: kw[k].clone() for k in keys}
    ref = {k: v.clone() for k, v in baseline.items()}
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        fused_kda(**kw)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            out = fused_kda(**kw)
        for k in keys:
            kw[k].copy_(baseline[k])
        for step in range(5):
            ids = torch.arange(batch, dtype=dtype).roll(step)
            ids[step] = -1
            kw["indices"].copy_(ids)
            kw["qkv"].neg_()
            graph.replay()
            singles = []
            for i in range(batch):
                args = dict(kw, **ref)
                for k in ("indices", "qkv", "a", "beta", "z"):
                    args[k] = kw[k][i:i + 1]
                singles.append(fused_kda(**args))
            stream.synchronize()
            torch.testing.assert_close(out.cpu(), torch.cat(singles).cpu(), atol=0, rtol=0)
            for k in keys:
                torch.testing.assert_close(kw[k].cpu(), ref[k].cpu(), atol=0, rtol=0)


@pytest.mark.skipif(os.getenv("KDA_PACKED_R4") != "1", reason="requires per-slot R4 flags")
@pytest.mark.parametrize("batch", [1, 3])
def test_slot_rounding_replay(batch):
    # Exercise both the one-wave predictor and the generic bank path.
    heads = 49
    _, kw = case(batch, heads, 1, True, True, -5.)
    slots = batch + 2
    kw["indices"] = torch.arange(batch, device="npu", dtype=torch.int32) + 1
    kw["residual"] = torch.zeros(slots, heads, 8192, device="npu", dtype=torch.uint8)
    flags = torch.zeros(slots, dtype=torch.int32, device="npu")
    for bad in [flags[:-1], flags.long(), flags.cpu()]:
        with pytest.raises(RuntimeError):
            fused_kda(**kw, narrow=bad)
    with pytest.raises(RuntimeError):
        fused_kda(**dict(kw, residual=None), narrow=flags)
    keys = ("conv_state", "state", "residual")
    start = {k: kw[k].clone() for k in keys}
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        def reset():
            for k in keys:
                kw[k].copy_(start[k])

        fused_kda(**kw)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            out = fused_kda(**kw, narrow=flags)
        reset()
        ref = fused_kda(**kw)
        full = {k: kw[k].clone() for k in keys}
        reset()
        fused_kda(**kw, narrow=torch.ones_like(flags))
        quiet = {k: kw[k].clone() for k in keys}
        stream.synchronize()
        assert not torch.equal(full["residual"].cpu(), quiet["residual"].cpu())
        for step in (0, 1, 0):
            reset()
            selected = (torch.arange(slots, dtype=torch.int32) + step) % 2
            flags.copy_(selected)
            graph.replay()
            stream.synchronize()
            torch.testing.assert_close(out.cpu(), ref.cpu(), atol=0, rtol=0)
            for k in keys:
                mask = selected.bool().view(slots, *([1] * (kw[k].ndim - 1)))
                expected = torch.where(mask, quiet[k].cpu(), full[k].cpu())
                torch.testing.assert_close(kw[k].cpu(), expected, atol=0, rtol=0)
