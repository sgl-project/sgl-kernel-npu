"""All-layer commit and convolution rollback after dense KDA verification."""

import pytest
import torch

from sgl_kernel_npu.operators.attention.kda import commit_kda, fused_kda
from test_fused_kda import case, check

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops.cce, "kda_commit"), reason="requires arch35 cce_fused_kda"
)


def expected(hist, state, scratch, dst, src, last):
    steps = scratch.shape[2]
    for d, s, t in zip(dst.tolist(), src.tolist(), last.tolist()):
        if not (0 <= d < state.shape[1] and 0 <= s < scratch.shape[1] and 0 <= t < steps):
            continue
        state[:, d].copy_(scratch[:, s, t])
        shift = steps - 1 - t
        if shift:
            hist[:, d, shift:].copy_(hist[:, d, :-shift].clone())


@pytest.mark.parametrize("bf16", [True, False])
@pytest.mark.parametrize("kv", [True, False])
@pytest.mark.parametrize("steps", [1, 4, 8])
def test_commit_replay(bf16, kv, steps):
    torch.manual_seed(51)
    layers, pool, heads = 2, 7, 12
    dtype = torch.bfloat16 if bf16 else torch.float32
    # Larger backing pools exercise independent layer strides.
    state = torch.randn(layers, pool + 1, heads, 128, 128, dtype=dtype)
    scratch = torch.randn(layers, pool, steps, heads, 128, 128, dtype=dtype)
    hist = torch.randn(layers, pool + 2, steps + 2, heads * 384).bfloat16()
    if kv:
        state, scratch = state.transpose(-1, -2), scratch.transpose(-1, -2)
    dst = torch.tensor([2, 0, 3, 5, -1, pool], dtype=torch.int32)
    src = torch.tensor([4, 2, 1, 0, 3, 5], dtype=torch.int32)
    last = torch.tensor([0, steps - 1, -1, steps // 2, 0, 0], dtype=torch.int32)
    h, k, snap, di, si, ti = [t.npu() for t in (hist, state, scratch, dst, src, last)]
    # Host to NPU transfers may materialize a contiguous copy.
    if kv:
        k = state.transpose(-1, -2).npu().transpose(-1, -2)
        snap = scratch.transpose(-1, -2).npu().transpose(-1, -2)

    def run():
        commit_kda(h[:, :pool], k[:, :pool], snap, di, si, ti)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            run()
        h.copy_(hist)
        k.copy_(state)
        for _ in range(3):
            last = last.roll(1)
            ti.copy_(last)
            graph.replay()
            stream.synchronize()
            expected(hist[:, :pool], state[:, :pool], scratch, dst, src, last)
            torch.testing.assert_close(h.cpu(), hist, rtol=0, atol=0)
            torch.testing.assert_close(k.cpu(), state, rtol=0, atol=0)
        torch.testing.assert_close(snap.cpu(), scratch, rtol=0, atol=0)


@pytest.mark.parametrize("bf16", [True, False])
def test_verify_then_commit(bf16):
    kw, dev = case(4, 16, 4, bf16, True, -5.0)
    dev["snapshots"] = dev["snapshots"].transpose(-1, -2)
    check(kw, dev, fused_kda(**dev))
    last = torch.tensor([0, -1, 2, -1], dtype=torch.int32)
    arrays = ("conv_state", "state", "snapshots")
    hist, state, scratch = (dev[k].cpu().unsqueeze(0) for k in arrays)
    expected(hist, state, scratch, kw["indices"], kw["dest"], last)
    commit_kda(*(dev[k].unsqueeze(0) for k in arrays),
               dev["indices"].int(), dev["dest"], last.npu())
    torch.testing.assert_close(dev["conv_state"].cpu(), hist[0], rtol=0, atol=0)
    torch.testing.assert_close(dev["state"].cpu(), state[0], rtol=0, atol=0)


def test_commit_bad_layout():
    _, dev = case(2, 16, 4, True, True, -5.0)
    with pytest.raises(RuntimeError, match="matching KV"):
        commit_kda(*(dev[k].unsqueeze(0) for k in ("conv_state", "state", "snapshots")),
                   dev["indices"].int(), dev["dest"], dev["accepted"])
