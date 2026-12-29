"""DeepSeek mHC post. Distinct DRAM-sized graph inputs and hot decode shapes."""

import statistics

import torch
import torch_npu
from bench_kda_verify import measure
from sgl_kernel_npu.operators.hyper_conn import mhc_post_dpskv4


def run(t, d, stream, streaming):
    # Count each logical tensor once, irrespective of how many AIVs load it.
    nbytes = t * (18 * d + 80)
    count = max(4, (384 * 1024**2 + nbytes - 1) // nbytes) if streaming else 32
    slots = count if streaming else 1

    def bf(*dims):
        return torch.randn(*dims, device="npu", dtype=torch.bfloat16)

    x = bf(slots, t, d)
    r = bf(slots, t, 4, d)
    post = torch.randn(slots, t, 4, device="npu").sigmoid() * 2
    comb = torch.randn(slots, t, 4, 4, device="npu").softmax(-1)

    def invoke(i, cce):
        j = i % slots
        if cce:
            return mhc_post_dpskv4(x[j], r[j], post[j], comb[j], impl="cce")
        return torch_npu.npu_mhc_post(r[j], comb[j], x[j], post[j])

    graphs, outputs = [], []
    for cce in [False, True]:
        for _ in range(3):
            invoke(0, cce)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            # Retain each output to prevent allocator reuse in streaming mode.
            result = [invoke(i, cce) for i in range(count)]
        graph.replay()
        stream.synchronize()
        graphs.append(graph)
        outputs.append(result)
    for i in (0, count - 1):
        torch.testing.assert_close(outputs[0][i].cpu(), outputs[1][i].cpu(), atol=1e-3, rtol=8e-3)
    samples = [[], []]
    for i in range(17):
        for j in (i % 2, 1 - i % 2):
            us = measure(graphs[j], count)
            if i >= 2:
                samples[j].append(us)
    base, cce = map(statistics.median, samples)
    bw = nbytes / (cce * 1e6)
    print(f"{t},{d},{slots},{base:.3f},{cce:.3f},{base/cce:.3f},{bw:.3f}", flush=True)


if __name__ == "__main__":
    torch.manual_seed(588)
    print("tokens,D,input_slots,native_us,cce_us,speedup,logical_TB_s", flush=True)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for d in (4096, 5120, 7168):
            for t in (1, 16, 64, 128, 512, 2048):
                run(t, d, stream, t >= 512)
