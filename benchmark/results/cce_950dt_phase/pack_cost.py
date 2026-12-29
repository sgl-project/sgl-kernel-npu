"""Device-only cost of the excluded short-sequence weight prepack."""
import csv
import sys

import torch
import torch_npu  # noqa: F401

from bench_kda_verify import measure
from bench_mhc_post import capture


def pack(weight, n):
    return weight.view(2, 512 // n, n, 320, 16).permute(1, 3, 0, 2, 4).contiguous()


def main():
    torch.manual_seed(624)
    stream = torch.npu.Stream()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("S", "round", "bytes", "pack_us"))
    with torch.npu.stream(stream):
        for length in (128, 256):
            n = length // 4
            w = torch.randn(1024, 5120, dtype=torch.bfloat16, device="npu") * 0.01
            graph, result = capture(lambda: pack(w, n), stream, 4)
            w.neg_()
            graph.replay()
            stream.synchronize()
            torch.testing.assert_close(result.cpu(), pack(w.cpu(), n), rtol=0, atol=0)
            for i in range(17):
                us = measure(graph, 4)
                if i >= 2:
                    writer.writerow((length, i - 2, result.numel() * result.element_size(), us))


if __name__ == "__main__":
    main()
