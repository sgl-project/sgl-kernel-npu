#!/usr/bin/env python3
"""Compile and run a minimal TileLang vector-add kernel on Ascend."""

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401  # Registers the NPU device with PyTorch.

NUM_BLOCKS = 64
TILE = 8192
NUM_THREADS = 2048
N = NUM_BLOCKS * TILE


@T.prim_func
def add(
    A: T.Tensor((N,), "float32"),
    B: T.Tensor((N,), "float32"),
    C: T.Tensor((N,), "float32"),
):
    with T.Kernel(NUM_BLOCKS) as bx:
        a = T.alloc_shared((TILE,), "float32")
        b = T.alloc_shared((TILE,), "float32")
        c = T.alloc_shared((TILE,), "float32")
        begin = bx * TILE
        T.copy(A[begin : begin + TILE], a)
        T.copy(B[begin : begin + TILE], b)
        with T.SimtVF(threads=NUM_THREADS):
            for i in T.Parallel(TILE):
                c[i] = a[i] + b[i]
        T.copy(c, C[begin : begin + TILE])


def main() -> None:
    kernel = tilelang.compile(add, out_idx=-1, target="ascend")
    a = torch.randn(N, dtype=torch.float32, device="npu")
    b = torch.randn(N, dtype=torch.float32, device="npu")
    torch.testing.assert_close(kernel(a, b), a + b)
    print(f"TileLang add-kernel smoke test passed (N={N}, float32)")


if __name__ == "__main__":
    main()
