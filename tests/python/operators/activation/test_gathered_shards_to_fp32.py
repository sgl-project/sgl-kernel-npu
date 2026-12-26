import unittest

import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.activation import gathered_shards_to_fp32


class TestGatheredShardsToFp32Operator(unittest.TestCase):
    def test_triton_matches_torch_native(self):
        device = torch.device("npu:0")
        for dtype in (torch.bfloat16, torch.float16):
            for world in (2, 4, 8):
                for num_tokens, num_rows, vocab_size in (
                    (0, 0, 32),
                    (1, 1, 30),
                    (7, 5, 30),
                    (16, 16, 4096),
                    (32, 24, 129280),
                ):
                    shard_width = (vocab_size + world - 1) // world
                    gathered = torch.randn(
                        (world, num_tokens, shard_width), dtype=dtype, device=device
                    )
                    out_auto = torch.empty(
                        (num_rows, vocab_size), dtype=torch.float32, device=device
                    )
                    out_ref = torch.empty_like(out_auto)

                    got = gathered_shards_to_fp32(gathered, out_auto)
                    ref = gathered_shards_to_fp32(
                        gathered, out_ref, impl="torch_native"
                    )
                    self.assertIs(got, out_auto)
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_invalid_inputs_raise_value_error(self):
        device = torch.device("npu:0")
        gathered = torch.randn((2, 4, 8), dtype=torch.bfloat16, device=device)
        with self.assertRaises(ValueError):
            gathered_shards_to_fp32(
                gathered, torch.empty((4, 16), dtype=torch.bfloat16, device=device)
            )
        with self.assertRaises(ValueError):
            gathered_shards_to_fp32(
                gathered, torch.empty((5, 16), dtype=torch.float32, device=device)
            )
        with self.assertRaises(ValueError):
            gathered_shards_to_fp32(
                gathered, torch.empty((4, 17), dtype=torch.float32, device=device)
            )


if __name__ == "__main__":
    unittest.main()
