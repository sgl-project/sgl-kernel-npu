import unittest

import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.activation.gathered_shards_cast import gathered_shards_to_fp32


class TestGatheredShardsCast(unittest.TestCase):
    def test_parity_aligned_and_cropped(self):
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
                    out = torch.empty(
                        (num_rows, vocab_size), dtype=torch.float32, device=device
                    )
                    actual = gathered_shards_to_fp32(gathered, out)
                    self.assertIs(actual, out)
                    expected = (
                        gathered[:, :num_rows]
                        .permute(1, 0, 2)
                        .reshape(num_rows, world * shard_width)[:, :vocab_size]
                        .float()
                    )
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
