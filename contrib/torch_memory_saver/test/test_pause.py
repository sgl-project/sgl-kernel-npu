"""Run directly on one NPU, or with torchrun (one process per NPU)."""

import datetime
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from torch_memory_saver import torch_memory_saver
from torch_memory_saver.entrypoint import _TorchMemorySaverImpl


class TestPauseOrdering(unittest.TestCase):
    def test_synchronize_precedes_unmap(self):
        for tag in ("weights", None):
            with self.subTest(tag=tag):
                events = []
                saver = _TorchMemorySaverImpl.__new__(_TorchMemorySaverImpl)
                saver._binary_wrapper = SimpleNamespace(
                    cdll=SimpleNamespace(
                        tms_pause=lambda value: events.append(("pause", value))
                    )
                )
                with patch.object(
                    torch.npu,
                    "synchronize",
                    side_effect=lambda: events.append(("synchronize", None)),
                ):
                    saver.pause(tag)
                self.assertEqual(
                    events,
                    [("synchronize", None), ("pause", tag.encode() if tag else None)],
                )


@unittest.skipUnless(torch.npu.is_available(), "requires an Ascend NPU")
class TestPauseDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        torch_memory_saver.hook_mode = "torch"
        cls.distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
        if cls.distributed:
            dist.init_process_group("hccl", timeout=datetime.timedelta(seconds=180))
        # Initialize the allocator before queuing the workload under test.
        with torch_memory_saver.region("pause_initialize"):
            pass

    @classmethod
    def tearDownClass(cls):
        torch.npu.synchronize()
        if cls.distributed:
            dist.destroy_process_group()

    def _assert_pause_drains(self, stream, tag):
        left = torch.ones((4096, 4096), device="npu", dtype=torch.float16)
        right = torch.ones_like(left)
        output = torch.empty_like(left)
        torch.matmul(left, right, out=output)
        torch.npu.synchronize()
        if self.distributed:
            dist.barrier()
            torch.npu.synchronize()

        try:
            with torch.npu.stream(stream):
                for _ in range(256):
                    torch.matmul(left, right, out=output)
            self.assertFalse(stream.query(), "increase workload: stream already idle")
            if stream != torch.npu.current_stream():
                self.assertTrue(torch.npu.current_stream().query())
            # All tensors and workspaces are allocated outside this empty region.
            # A missing drain must fail an assertion, not fault on unmapped pages.
            with torch_memory_saver.region("pause_idle", enable_cpu_backup=False):
                torch_memory_saver.pause(tag)
                idle = stream.query()
                torch_memory_saver.resume(tag)
            self.assertTrue(idle, "pause returned with device work still pending")
        finally:
            torch.npu.synchronize()

    def test_pause_drains_device(self):
        for side_stream in (False, True):
            stream = torch.npu.Stream() if side_stream else torch.npu.current_stream()
            for tag in ("pause_idle", None):
                with self.subTest(side_stream=side_stream, tag=tag):
                    self._assert_pause_drains(stream, tag)


if __name__ == "__main__":
    unittest.main(verbosity=2)
