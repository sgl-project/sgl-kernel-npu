"""Run directly on one NPU, or with torchrun (one process per NPU)."""

import datetime
import os
import time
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
                started = time.perf_counter()
                torch_memory_saver.pause(tag)
                elapsed_ms = (time.perf_counter() - started) * 1000
                idle = stream.query()
                torch_memory_saver.resume(tag)
            print(
                f"rank={os.environ.get('RANK', '0')} tag={tag!r} "
                f"pause_ms={elapsed_ms:.3f} idle={idle}",
                flush=True,
            )
            self.assertTrue(idle, "pause returned with device work still pending")
        finally:
            torch.npu.synchronize()

    def test_current_stream(self):
        for tag in ("pause_idle", None):
            with self.subTest(tag=tag):
                self._assert_pause_drains(torch.npu.current_stream(), tag)

    def test_side_stream(self):
        for tag in ("pause_idle", None):
            with self.subTest(tag=tag):
                self._assert_pause_drains(torch.npu.Stream(), tag)

    def test_cpu_backup_round_trip(self):
        with torch_memory_saver.region("pause_backup", enable_cpu_backup=True):
            value = torch.arange(262144, device="npu", dtype=torch.float32)
        expected = value.cpu()
        address = value.data_ptr()
        for _ in range(3):
            torch.npu.synchronize()
            torch_memory_saver.pause("pause_backup")
            torch_memory_saver.resume("pause_backup")
            self.assertEqual(value.data_ptr(), address)
            self.assertTrue(torch.equal(value.cpu(), expected))

    def test_collective_pause_resume(self):
        if not self.distributed:
            self.skipTest("run with torchrun to exercise HCCL")
        rank = dist.get_rank()
        world = dist.get_world_size()
        payload = torch.empty((1024,), device="npu", dtype=torch.float32)
        for _ in range(3):
            payload.fill_(rank + 1)
            torch.npu.synchronize()
            dist.barrier()
            # The collective buffer stays outside the pauseable region. This is
            # a safe lifecycle check, not a detector of HCCL's private streams.
            work = dist.all_reduce(payload, async_op=True)
            with torch_memory_saver.region("pause_collective"):
                torch_memory_saver.pause("pause_collective")
                torch_memory_saver.resume("pause_collective")
            work.wait()
            torch.npu.synchronize()
            self.assertTrue(torch.all(payload == world * (world + 1) / 2).item())


if __name__ == "__main__":
    unittest.main(verbosity=2)
