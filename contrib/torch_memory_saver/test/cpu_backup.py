import logging
import sys

import torch
from torch_memory_saver import torch_memory_saver


def run(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)

    print("Allocate tensor_with_backup")
    with torch_memory_saver.region(enable_cpu_backup=True):
        # Check the chunk boundary and tail even if host pinning fails.
        boundary = 64 * 1024 * 1024
        tensor_with_backup = torch.full(
            (boundary + 17,), 10, dtype=torch.uint8, device="npu"
        )
        tensor_with_backup[boundary - 1] = 11
        tensor_with_backup[boundary] = 12
        tensor_with_backup[-1] = 13

    print("Allocate tensor_without_backup")
    with torch_memory_saver.region(enable_cpu_backup=False):
        tensor_without_backup = torch.full(
            (20_000_000,), 20, dtype=torch.uint8, device="npu"
        )

    print(f"{tensor_with_backup[:3]=} {tensor_without_backup[:3]=}")
    assert tensor_with_backup[:3].tolist() == [10, 10, 10]
    assert tensor_without_backup[:3].tolist() == [20, 20, 20]

    torch.npu.synchronize()
    torch_memory_saver.pause()
    torch_memory_saver.pause()

    # occupy some space
    tensor_unrelated = torch.full((20_000_000,), 30, dtype=torch.uint8, device="npu")

    torch_memory_saver.resume()
    torch_memory_saver.resume()
    assert tensor_with_backup[boundary - 1 : boundary + 1].tolist() == [11, 12]
    assert tensor_with_backup[-1].item() == 13

    print(f"{tensor_with_backup[:3]=} {tensor_without_backup[:3]=}")
    assert tensor_with_backup[:3].tolist() == [10, 10, 10]
    # Restored allocations without backups have unspecified contents.
    tensor_without_backup.fill_(25)
    assert tensor_without_backup[:3].tolist() == [25, 25, 25]
    assert tensor_unrelated[:3].tolist() == [30, 30, 30]

    tensor_with_backup[-1] = 14
    torch.npu.synchronize()
    torch_memory_saver.pause()
    torch_memory_saver.resume()
    assert tensor_with_backup[-1].item() == 14


if __name__ == "__main__":
    run(hook_mode=sys.argv[1])
