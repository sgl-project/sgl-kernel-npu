# SPDX-License-Identifier: Apache-2.0
"""Decode, multi-token verification, padding and replay for the paged indexer."""

import pytest
import torch

from tests.python.utils.common import get_test_impls, make_executor
from tests.python.utils.performance import check_performance


@pytest.fixture(autouse=True)
def require_arch35():
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("requires Ascend 950")


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("batch,verify", [(1, 1), (8, 4), (33, 2), (256, 4)])
def test_prepare_paged_mqa_rows(batch, verify, ratio):
    from sgl_kernel_npu.operators.indexer import prepare_paged_mqa_rows

    final = torch.arange(101, 101 + batch, dtype=torch.int64, device="npu")
    cu = torch.arange(batch + 1, dtype=torch.int32, device="npu") * verify
    pages = torch.arange(batch * 514, dtype=torch.int32, device="npu").view(batch, -1)[
        :, ::2
    ]
    args = final, cu, pages, batch * verify + 2, ratio
    impl, _ = get_test_impls()
    actual = prepare_paged_mqa_rows(*args, impl=impl)
    expected = prepare_paged_mqa_rows(*args, impl="torch_native")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[0][-2:].tolist() == [[0], [0]]
    assert actual[1][-2:].tolist() == [batch, batch]
    if batch == 8:
        check_performance(
            make_executor(prepare_paged_mqa_rows, args, accuracy_checked=True),
            enable_perf=True,
        )


@pytest.mark.parametrize("block_size", [8, 16])
def test_prepare_and_restore(block_size):
    from sgl_kernel_npu.operators.indexer import (
        prepare_mqa_candidate_blocks,
        restore_mqa_indices,
    )

    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    b = block_size
    candidates = i32([[2, 5, 9, -1], [1, 3, -1, -1], [-1] * 4])[:, :3]
    args = candidates, i32([3, 2, 0]), i32([9 * b + 3, 7 * b, 0]), b
    impl, _ = get_test_impls()
    blocks, compact = prepare_mqa_candidate_blocks(*args, impl=impl)
    reference = prepare_mqa_candidate_blocks(*args, impl="torch_native")
    torch.testing.assert_close((blocks, compact), reference, rtol=0, atol=0)
    assert compact.tolist() == [2 * b + 3, 2 * b, 0]
    data = i32([[0, b + 2, 2 * b + 2, -1, 0], [0, b, 2 * b, 3 * b, 0], [-1] * 5])
    ids = data[:, :4]
    expected = restore_mqa_indices(ids.clone(), blocks, b, impl="torch_native")
    result = restore_mqa_indices(ids, blocks, b, impl=impl)
    assert result.data_ptr() == ids.data_ptr()
    assert ids[0].tolist() == [2 * b, 5 * b + 2, 9 * b + 2, -1]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert data[:, -1].tolist() == [0, 0, -1]


@pytest.mark.extra_checks
def test_paged_mqa_replay_with_empty_requests():
    from sgl_kernel_npu.operators.indexer import prepare_paged_mqa_rows

    final = torch.tensor([8, 12, 6], dtype=torch.int32, device="npu")
    cu = torch.tensor([0, 2, 2, 4], dtype=torch.int32, device="npu")
    pages = torch.arange(12, dtype=torch.int32, device="npu").reshape(3, 4)
    args = final, cu, pages, 5, 2
    prepare_paged_mqa_rows(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = prepare_paged_mqa_rows(*args)
    for prefix in ([0, 2, 2, 4], [0, 0, 2, 2], [0, 0, 0, 0]):
        cu.copy_(torch.tensor(prefix, dtype=torch.int32))
        graph.replay()
        torch.testing.assert_close(
            out, prepare_paged_mqa_rows(*args, impl="torch_native"), rtol=0, atol=0
        )
