"""Exact legacy fixture through the new public interface.

Fixture source: tests/python/sgl_kernel_npu/test_build_tree.py at the PR #976
baseline. parent_list is cat(parents_list[:-1]); selected_index is the sorted
top-7 score indices from that fixture, with no changed scores or dimensions.
The low-level tree operator does not consume token IDs or scores themselves.
Scenario: SGLang speculative/eagle_utils.py::build_tree_kernel_efficient passes
these parent/selection/prefix tensors and five output buffers to the NPU op.
This synthetic fixture checks that protocol with branching and unequal prefixes;
its dimensions are not presented as a captured production request.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance


def generate_test_data(
    device, prefix_lengths=(5, 10), tree_mask_mode=0, batch_repeat=1
):
    """Tile the B=2 branching tree fixture and allocate caller output buffers."""
    base_parent_list = torch.tensor(
        [
            [-1, 0, 1, 2, 3, 4, 8, 9, 10, 20, 24, 21, 28],
            [-1, 0, 1, 2, 3, 4, 5, 6, 7, 24, 28, 20, 21],
        ],
        dtype=torch.int64,
        device=device,
    )
    base_selected_index = torch.tensor(
        [[0, 1, 4, 8, 20, 24, 36], [0, 4, 5, 6, 7, 24, 36]],
        dtype=torch.int64,
        device=device,
    )
    base_verified_seq_len = torch.tensor(
        prefix_lengths, dtype=torch.int64, device=device
    )

    inputs = dict(
        parent_list=base_parent_list.repeat(batch_repeat, 1).contiguous(),
        selected_index=base_selected_index.repeat(batch_repeat, 1).contiguous(),
        verified_seq_len=base_verified_seq_len.repeat(batch_repeat).contiguous(),
        topk=4,
        depth=4,
        draft_token_num=8,
    )

    batch, width = 2 * batch_repeat, 8
    if tree_mask_mode == 0:
        size = sum(prefix_lengths) * batch_repeat * width + batch * width * width
    else:
        size = batch * width * width
    outputs = dict(
        tree_mask=torch.ones(size, dtype=torch.bool, device=device),
        positions=torch.full((batch * width,), -1, dtype=torch.int64, device=device),
        retrive_index=torch.full((batch, width), -1, dtype=torch.int64, device=device),
        retrive_next_token=torch.full(
            (batch, width), -1, dtype=torch.int64, device=device
        ),
        retrive_next_sibling=torch.full(
            (batch, width), -1, dtype=torch.int64, device=device
        ),
    )

    return inputs, outputs


def assert_fixture_expectations(
    outputs, prefix_lengths=(5, 10), tree_mask_mode=0, batch_repeat=1
):
    device = outputs["positions"].device
    batch = 2 * batch_repeat
    base_positions = [
        length + node_depth
        for length, depths in zip(
            prefix_lengths,
            ([0, 1, 1, 2, 2, 3, 3, 4], [0, 1, 2, 2, 2, 2, 3, 4]),
        )
        for node_depth in depths
    ]
    expected = dict(
        positions=torch.tensor(
            base_positions * batch_repeat, dtype=torch.int64, device=device
        ),
        retrive_index=torch.arange(batch * 8, dtype=torch.int64, device=device).view(
            batch, 8
        ),
        retrive_next_token=torch.tensor(
            [[1, 3, 4, 5, 6, 7, -1, -1], [1, 2, -1, 6, -1, -1, 7, -1]] * batch_repeat,
            dtype=torch.int64,
            device=device,
        ),
        retrive_next_sibling=torch.tensor(
            [
                [-1, 2, -1, -1, -1, -1, -1, -1],
                [-1, -1, 3, 4, 5, -1, -1, -1],
            ]
            * batch_repeat,
            dtype=torch.int64,
            device=device,
        ),
    )
    for name, expected_tensor in expected.items():
        assert_accuracy(outputs[name], expected_tensor, path=name)

    # Explicit ancestor sets from the fixture's expected child/sibling lists.
    ancestors = [
        [
            [0],
            [0, 1],
            [0, 2],
            [0, 1, 3],
            [0, 2, 4],
            [0, 1, 3, 5],
            [0, 2, 4, 6],
            [0, 1, 3, 5, 7],
        ],
        [
            [0],
            [0, 1],
            [0, 1, 2],
            [0, 1, 3],
            [0, 1, 4],
            [0, 1, 5],
            [0, 1, 3, 6],
            [0, 1, 3, 6, 7],
        ],
    ]
    golden_pair = torch.zeros((2, 8, 8), dtype=torch.bool, device=device)
    for req_idx, rows in enumerate(ancestors):
        for row, nodes in enumerate(rows):
            golden_pair[req_idx, row, nodes] = True

    if tree_mask_mode == 1:
        actual = outputs["tree_mask"].view(batch_repeat, 2, 8, 8)
        expected_mask = golden_pair.unsqueeze(0).expand(batch_repeat, -1, -1, -1)
        assert_accuracy(actual, expected_mask, path="tree_mask.qlen_only")
        return

    len0, len1 = prefix_lengths
    cols0, cols1 = len0 + 8, len1 + 8
    req0_size, req1_size = 8 * cols0, 8 * cols1
    pairs = outputs["tree_mask"].view(batch_repeat, req0_size + req1_size)
    req0 = pairs[:, :req0_size].view(batch_repeat, 8, cols0)
    req1 = pairs[:, req0_size:].view(batch_repeat, 8, cols1)

    assert_accuracy(
        req0[:, :, -8:],
        golden_pair[0].unsqueeze(0).expand(batch_repeat, -1, -1),
        path="tree_mask.req0.ancestors",
    )
    assert_accuracy(
        req0[:, :, :len0],
        torch.ones_like(req0[:, :, :len0]),
        path="tree_mask.req0.prefix",
    )
    assert_accuracy(
        req1[:, :, -8:],
        golden_pair[1].unsqueeze(0).expand(batch_repeat, -1, -1),
        path="tree_mask.req1.ancestors",
    )
    assert_accuracy(
        req1[:, :, :len1],
        torch.ones_like(req1[:, :, :len1]),
        path="tree_mask.req1.prefix",
    )


def generate_edge_tree_data(device, case_name, tree_mask_mode):
    """Edge trees exercising selected_index bounds and minimal non-empty drafts."""
    if case_name == "last-selected-parent":
        # Node 1's parent (ID 0) sits at the last selected_index slot (k = D - 2),
        # exercising bounded selected_index scanning without cross-batch OOB reads.
        prefix_lengths = (3, 7)
        inputs = dict(
            parent_list=torch.tensor(
                [[-1, 0, 1, 2, 3], [-1, 0, 1, 2, 3]],
                dtype=torch.int64,
                device=device,
            ),
            selected_index=torch.tensor(
                [[4, 0], [4, 0]],
                dtype=torch.int64,
                device=device,
            ),
            verified_seq_len=torch.tensor(
                prefix_lengths, dtype=torch.int64, device=device
            ),
            topk=4,
            depth=2,
            draft_token_num=3,
        )
    elif case_name == "draft-two-minimal":
        # Minimal non-empty draft tree (root + 1 child, selected_stride = 1).
        prefix_lengths = (4, 0)
        inputs = dict(
            parent_list=torch.tensor(
                [[-1, 0, 1, 2, 3], [-1, 0, 1, 2, 3]],
                dtype=torch.int64,
                device=device,
            ),
            selected_index=torch.tensor(
                [[0], [1]],
                dtype=torch.int64,
                device=device,
            ),
            verified_seq_len=torch.tensor(
                prefix_lengths, dtype=torch.int64, device=device
            ),
            topk=4,
            depth=2,
            draft_token_num=2,
        )
    elif case_name == "depth-one-draft-two":
        # Depth=1 tree with documented [B, 1] parent_list where every selected node
        # attaches directly to the root without dereferencing parent_list.
        prefix_lengths = (2, 5)
        inputs = dict(
            parent_list=torch.tensor(
                [[-1], [-1]],
                dtype=torch.int64,
                device=device,
            ),
            selected_index=torch.tensor(
                [[0], [3]],
                dtype=torch.int64,
                device=device,
            ),
            verified_seq_len=torch.tensor(
                prefix_lengths, dtype=torch.int64, device=device
            ),
            topk=4,
            depth=1,
            draft_token_num=2,
        )
    else:
        raise ValueError(f"Unknown edge tree case: {case_name}")

    batch = 2
    width = inputs["draft_token_num"]
    if tree_mask_mode == 0:
        size = sum(prefix_lengths) * width + batch * width * width
    else:
        size = batch * width * width
    outputs = dict(
        tree_mask=torch.ones(size, dtype=torch.bool, device=device),
        positions=torch.full((batch * width,), -1, dtype=torch.int64, device=device),
        retrive_index=torch.full((batch, width), -1, dtype=torch.int64, device=device),
        retrive_next_token=torch.full(
            (batch, width), -1, dtype=torch.int64, device=device
        ),
        retrive_next_sibling=torch.full(
            (batch, width), -1, dtype=torch.int64, device=device
        ),
    )
    return inputs, outputs


@pytest.mark.parametrize(
    ("prefix_lengths", "tree_mask_mode", "batch_repeat"),
    [
        # Baseline FULL_MASK branching fixture (perf-monitored).
        pytest.param((5, 10), 0, 1, id="full-mask-b2-topk4-depth4-draft8-prefix5-10"),
        # Baseline QLEN_ONLY branching fixture (perf-monitored); catches bs=0 row
        # overwrite and bs=1 shifted row address.
        pytest.param((5, 10), 1, 1, id="qlen-only-b2-topk4-depth4-draft8"),
        # QLEN_ONLY with B=16 > D=8; catches the legacy GM OOB write when bs >= D.
        pytest.param((5, 10), 1, 8, id="qlen-only-b16-gt-draft8-oob-guard"),
        # QLEN_ONLY with B=96 > 64 AIV cores; forces multi-core split and
        # bs_per_core >= 2 UB reuse across both tid and bid (S_MTE3 / MTE3_S).
        pytest.param((5, 10), 1, 48, id="qlen-only-b96-multicore-multi-bid"),
        # FULL_MASK with mask_size = 65664 > 65535; catches uint16_t truncation.
        pytest.param((4096, 4096), 0, 1, id="full-mask-b2-mask-gt-uint16"),
        pytest.param(
            (0, 0),
            0,
            1,
            marks=pytest.mark.extra_checks,
            id="full-mask-b2-topk4-depth4-draft8-prefix0-0",
        ),
        pytest.param(
            (5, 10),
            0,
            48,
            marks=pytest.mark.extra_checks,
            id="full-mask-b96-multicore-multi-bid",
        ),
    ],
)
def test_build_tree(prefix_lengths, tree_mask_mode, batch_repeat):
    from sgl_kernel_npu.operators.speculative import build_tree

    impl, impl_ref = get_test_impls()
    skip_accuracy = bool(get_skip_acc_check())
    if skip_accuracy:
        require_test_impl(build_tree, impl)
    else:
        require_distinct_impls(build_tree, impl, impl_ref)
        results = []
        for backend in (impl_ref, impl):
            inputs, outputs = generate_test_data(
                "npu", prefix_lengths, tree_mask_mode, batch_repeat
            )
            identities = {
                name: (id(value), value.data_ptr()) for name, value in outputs.items()
            }
            snapshots = {
                name: value.clone()
                for name, value in inputs.items()
                if isinstance(value, torch.Tensor)
            }
            result = build_tree(
                **inputs, **outputs, tree_mask_mode=tree_mask_mode, impl=backend
            )
            assert result is None
            for name, value in outputs.items():
                assert (id(value), value.data_ptr()) == identities[name], name
            for name, value in snapshots.items():
                assert_accuracy(inputs[name], value, path=f"unchanged_input.{name}")
            assert_fixture_expectations(
                outputs, prefix_lengths, tree_mask_mode, batch_repeat
            )
            results.append(outputs)
        assert_accuracy(results[1], results[0])

    # Both FULL_MASK (preserving prefix columns) and QLEN_ONLY overwrite the same
    # tree area deterministically on repeated benchmark calls.
    inputs, outputs = generate_test_data(
        "npu", prefix_lengths, tree_mask_mode, batch_repeat
    )
    executor = make_executor(
        build_tree,
        kwargs={**inputs, **outputs, "tree_mask_mode": tree_mask_mode},
        impl=impl,
        impl_ref=impl_ref,
        accuracy_checked=not skip_accuracy,
    )
    check_performance(
        executor, enable_perf=prefix_lengths == (5, 10) and batch_repeat == 1
    )


@pytest.mark.parametrize(
    ("case_name", "tree_mask_mode"),
    [
        pytest.param(
            "last-selected-parent",
            1,
            id="qlen-only-b2-last-selected-parent-d3",
        ),
        pytest.param(
            "last-selected-parent",
            0,
            marks=pytest.mark.extra_checks,
            id="full-mask-b2-last-selected-parent-d3",
        ),
        pytest.param(
            "draft-two-minimal",
            1,
            marks=pytest.mark.extra_checks,
            id="qlen-only-b2-draft2-minimal",
        ),
        pytest.param(
            "draft-two-minimal",
            0,
            marks=pytest.mark.extra_checks,
            id="full-mask-b2-draft2-minimal",
        ),
        pytest.param(
            "depth-one-draft-two",
            1,
            marks=pytest.mark.extra_checks,
            id="qlen-only-b2-depth1-draft2",
        ),
    ],
)
def test_build_tree_edge_trees(case_name, tree_mask_mode):
    from sgl_kernel_npu.operators.speculative import build_tree

    impl, impl_ref = get_test_impls()
    skip_accuracy = bool(get_skip_acc_check())
    if skip_accuracy:
        require_test_impl(build_tree, impl)
    else:
        require_distinct_impls(build_tree, impl, impl_ref)
        results = []
        for backend in (impl_ref, impl):
            inputs, outputs = generate_edge_tree_data("npu", case_name, tree_mask_mode)
            identities = {
                name: (id(value), value.data_ptr()) for name, value in outputs.items()
            }
            snapshots = {
                name: value.clone()
                for name, value in inputs.items()
                if isinstance(value, torch.Tensor)
            }
            result = build_tree(
                **inputs, **outputs, tree_mask_mode=tree_mask_mode, impl=backend
            )
            assert result is None
            for name, value in outputs.items():
                assert (id(value), value.data_ptr()) == identities[name], name
            for name, value in snapshots.items():
                assert_accuracy(inputs[name], value, path=f"unchanged_input.{name}")
            results.append(outputs)
        assert_accuracy(results[1], results[0])

    inputs, outputs = generate_edge_tree_data("npu", case_name, tree_mask_mode)
    executor = make_executor(
        build_tree,
        kwargs={**inputs, **outputs, "tree_mask_mode": tree_mask_mode},
        impl=impl,
        impl_ref=impl_ref,
        accuracy_checked=not skip_accuracy,
    )
    check_performance(executor, enable_perf=False)
