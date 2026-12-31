"""Build physical FlashMLA slots for a block-noncausal DSpark window."""

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators import list_impls
from sgl_kernel_npu.operators.speculative import DraftSWAReplay, build_draft_swa_slots
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

from tests.python.utils.accuracy import check_accuracy


def _unavailable():
    """Skip this module unless running on arch35 (A5)."""
    return get_hardware().generation != Generation.ARCH35


pytestmark = pytest.mark.skipif(
    _unavailable(),
    reason="build_draft_swa_slots is only supported on arch35 (A5)",
)


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, DraftSWAReplay):
        return DraftSWAReplay(*(_move(item, device) for item in value))
    return value


def _assert_same(actual, expected, path):
    if isinstance(actual, torch.Tensor):
        assert isinstance(expected, torch.Tensor), path
        assert actual.shape == expected.shape, path
        assert actual.dtype == expected.dtype, path
        assert torch.equal(actual.cpu(), expected.cpu()), path
    elif isinstance(actual, DraftSWAReplay):
        assert isinstance(expected, DraftSWAReplay), path
        for field in DraftSWAReplay._fields:
            _assert_same(
                getattr(actual, field),
                getattr(expected, field),
                f"{path}.{field}",
            )
    else:
        assert actual == expected, path


def _output_pointers(inputs):
    pointers = {
        "slots_out": inputs["slots_out"].data_ptr(),
        "lengths_out": inputs["lengths_out"].data_ptr(),
    }
    replay = inputs.get("replay")
    if replay is not None:
        for field in (
            "actual_seq_lengths_kv",
            "swa_loc",
            "cycle_state",
            "positions",
            "final_seq_lens",
        ):
            value = getattr(replay, field)
            if isinstance(value, torch.Tensor):
                pointers[f"replay.{field}"] = value.data_ptr()
    return pointers


def _run_pair(template, *, impl="triton", impl_ref="torch_native"):
    device = torch.get_default_device()
    actual_inputs = {key: _move(value, device) for key, value in template.items()}
    expected_inputs = {key: _move(value, device) for key, value in template.items()}
    actual_pointers = _output_pointers(actual_inputs)
    expected_pointers = _output_pointers(expected_inputs)

    build_draft_swa_slots(**actual_inputs, impl=impl)
    build_draft_swa_slots(**expected_inputs, impl=impl_ref)
    torch.npu.synchronize()

    assert _output_pointers(actual_inputs) == actual_pointers
    assert _output_pointers(expected_inputs) == expected_pointers
    for key in template:
        _assert_same(actual_inputs[key], expected_inputs[key], key)
    return actual_inputs


def _make_replay(
    device,
    *,
    queries=8,
    num_requests=2,
    live_requests=2,
    dtype=torch.int64,
):
    return DraftSWAReplay(
        torch.arange(queries, dtype=dtype, device=device),
        torch.full((num_requests,), 8, dtype=dtype, device=device),
        torch.empty((num_requests,), dtype=dtype, device=device),
        torch.empty((queries,), dtype=dtype, device=device),
        torch.empty((num_requests,), dtype=dtype, device=device),
        live_requests,
    )


def _paged_template(dtype, *, row_padding, use_valid_from):
    queries = 12
    sparse_width = 16
    page_size = 4
    max_pages = 5
    storage = torch.full((3, max_pages + row_padding), 99, dtype=dtype)
    storage[:, :max_pages] = torch.tensor(
        [
            [1, 0, 2, -1, 3],
            [1, -1, 0, -1, 2],
            [0, 2, 1, 3, -1],
        ],
        dtype=dtype,
    )
    page_table = storage[:, :max_pages]
    if row_padding:
        assert not page_table.is_contiguous()
    valid_from = torch.tensor([0, 0, 2, 0], dtype=dtype) if use_valid_from else None
    return {
        "seq_lens": torch.tensor([0, 21, 2], dtype=dtype),
        "req_pool_indices": torch.tensor([3, 1, 2], dtype=dtype),
        "valid_from": valid_from,
        "page_table": page_table,
        "slots_out": torch.empty((queries, 1, sparse_width), dtype=dtype),
        "lengths_out": torch.empty((queries, 1), dtype=dtype),
        "window": 6,
        "draft_width": 3,
        "page_size": page_size,
        "ring_size": 0,
        "replay": None,
    }


@pytest.mark.parametrize(
    "dtype",
    [torch.int32, torch.int64],
    ids=["int32", "int64"],
)
@pytest.mark.parametrize("row_padding", [0, 3], ids=["compact", "padded-row"])
@pytest.mark.parametrize("use_valid_from", [False, True], ids=["no-floor", "floor"])
def test_paged_backend_parity(dtype, row_padding, use_valid_from):
    _run_pair(
        _paged_template(
            dtype,
            row_padding=row_padding,
            use_valid_from=use_valid_from,
        )
    )


@pytest.mark.parametrize(
    "dtype",
    [torch.int32, torch.int64],
    ids=["int32", "int64"],
)
def test_ring_backend_parity(dtype):
    query_count = 6
    sparse_width = 16
    template = {
        "seq_lens": torch.tensor([5, 17], dtype=dtype),
        "req_pool_indices": torch.tensor([1, 0], dtype=dtype),
        "valid_from": torch.tensor([4, 3], dtype=dtype),
        "page_table": torch.zeros((2, 3), dtype=dtype),
        "slots_out": torch.empty((query_count, 1, sparse_width), dtype=dtype),
        "lengths_out": torch.empty((query_count, 1), dtype=dtype),
        "window": 6,
        "draft_width": 2,
        "page_size": 4,
        "ring_size": 10,
        "replay": None,
    }
    _run_pair(template)


@pytest.mark.parametrize(
    "dtype",
    [torch.int32, torch.int64],
    ids=["int32", "int64"],
)
def test_ring_negative_pool_slot_masked(dtype):
    query_count = 6
    sparse_width = 16
    template = {
        "seq_lens": torch.tensor([5, 17], dtype=dtype),
        "req_pool_indices": torch.tensor([1, -1], dtype=dtype),
        "valid_from": None,
        "page_table": torch.zeros((2, 3), dtype=dtype),
        "slots_out": torch.empty((query_count, 1, sparse_width), dtype=dtype),
        "lengths_out": torch.empty((query_count, 1), dtype=dtype),
        "window": 6,
        "draft_width": 2,
        "page_size": 4,
        "ring_size": 10,
        "replay": None,
    }
    _run_pair(template)


def _replay_template(dtype, *, derive_lengths, with_cycle):
    ring_size = 256
    page_size = 128
    draft_width = 3
    sparse_width = 256
    queries = 9
    num_requests = 3
    live_requests = 2
    live = torch.tensor([257, 0, 0], dtype=dtype)
    seq_lens = torch.tensor([257, 0, 12345], dtype=dtype) if derive_lengths else live
    req = torch.tensor([6, 3, 7], dtype=dtype)
    final = None if derive_lengths else torch.tensor([260, 3, 3], dtype=dtype)
    positions = torch.tensor([257, 258, 259, 0, 1, 2, 0, 1, 2], dtype=dtype)
    floor = torch.zeros(8, dtype=dtype)
    floor[6] = 255
    page_ids = torch.arange(8, dtype=dtype) % (ring_size // page_size)
    page_table = req[:, None] * (ring_size // page_size) + page_ids
    actual_kv = torch.empty((num_requests,), dtype=dtype)
    write_loc = torch.empty((queries,), dtype=dtype)
    cycle = torch.empty((num_requests,), dtype=dtype) if with_cycle else None
    replay = DraftSWAReplay(
        positions,
        final,
        actual_kv,
        write_loc,
        cycle,
        live_requests,
    )
    return {
        "seq_lens": seq_lens,
        "req_pool_indices": req,
        "valid_from": floor,
        "page_table": page_table,
        "slots_out": torch.empty((queries, 1, sparse_width), dtype=dtype),
        "lengths_out": torch.empty((queries, 1), dtype=dtype),
        "window": 128,
        "draft_width": draft_width,
        "page_size": page_size,
        "ring_size": ring_size,
        "replay": replay,
    }


@pytest.mark.parametrize(
    "dtype",
    [torch.int32, torch.int64],
    ids=["int32", "int64"],
)
@pytest.mark.parametrize("derive_lengths", [False, True], ids=["final", "derive"])
@pytest.mark.parametrize("with_cycle", [False, True], ids=["no-cycle", "cycle"])
def test_replay_backend_parity(dtype, derive_lengths, with_cycle):
    _run_pair(
        _replay_template(
            dtype,
            derive_lengths=derive_lengths,
            with_cycle=with_cycle,
        )
    )


def test_impl_list_and_auto():
    assert list_impls(build_draft_swa_slots) == ["auto", "torch_native", "triton"]
    template = _paged_template(
        torch.int32,
        row_padding=0,
        use_valid_from=True,
    )
    _run_pair(template, impl="auto", impl_ref="triton")


def test_public_accuracy():
    device = torch.get_default_device()
    sparse_width = 256
    slots = torch.empty((12, 1, sparse_width), dtype=torch.int32, device=device)
    lengths = torch.empty((12, 1), dtype=torch.int32, device=device)
    pointer = slots.data_ptr()
    kwargs = {
        "seq_lens": torch.tensor([130, 0], dtype=torch.int32, device=device),
        "req_pool_indices": torch.tensor([2, 0], dtype=torch.int64, device=device),
        "valid_from": torch.tensor([255, 0, 127], dtype=torch.int64, device=device),
        "page_table": torch.tensor(
            [[8, 3, 5], [0, 7, 12]], dtype=torch.int32, device=device
        ),
        "slots_out": slots,
        "lengths_out": lengths,
        "window": 128,
        "draft_width": 4,
        "page_size": 128,
    }
    executor = check_accuracy(
        build_draft_swa_slots,
        kwargs=kwargs,
        mutable_kwargs=("slots_out", "lengths_out"),
    )
    assert executor() is None
    assert slots.data_ptr() == pointer


def test_paged_graph_replay_and_valid_from():
    device = torch.get_default_device()
    seq_lens = torch.tensor([130, 0], dtype=torch.int32, device=device)
    requests = torch.tensor([2, 0], dtype=torch.int64, device=device)
    valid_from = torch.tensor([255, 0, 127], dtype=torch.int64, device=device)
    page_table = torch.tensor([[8, 3, 5], [0, 7, 12]], dtype=torch.int32, device=device)
    slots = torch.empty((12, 1, 256), dtype=torch.int32, device=device)
    lengths = torch.empty((12, 1), dtype=torch.int32, device=device)

    def build():
        build_draft_swa_slots(
            seq_lens,
            requests,
            valid_from,
            page_table,
            slots,
            lengths,
            window=128,
            draft_width=4,
            page_size=128,
        )

    def check(active_rows):
        expected_slots = torch.full_like(slots.cpu(), -1)
        expected_lengths = torch.zeros_like(lengths.cpu())
        for row, values in active_rows:
            expected_slots[row : row + 4, 0, : len(values)] = torch.tensor(values)
            expected_lengths[row : row + 4] = len(values)
        torch.testing.assert_close(slots.cpu(), expected_slots, rtol=0, atol=0)
        torch.testing.assert_close(lengths.cpu(), expected_lengths, rtol=0, atol=0)

    first = (0, [1151, 384, 385, 386, 387, 388, 389])
    build()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        build()
    graph.replay()
    check([first])

    seq_lens[1] = 258
    graph.replay()
    check([first, (4, [1023, 1536, 1537, 1538, 1539, 1540, 1541])])

    seq_lens[1] = 0
    graph.replay()
    check([first])


def test_direct_draft_ring_avoids_page_table_and_matches_paged():
    device = torch.get_default_device()
    page_size, ring_size, draft_width = 128, 256, 4
    seq_lens = torch.zeros(2, dtype=torch.int32, device=device)
    requests = torch.tensor([2, 0], dtype=torch.int64, device=device)
    valid_from = torch.zeros(3, dtype=torch.int64, device=device)
    pages = torch.arange(1026, dtype=torch.int32, device=device) % (
        ring_size // page_size
    )
    page_table = torch.empty((2, pages.numel()), dtype=torch.int32, device=device)
    slots = torch.empty((12, 1, 256), dtype=torch.int32, device=device)
    lengths = torch.empty((12, 1), dtype=torch.int32, device=device)
    ref_slots, ref_lengths = torch.empty_like(slots), torch.empty_like(lengths)
    native_slots, native_lengths = torch.empty_like(slots), torch.empty_like(lengths)

    def build(indices, topk_lengths, *, ring=0, impl="auto"):
        build_draft_swa_slots(
            seq_lens,
            requests,
            valid_from,
            page_table,
            indices,
            topk_lengths,
            window=128,
            draft_width=draft_width,
            page_size=page_size,
            ring_size=ring,
            impl=impl,
        )

    build(slots, lengths, ring=ring_size)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        build(slots, lengths, ring=ring_size)

    for prefixes, reqs, marks in (
        ([255, 0], [2, 0], [0, 0, 126]),
        ([131_072, 258], [0, 2], [131_010, 0, 255]),
        ([1, 17], [2, 0], [25, 0, 0]),
        ([0, 0], [2, 0], [0, 0, 0]),
    ):
        seq_lens.copy_(torch.tensor(prefixes))
        requests.copy_(torch.tensor(reqs))
        valid_from.copy_(torch.tensor(marks))
        page_table.copy_(
            requests.to(torch.int32)[:, None] * (ring_size // page_size) + pages
        )
        build(ref_slots, ref_lengths, impl="torch_native")
        build(native_slots, native_lengths, ring=ring_size, impl="torch_native")
        torch.testing.assert_close(native_slots.cpu(), ref_slots.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(
            native_lengths.cpu(), ref_lengths.cpu(), rtol=0, atol=0
        )
        # The new graph must derive physical slots without reading this table.
        page_table.fill_(-1)
        graph.replay()
        torch.testing.assert_close(slots.cpu(), ref_slots.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(lengths.cpu(), ref_lengths.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("derive_lengths", [False, True])
def test_swa_only_draft_replay_refreshes_slots_lengths_and_cycle_bank(
    derive_lengths,
):
    device = torch.get_default_device()
    sparse_width, ring, page = 256, 256, 128
    draft_width = 3
    req = torch.tensor([6, 3, 7], device=device, dtype=torch.int64)
    live = torch.tensor([257, 0, 0], device=device, dtype=torch.int32)
    raw_live = torch.tensor([257, 0, 12345], device=device, dtype=torch.int64)
    final = torch.tensor([260, 3, 3], device=device, dtype=torch.int32)
    positions = torch.tensor(
        [257, 258, 259, 0, 1, 2, 0, 1, 2], device=device, dtype=torch.int64
    )
    floor = torch.zeros(8, device=device, dtype=torch.int64)
    floor[6] = 255
    page_ids = torch.arange(8, dtype=torch.int32, device=device) % (ring // page)
    table = torch.empty((3, 8), device=device, dtype=torch.int32)
    slots = torch.empty((9, 1, sparse_width), device=device, dtype=torch.int32)
    lengths = torch.empty((9, 1), device=device, dtype=torch.int32)
    actual_kv = torch.empty_like(live)
    write_loc = torch.empty_like(positions)
    cycle = torch.empty_like(live)
    old_slots, old_lens = torch.empty_like(slots), torch.empty_like(lengths)

    def fused():
        build_draft_swa_slots(
            raw_live if derive_lengths else live,
            req,
            floor,
            table,
            slots,
            lengths,
            window=128,
            draft_width=draft_width,
            page_size=page,
            ring_size=ring,
            replay=DraftSWAReplay(
                positions,
                None if derive_lengths else final,
                actual_kv,
                write_loc,
                cycle,
                2,
            ),
        )

    def check():
        table.copy_(req[:, None] * (ring // page) + page_ids)
        build_draft_swa_slots(
            live[:2],
            req[:2],
            floor,
            table,
            old_slots,
            old_lens,
            window=128,
            draft_width=draft_width,
            page_size=page,
            impl="torch_native",
        )
        torch.testing.assert_close(slots, old_slots, atol=0, rtol=0)
        torch.testing.assert_close(lengths, old_lens, atol=0, rtol=0)
        torch.testing.assert_close(
            actual_kv,
            torch.where(live > 0, final, live).clamp(min=1),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            write_loc,
            req.repeat_interleave(draft_width) * ring + positions.remainder(ring),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(cycle, req.to(torch.int32), atol=0, rtol=0)

    fused()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fused()
    graph.replay()
    check()
    live[1] = 383
    raw_live[1] = 383
    final[1] = 386
    req[0] = 1
    positions[3:6] = torch.tensor([383, 384, 385], device=device)
    graph.replay()
    check()


@pytest.mark.parametrize("impl", ["auto", "triton", "torch_native"])
def test_empty_queries_is_noop(impl):
    device = torch.get_default_device()
    build_draft_swa_slots(
        torch.tensor([], dtype=torch.int32, device=device),
        torch.tensor([], dtype=torch.int64, device=device),
        None,
        torch.empty((0, 0), dtype=torch.int32, device=device),
        torch.empty((0, 1, 256), dtype=torch.int32, device=device),
        torch.empty((0, 1), dtype=torch.int32, device=device),
        window=128,
        draft_width=4,
        page_size=128,
        impl=impl,
    )


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_empty_queries_validates_metadata(impl):
    device = torch.get_default_device()
    kwargs = {
        "seq_lens": torch.tensor([], dtype=torch.int32, device=device),
        "req_pool_indices": torch.tensor([], dtype=torch.int64, device=device),
        "valid_from": None,
        "page_table": torch.empty((0, 0), dtype=torch.int32, device=device),
        "slots_out": torch.empty((0, 1, 256), dtype=torch.float32, device=device),
        "lengths_out": torch.empty((0, 1), dtype=torch.int32, device=device),
        "window": 128,
        "draft_width": 4,
        "page_size": 128,
    }
    with pytest.raises(ValueError):
        build_draft_swa_slots(**kwargs, impl=impl)


def _make_validation_inputs():
    device = torch.get_default_device()
    return {
        "seq_lens": torch.tensor([5, 9], dtype=torch.int32, device=device),
        "req_pool_indices": torch.tensor([0, 1], dtype=torch.int64, device=device),
        "valid_from": torch.tensor([0, 0], dtype=torch.int64, device=device),
        "page_table": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device),
        "slots_out": torch.empty((8, 1, 16), dtype=torch.int32, device=device),
        "lengths_out": torch.empty((8, 1), dtype=torch.int32, device=device),
        "window": 4,
        "draft_width": 4,
        "page_size": 4,
        "ring_size": 0,
        "replay": None,
    }


_BAD_METADATA = [
    "window_negative",
    "draft_width_zero",
    "page_size_zero",
    "ring_size_negative",
    "seq_lens_2d",
    "seq_lens_dtype",
    "seq_lens_noncontiguous",
    "seq_lens_cpu",
    "req_pool_indices_2d",
    "req_pool_indices_too_short",
    "req_pool_indices_dtype",
    "slots_2d",
    "slots_bad_driver_dim",
    "slots_width_zero",
    "slots_dtype",
    "slots_noncontiguous",
    "lengths_shape",
    "lengths_dtype",
    "lengths_noncontiguous",
    "page_table_1d",
    "page_table_dtype",
    "page_table_noncontiguous",
    "page_table_too_short",
    "page_table_cpu",
    "valid_from_dtype",
    "valid_from_2d",
    "valid_from_noncontiguous",
    "valid_from_cpu",
    "replay_not_an_object",
    "replay_without_ring",
    "replay_live_negative",
    "replay_live_too_many",
    "replay_positions_short",
    "replay_positions_dtype",
    "replay_swa_loc_short",
    "replay_actual_short",
    "replay_final_short",
    "replay_cycle_short",
    "replay_seq_lens_short",
    "replay_req_pool_short",
]


def test_triton_requires_power_of_two_sparse_width():
    kwargs = _make_validation_inputs()
    kwargs["slots_out"] = torch.empty(
        (8, 1, 24), dtype=torch.int32, device=kwargs["seq_lens"].device
    )
    with pytest.raises(ValueError, match="power of two"):
        build_draft_swa_slots(**kwargs, impl="triton")


@pytest.mark.extra_checks
@pytest.mark.parametrize("impl", ["triton", "torch_native"])
@pytest.mark.parametrize("bad", _BAD_METADATA)
def test_rejects_invalid_metadata(bad, impl):
    kwargs = _make_validation_inputs()
    device = kwargs["seq_lens"].device
    if bad == "window_negative":
        kwargs["window"] = -1
    elif bad == "draft_width_zero":
        kwargs["draft_width"] = 0
    elif bad == "page_size_zero":
        kwargs["page_size"] = 0
    elif bad == "ring_size_negative":
        kwargs["ring_size"] = -1
    elif bad == "seq_lens_2d":
        kwargs["seq_lens"] = kwargs["seq_lens"].unsqueeze(0)
    elif bad == "seq_lens_dtype":
        kwargs["seq_lens"] = kwargs["seq_lens"].float()
    elif bad == "seq_lens_noncontiguous":
        kwargs["seq_lens"] = torch.zeros(4, dtype=torch.int32, device=device)[::2]
    elif bad == "seq_lens_cpu":
        kwargs["seq_lens"] = kwargs["seq_lens"].cpu()
    elif bad == "req_pool_indices_2d":
        kwargs["req_pool_indices"] = kwargs["req_pool_indices"].unsqueeze(0)
    elif bad == "req_pool_indices_too_short":
        kwargs["req_pool_indices"] = kwargs["req_pool_indices"][:1]
    elif bad == "req_pool_indices_dtype":
        kwargs["req_pool_indices"] = kwargs["req_pool_indices"].float()
    elif bad == "slots_2d":
        kwargs["slots_out"] = kwargs["slots_out"][..., 0]
    elif bad == "slots_bad_driver_dim":
        kwargs["slots_out"] = torch.empty((8, 2, 16), dtype=torch.int32, device=device)
    elif bad == "slots_width_zero":
        kwargs["slots_out"] = torch.empty((8, 1, 0), dtype=torch.int32, device=device)
    elif bad == "slots_dtype":
        kwargs["slots_out"] = kwargs["slots_out"].float()
    elif bad == "slots_noncontiguous":
        kwargs["slots_out"] = torch.empty((8, 1, 32), dtype=torch.int32, device=device)[
            ..., ::2
        ]
    elif bad == "lengths_shape":
        kwargs["lengths_out"] = torch.empty((8, 2), dtype=torch.int32, device=device)
    elif bad == "lengths_dtype":
        kwargs["lengths_out"] = kwargs["lengths_out"].float()
    elif bad == "lengths_noncontiguous":
        kwargs["lengths_out"] = torch.empty((8, 2), dtype=torch.int32, device=device)[
            :, :1
        ]
    elif bad == "page_table_1d":
        kwargs["page_table"] = kwargs["page_table"][0]
    elif bad == "page_table_dtype":
        kwargs["page_table"] = kwargs["page_table"].float()
    elif bad == "page_table_noncontiguous":
        kwargs["page_table"] = torch.empty((2, 4), dtype=torch.int32, device=device)[
            :, ::2
        ]
    elif bad == "page_table_too_short":
        kwargs["page_table"] = kwargs["page_table"][:1]
    elif bad == "page_table_cpu":
        kwargs["page_table"] = kwargs["page_table"].cpu()
    elif bad == "valid_from_dtype":
        kwargs["valid_from"] = kwargs["valid_from"].float()
    elif bad == "valid_from_2d":
        kwargs["valid_from"] = kwargs["valid_from"].unsqueeze(0)
    elif bad == "valid_from_noncontiguous":
        kwargs["valid_from"] = torch.zeros(4, dtype=torch.int64, device=device)[::2]
    elif bad == "valid_from_cpu":
        kwargs["valid_from"] = kwargs["valid_from"].cpu()
    elif bad == "replay_not_an_object":
        kwargs["ring_size"] = 16
        kwargs["replay"] = object()
    elif bad == "replay_without_ring":
        kwargs["replay"] = _make_replay(device)
    else:
        kwargs["ring_size"] = 16
        replay = _make_replay(device)
        if bad == "replay_live_negative":
            replay = replay._replace(live_requests=-1)
        elif bad == "replay_live_too_many":
            replay = replay._replace(live_requests=3)
        elif bad == "replay_positions_short":
            replay = replay._replace(positions=replay.positions[:-1])
        elif bad == "replay_positions_dtype":
            replay = replay._replace(positions=replay.positions.float())
        elif bad == "replay_swa_loc_short":
            replay = replay._replace(swa_loc=replay.swa_loc[:-1])
        elif bad == "replay_actual_short":
            replay = replay._replace(
                actual_seq_lengths_kv=replay.actual_seq_lengths_kv[:-1]
            )
        elif bad == "replay_final_short":
            replay = replay._replace(final_seq_lens=replay.final_seq_lens[:-1])
        elif bad == "replay_cycle_short":
            replay = replay._replace(cycle_state=replay.cycle_state[:-1])
        elif bad == "replay_seq_lens_short":
            kwargs["seq_lens"] = kwargs["seq_lens"][:1]
        elif bad == "replay_req_pool_short":
            kwargs["req_pool_indices"] = kwargs["req_pool_indices"][:1]
        else:
            raise AssertionError(bad)
        kwargs["replay"] = replay

    with pytest.raises(ValueError):
        build_draft_swa_slots(**kwargs, impl=impl)
