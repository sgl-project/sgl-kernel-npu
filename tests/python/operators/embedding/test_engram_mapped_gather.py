import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance

# DeepSeek-V4 engram offload on A3: one chunked-prefill batch of lookup ids.
perf_shape = [(512, 4)]

_NUM_ROWS = 1000
_ROWS_PER_OWNER = 250
_DIM = 64
_GROUP = 32


def generate_data(tokens, cols, mode):
    entry_bytes = _DIM + _DIM // _GROUP
    num_owners = (_NUM_ROWS + _ROWS_PER_OWNER - 1) // _ROWS_PER_OWNER
    torch.manual_seed(42)
    payload = torch.randint(
        0, 256, (num_owners, _ROWS_PER_OWNER, _DIM), dtype=torch.uint8
    )
    # E4M3FN bytes 0x7F/0xFF decode to NaN, which assert_close cannot compare.
    payload = torch.where((payload & 127) == 127, 126, payload)
    scales = torch.randint(
        0, 255, (num_owners, _ROWS_PER_OWNER, _DIM // _GROUP), dtype=torch.uint8
    )
    table = torch.cat([payload, scales], dim=-1)
    ids = torch.randint(0, _NUM_ROWS, (tokens, cols), dtype=torch.int64)
    fp8 = mode != "int8"
    if mode == "invalid_ids":
        ids[:, 0] = -1
        ids[:, -1] = _NUM_ROWS + 3
        if cols > 1:
            ids[:, 1] = _NUM_ROWS
    elif mode == "strided":
        wide = torch.randint(0, _NUM_ROWS, (tokens, cols * 2), dtype=torch.int64)
        ids = wide[:, ::2]
    elif mode not in ("fp8", "int8"):
        raise ValueError(f"Unknown mode: {mode}")
    return table, ids, fp8


@pytest.mark.parametrize(
    "tokens,cols",
    [
        pytest.param(0, 4, id="empty-batch"),
        pytest.param(2, 4, id="small-batch"),
        pytest.param(7, 4, id="odd-tokens"),
        pytest.param(512, 4, id="dsv4-prefill-batch"),
        pytest.param(3, 1, id="single-col"),
    ],
)
@pytest.mark.parametrize("mode", ["fp8", "int8", "invalid_ids", "strided"])
def test_mapped_engram_gather(tokens, cols, mode):
    from sgl_kernel_npu.operators.embedding import mapped_engram_gather

    table, ids, fp8 = generate_data(tokens, cols, mode)
    executor = check_accuracy(
        mapped_engram_gather,
        args=(table, ids, _ROWS_PER_OWNER, _NUM_ROWS, _DIM, _GROUP, fp8),
    )
    check_performance(
        executor,
        enable_perf=(tokens, cols) in perf_shape and mode == "fp8",
    )


@pytest.mark.extra_checks
def test_address_form_matches_storage_form():
    from sgl_kernel_npu.operators.embedding import mapped_engram_gather

    # Registered for arch22 (A3) only.
    impl, _ = get_test_impls()
    require_test_impl(mapped_engram_gather, impl)

    table, ids, fp8 = generate_data(8, 4, "fp8")
    entry_bytes = _DIM + _DIM // _GROUP
    num_owners = table.shape[0]
    addresses = (
        torch.arange(num_owners, dtype=torch.int64, device=ids.device)
        * (_ROWS_PER_OWNER * entry_bytes)
        + table.data_ptr()
    )
    from_storage = mapped_engram_gather(
        table, ids, _ROWS_PER_OWNER, _NUM_ROWS, _DIM, _GROUP, fp8
    )
    from_addresses = mapped_engram_gather(
        addresses, ids, _ROWS_PER_OWNER, _NUM_ROWS, _DIM, _GROUP, fp8, impl="triton"
    )
    assert torch.equal(from_storage, from_addresses)


@pytest.mark.extra_checks
def test_validation():
    from sgl_kernel_npu.operators.embedding import mapped_engram_gather

    # Registered for arch22 (A3) only.
    impl, _ = get_test_impls()
    require_test_impl(mapped_engram_gather, impl)

    table, ids, fp8 = generate_data(2, 4, "fp8")
    with pytest.raises(TypeError, match="uint8 storage"):
        addresses = table.view(-1).view(torch.int64)
        mapped_engram_gather(
            addresses,
            ids,
            _ROWS_PER_OWNER,
            _NUM_ROWS,
            _DIM,
            _GROUP,
            fp8,
            impl="torch_native",
        )
    with pytest.raises(ValueError, match="int32 or int64"):
        mapped_engram_gather(table, ids.float(), 1, 1, 1, 1, fp8)
    with pytest.raises(ValueError, match="power of two"):
        mapped_engram_gather(table, ids, 1, 1, 12, 4, fp8)
    with pytest.raises(ValueError, match="divide"):
        mapped_engram_gather(table, ids, 1, 1, 64, 48, fp8)
    with pytest.raises(ValueError, match="entry_bytes"):
        mapped_engram_gather(table, ids, _ROWS_PER_OWNER, _NUM_ROWS, 32, 32, fp8)
    short = table[:1]
    with pytest.raises(ValueError, match="cover"):
        mapped_engram_gather(short, ids, _ROWS_PER_OWNER, _NUM_ROWS, _DIM, _GROUP, fp8)
