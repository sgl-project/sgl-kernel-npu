"""Lifecycle, refcounting, async-safety, and reclamation tests for host_memory."""

from __future__ import annotations

import gc
import mmap
import weakref

import pytest
import torch
from sgl_kernel_npu.operators.mem_cache.memfabric import host_memory as hm


class _FakeAclRt:
    """In-memory mock of acl.rt tracking active host_register ranges."""

    def __init__(self):
        self.active: dict[int, tuple[int, int]] = {}
        self.next_dev = 0x4000_0000_000
        self.register_calls: list[tuple[int, int]] = []
        self.unregister_calls: list[int] = []
        self.fail_unregister_once: set[int] = set()
        self.fail_unregister_always: set[int] = set()
        self.external: dict[int, int] = {}

    def host_get_device_pointer(self, host_ptr: int, flag: int):
        if host_ptr in self.external:
            return self.external[host_ptr], 0
        if host_ptr in self.active:
            return self.active[host_ptr][1], 0
        return 0, 1

    def host_register(self, host_ptr: int, nbytes: int, flag: int):
        self.register_calls.append((host_ptr, nbytes))
        if host_ptr in self.active or host_ptr in self.external:
            return 0, 1
        dev_ptr = self.next_dev
        self.next_dev += max(nbytes, mmap.PAGESIZE)
        self.active[host_ptr] = (nbytes, dev_ptr)
        return dev_ptr, 0

    def host_unregister(self, host_ptr: int):
        self.unregister_calls.append(host_ptr)
        if host_ptr in self.fail_unregister_always:
            return -1
        if host_ptr in self.fail_unregister_once:
            self.fail_unregister_once.remove(host_ptr)
            return -1
        if host_ptr in self.active:
            del self.active[host_ptr]
            return 0
        return -1


@pytest.fixture
def fake_acl(monkeypatch):
    hm.uninitialize_host_memory()
    fake = _FakeAclRt()
    monkeypatch.setattr(hm, "_load_acl_rt", lambda: fake)
    yield fake
    hm.uninitialize_host_memory()


def test_acl_explicit_unregister_and_address_reuse(fake_acl):
    t1 = torch.empty(1024, dtype=torch.uint8, device="cpu")
    ptr1 = t1.data_ptr()
    m1 = hm.register_acl_host_memory(t1)
    assert m1.owned is True
    assert hm.resolve_host_dva(t1) == m1.device_ptr

    assert hm.unregister_acl_host_memory(t1) is True
    assert hm.lookup_host_dva(t1) == 0
    assert m1.registered_host_ptr not in fake_acl.active
    assert hm.unregister_acl_host_memory(t1) is False

    # Re-registering the same address must acquire a fresh owned mapping.
    m2 = hm.register_acl_host_memory(t1)
    assert m2.owned is True
    assert m2.registered_host_ptr == m1.registered_host_ptr
    assert m2.device_ptr != m1.device_ptr
    assert hm.resolve_host_dva(t1) == m2.device_ptr
    assert t1.data_ptr() == ptr1


def test_acl_two_pools_coexist_and_release_independently(fake_acl):
    mm_a = mmap.mmap(-1, mmap.PAGESIZE)
    mm_b = mmap.mmap(-1, mmap.PAGESIZE)
    a = torch.frombuffer(mm_a, dtype=torch.uint8, count=mmap.PAGESIZE)
    b = torch.frombuffer(mm_b, dtype=torch.uint8, count=mmap.PAGESIZE)
    ma = hm.register_acl_host_memory(a)
    mb = hm.register_acl_host_memory(b)

    view_b = b[256:512]
    assert hm.resolve_host_dva(view_b) == mb.device_ptr + 256

    assert hm.unregister_acl_host_memory(a) is True
    assert hm.lookup_host_dva(a) == 0
    assert ma.registered_host_ptr not in fake_acl.active
    assert mb.registered_host_ptr in fake_acl.active
    assert hm.resolve_host_dva(view_b) == mb.device_ptr + 256
    assert hm.unregister_acl_host_memory(b) is True
    hm._flush_pending_acl_unregisters(synchronize=True)


def test_acl_interior_view_keeps_storage_alive_and_unregister_is_noop(fake_acl):
    t = torch.empty(4096, dtype=torch.uint8, device="cpu")
    m = hm.register_acl_host_memory(t)
    view = t[128:256]

    assert hm.unregister_acl_host_memory(view) is False
    assert hm.resolve_host_dva(view) == m.device_ptr + 128

    del t
    gc.collect()
    assert m.registered_host_ptr in fake_acl.active
    assert hm.resolve_host_dva(view) == m.device_ptr + 128

    del view
    gc.collect()
    assert m.registered_host_ptr not in fake_acl.active


def test_acl_duplicate_and_same_page_refcounting(fake_acl):
    buf = torch.frombuffer(mmap.mmap(-1, mmap.PAGESIZE), dtype=torch.uint8)
    t1 = buf[:256]
    t2 = buf[512:768]
    m1 = hm.register_acl_host_memory(t1)
    m2 = hm.register_acl_host_memory(t2)
    assert m1.owned is True
    assert m2.owned is True
    assert m1.registered_host_ptr == m2.registered_host_ptr
    assert len(fake_acl.register_calls) == 1

    assert hm.unregister_acl_host_memory(t1) is True
    assert m1.registered_host_ptr in fake_acl.active
    assert hm.resolve_host_dva(t2) == m2.device_ptr

    assert hm.unregister_acl_host_memory(t2) is True
    hm._flush_pending_acl_unregisters(synchronize=True)
    assert m2.registered_host_ptr not in fake_acl.active


def test_acl_borrowed_external_mapping_never_unregistered(fake_acl):
    t = torch.empty(4096, dtype=torch.uint8, device="cpu")
    reg_ptr, _, _ = hm._aligned_range(t.data_ptr(), t.numel() * t.element_size())
    fake_acl.external[reg_ptr] = 0x9000_0000_000

    m = hm.register_acl_host_memory(t)
    assert m.owned is False
    assert hm.resolve_host_dva(t) == 0x9000_0000_000 + (t.data_ptr() - reg_ptr)

    assert hm.unregister_acl_host_memory(t) is True
    assert fake_acl.unregister_calls == []
    assert reg_ptr in fake_acl.external


def test_acl_gc_finalizer_runs_before_storage_munmap(fake_acl):
    events: list[str] = []
    mm = mmap.mmap(-1, mmap.PAGESIZE)
    t = torch.frombuffer(mm, dtype=torch.uint8, count=mmap.PAGESIZE)
    m = hm.register_acl_host_memory(t)

    orig_unreg = fake_acl.host_unregister

    def _tracked_unreg(ptr: int):
        events.append("acl_unregister")
        return orig_unreg(ptr)

    fake_acl.host_unregister = _tracked_unreg
    weakref.finalize(mm, lambda: events.append("mm_collected"))

    del mm, t
    gc.collect()
    assert m.registered_host_ptr not in fake_acl.active
    assert events == ["acl_unregister", "mm_collected"]


@pytest.fixture
def busy_stream(monkeypatch):
    class Stream:
        done = False
        synced = False
        error = None

        def query(self):
            if self.error == "query":
                raise RuntimeError("query failed")
            return self.done

        def synchronize(self):
            if self.error == "sync":
                raise RuntimeError("sync failed")
            self.synced = True
            self.done = True

        def record(self, stream):
            assert stream is self

        def Event(self):
            return self

    stream = Stream()
    monkeypatch.setattr(hm, "_get_active_npu_stream", lambda: (stream, stream))
    return stream


def test_acl_shared_base_waits_for_first_stream(fake_acl, busy_stream, monkeypatch):
    buf = torch.frombuffer(mmap.mmap(-1, mmap.PAGESIZE), dtype=torch.uint8)
    a, b = buf[:64], buf[128:192]
    base = hm.register_acl_host_memory(a).registered_host_ptr
    hm.register_acl_host_memory(b)
    hm.resolve_host_dva(a)
    assert hm.unregister_acl_host_memory(a)
    monkeypatch.setattr(hm, "_get_active_npu_stream", lambda: (None, None))
    assert hm.unregister_acl_host_memory(b)
    assert fake_acl.unregister_calls == []
    busy_stream.done = True
    hm._flush_pending_acl_unregisters()
    assert fake_acl.unregister_calls == [base]


@pytest.mark.parametrize("error", ["query", "sync"])
def test_acl_failed_fence_blocks_reuse(fake_acl, busy_stream, error):
    t = torch.frombuffer(mmap.mmap(-1, mmap.PAGESIZE), dtype=torch.uint8)
    m = hm.register_acl_host_memory(t)
    hm.resolve_host_dva(t)
    busy_stream.error = error
    assert hm.unregister_acl_host_memory(t)
    with pytest.raises(RuntimeError, match="pending release"):
        hm.register_acl_host_memory(t)
    assert fake_acl.unregister_calls == []
    busy_stream.error = None
    assert hm.register_acl_host_memory(t).device_ptr != m.device_ptr


def test_acl_gc_failure_blocks_stale_reclaim(fake_acl):
    mm = mmap.mmap(-1, mmap.PAGESIZE)
    t = torch.frombuffer(mm, dtype=torch.uint8)
    m = hm.register_acl_host_memory(t)
    fake_acl.fail_unregister_always.add(m.registered_host_ptr)
    del t
    gc.collect()
    new = torch.frombuffer(mm, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="pending release"):
        hm.register_acl_host_memory(new)
    fake_acl.fail_unregister_always.clear()
    assert hm.register_acl_host_memory(new).device_ptr != m.device_ptr


def test_acl_partial_overlap_rejected(fake_acl):
    buf = torch.frombuffer(mmap.mmap(-1, 3 * mmap.PAGESIZE), dtype=torch.uint8)
    mid = buf[mmap.PAGESIZE : 2 * mmap.PAGESIZE]
    m = hm.register_acl_host_memory(mid)
    for overlap in (buf, buf[mmap.PAGESIZE :], buf[: 2 * mmap.PAGESIZE]):
        with pytest.raises(RuntimeError, match="partially overlaps"):
            hm.register_acl_host_memory(overlap)
    assert len(fake_acl.register_calls) == 1
    assert hm.resolve_host_dva(mid) == m.device_ptr


def test_acl_async_inflight_event_defers_unregister_and_keeps_storage(
    fake_acl, busy_stream
):
    t = torch.empty(4096, dtype=torch.uint8, device="cpu")
    storage_ref = weakref.ref(t.untyped_storage())
    m = hm.register_acl_host_memory(t)

    ev = busy_stream
    hm.resolve_host_dva(t)

    assert hm.unregister_acl_host_memory(t) is True
    del t
    gc.collect()

    # In-flight event is still pending, so storage and mapping stay alive.
    assert storage_ref() is not None
    assert m.registered_host_ptr in fake_acl.active

    # Once the event retires, the next flush unregisters and drops storage.
    ev.done = True
    hm._flush_pending_acl_unregisters(synchronize=False)
    gc.collect()
    assert m.registered_host_ptr not in fake_acl.active
    assert storage_ref() is None


def test_acl_unregister_failure_retries_and_keeps_storage(fake_acl):
    t = torch.empty(4096, dtype=torch.uint8, device="cpu")
    storage_ref = weakref.ref(t.untyped_storage())
    m = hm.register_acl_host_memory(t)
    fake_acl.fail_unregister_once.add(m.registered_host_ptr)

    assert hm.unregister_acl_host_memory(t) is True
    del t
    gc.collect()

    # Failed unregister keeps storage alive and mapping intact for retry.
    assert storage_ref() is not None
    assert m.registered_host_ptr in fake_acl.active

    hm._flush_pending_acl_unregisters(synchronize=False)
    gc.collect()
    assert m.registered_host_ptr not in fake_acl.active
    assert storage_ref() is None


def test_memfabric_and_acl_coexist(fake_acl):
    class _FakeOffloadPool:
        def __init__(self):
            self.uninitialized = False

        def host_register(self, ptr: int) -> int:
            return 0

        def host_get_device_pointer(self, ptr: int) -> int:
            return 0x7000_0000_000 + (ptr & 0xFFFF)

        def uninitialize(self):
            self.uninitialized = True

    pool = _FakeOffloadPool()
    hm.set_memfabric_pool(pool)
    mf_t = torch.empty(1024, dtype=torch.uint8, device="cpu")
    acl_t = torch.empty(mmap.PAGESIZE, dtype=torch.uint8, device="cpu")

    mf_m = hm.register_host_memory(mf_t)
    acl_m = hm.register_acl_host_memory(acl_t)
    assert mf_m.kind == "memfabric"
    assert acl_m.kind == "acl"
    assert hm.resolve_host_dva(mf_t) == mf_m.device_ptr
    assert hm.resolve_host_dva(acl_t) == acl_m.device_ptr

    assert hm.unregister_acl_host_memory(acl_t) is True
    assert hm.lookup_host_dva(acl_t) == 0
    assert hm.resolve_host_dva(mf_t) == mf_m.device_ptr

    hm.uninitialize_host_memory()
    assert pool.uninitialized is True
    assert hm.get_memfabric_pool() is None
    assert hm.lookup_host_dva(mf_t) == 0


def test_acl_covering_multipage_subrange_refcounting(fake_acl):
    mm = mmap.mmap(-1, 2 * mmap.PAGESIZE)
    full = torch.frombuffer(mm, dtype=torch.uint8, count=2 * mmap.PAGESIZE)
    second_page = full[mmap.PAGESIZE : 2 * mmap.PAGESIZE]

    m_full = hm.register_acl_host_memory(full)
    m_sub = hm.register_acl_host_memory(second_page)
    assert m_full.owned is True
    assert m_sub.owned is True
    assert m_sub.registered_host_ptr == m_full.registered_host_ptr
    assert m_sub.device_ptr == m_full.device_ptr + mmap.PAGESIZE
    assert len(fake_acl.register_calls) == 1

    assert hm.unregister_acl_host_memory(full) is True
    assert m_full.registered_host_ptr in fake_acl.active
    assert hm.resolve_host_dva(second_page) == m_sub.device_ptr

    assert hm.unregister_acl_host_memory(second_page) is True
    hm._flush_pending_acl_unregisters(synchronize=True)
    assert m_full.registered_host_ptr not in fake_acl.active
    del second_page, full, mm


def test_acl_side_stream_async_deferral(fake_acl, monkeypatch):
    class _FakeEvent:
        def __init__(self):
            self.done = False
            self.recorded_on = None

        def record(self, stream):
            self.recorded_on = stream

        def query(self):
            return self.done

        def synchronize(self):
            self.done = True

    class _FakeStream:
        def __init__(self, stream_id: int, busy: bool):
            self.npu_stream = stream_id
            self.busy = busy

        def query(self):
            return not self.busy

        def synchronize(self):
            self.busy = False

    created_events: list[_FakeEvent] = []

    class _FakeNpu:
        def __init__(self, cur_stream):
            self._cur_stream = cur_stream

        def is_available(self):
            return True

        def is_initialized(self):
            return True

        def current_stream(self):
            return self._cur_stream

        def Event(self):
            ev = _FakeEvent()
            created_events.append(ev)
            return ev

    side_stream = _FakeStream(42, busy=True)
    default_stream = _FakeStream(0, busy=False)
    fake_npu = _FakeNpu(side_stream)
    monkeypatch.setattr(
        hm, "_get_active_npu_stream", lambda: (fake_npu, fake_npu.current_stream())
    )

    t = torch.empty(mmap.PAGESIZE, dtype=torch.uint8, device="cpu")
    storage_ref = weakref.ref(t.untyped_storage())
    m = hm.register_acl_host_memory(t)

    # Resolve on the side stream before kernel launch: must NOT create an Event yet.
    assert hm.resolve_host_dva(t) == m.device_ptr
    assert created_events == []

    # Unregister from the idle default stream: must fence the busy side stream!
    fake_npu._cur_stream = default_stream
    assert hm.unregister_acl_host_memory(t) is True
    assert len(created_events) == 1
    assert created_events[0].recorded_on is side_stream

    del t
    gc.collect()
    assert storage_ref() is not None
    assert m.registered_host_ptr in fake_acl.active

    created_events[0].done = True
    hm._flush_pending_acl_unregisters(synchronize=False)
    gc.collect()
    assert m.registered_host_ptr not in fake_acl.active
    assert storage_ref() is None


def test_acl_reregister_during_pending_or_failed_unregister(fake_acl, busy_stream):
    # (a) Pending async event: re-registering the same range syncs & unregisters first.
    mm = mmap.mmap(-1, mmap.PAGESIZE)
    t = torch.frombuffer(mm, dtype=torch.uint8, count=mmap.PAGESIZE)
    m1 = hm.register_acl_host_memory(t)
    ev = busy_stream
    hm.resolve_host_dva(t)
    assert hm.unregister_acl_host_memory(t) is True
    assert m1.registered_host_ptr in fake_acl.active

    m2 = hm.register_acl_host_memory(t)
    assert ev.synced is True
    assert m2.owned is True
    assert m2.device_ptr != m1.device_ptr

    # (b) Persistent host_unregister failure: re-registering reclaims ownership
    # so a later flush cannot yank the mapping out from under the new owner.
    fake_acl.fail_unregister_always.add(m2.registered_host_ptr)
    assert hm.unregister_acl_host_memory(t) is True
    assert m2.registered_host_ptr in fake_acl.active

    m3 = hm.register_acl_host_memory(t)
    assert m3.owned is True
    assert m3.device_ptr == m2.device_ptr
    fake_acl.fail_unregister_always.discard(m2.registered_host_ptr)
    hm._flush_pending_acl_unregisters(synchronize=True)
    assert m3.registered_host_ptr in fake_acl.active

    assert hm.unregister_acl_host_memory(t) is True
    assert m3.registered_host_ptr not in fake_acl.active
    del t, mm


def test_acl_atexit_cleanup_unregisters_owned_only(fake_acl):
    mm_own = mmap.mmap(-1, mmap.PAGESIZE)
    mm_ext = mmap.mmap(-1, mmap.PAGESIZE)
    t_own = torch.frombuffer(mm_own, dtype=torch.uint8, count=mmap.PAGESIZE)
    t_ext = torch.frombuffer(mm_ext, dtype=torch.uint8, count=mmap.PAGESIZE)

    ext_ptr, _, _ = hm._aligned_range(t_ext.data_ptr(), mmap.PAGESIZE)
    fake_acl.external[ext_ptr] = 0x8000_0000_000

    m_own = hm.register_acl_host_memory(t_own)
    m_ext = hm.register_acl_host_memory(t_ext)
    assert m_own.owned is True
    assert m_ext.owned is False

    hm._atexit_cleanup()
    assert m_own.registered_host_ptr not in fake_acl.active
    assert ext_ptr in fake_acl.external
    assert ext_ptr not in fake_acl.unregister_calls
    del t_own, t_ext, mm_own, mm_ext


def test_acl_real_npu_reuse_coexist_and_reclaim():
    try:
        import acl.rt  # noqa: F401
    except Exception:
        pytest.skip("acl.rt not available")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("NPU not available")

    hm.uninitialize_host_memory()
    try:
        # Two pools active simultaneously; release A, B stays mapped.
        mm_a = mmap.mmap(-1, mmap.PAGESIZE)
        mm_b = mmap.mmap(-1, mmap.PAGESIZE)
        a = torch.frombuffer(mm_a, dtype=torch.uint8, count=mmap.PAGESIZE)
        b = torch.frombuffer(mm_b, dtype=torch.uint8, count=mmap.PAGESIZE)
        ma = hm.register_acl_host_memory(a)
        mb = hm.register_acl_host_memory(b)
        assert ma.owned is True and mb.owned is True

        assert hm.unregister_acl_host_memory(a) is True
        del a, mm_a
        gc.collect()
        assert hm.resolve_host_dva(b) == mb.device_ptr

        assert hm.unregister_acl_host_memory(b) is True
        del b, mm_b
        gc.collect()

        # Repeated mmap create/destroy must re-acquire owned=True and leave no leak.
        for _ in range(10):
            mm = mmap.mmap(-1, 1024 * 1024)
            buf = torch.frombuffer(mm, dtype=torch.uint8, count=1024 * 1024)
            m = hm.register_acl_host_memory(buf)
            assert m.owned is True
            assert hm.resolve_host_dva(buf) == m.device_ptr
            del buf, mm
            gc.collect()

        assert len(hm._G_MAPPINGS) == 0
        assert len(hm._ACL_REGISTRATIONS) == 0
        assert len(hm._OWNED_ACL_REFS) == 0
        assert len(hm._PENDING_ACL_UNREGISTERS) == 0
    finally:
        hm.uninitialize_host_memory()
