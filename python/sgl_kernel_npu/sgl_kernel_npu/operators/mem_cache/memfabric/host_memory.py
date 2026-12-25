"""Registered host-memory device-address table for the AIV kv_exchange kernel.

Two registration providers map host DRAM into the device VA space, selected
by SGLANG_HICACHE_HOST_MEM_BACKEND in the SGLang process:

- ``memfabric``: an ``memfabric_hybrid.offload.Offload`` instance owns the
  host pool; blocks allocated with ``pool.empty`` are registered with
  ``pool.host_register`` (publish the instance once via
  :func:`set_memfabric_pool` after ``pool.initialize``); every MF-allocated
  host buffer must go through :meth:`register_host_memory` at allocation
  time.
- ``acl``: plain pageable host tensors (torch.empty) are registered with
  the standard CANN runtime ``aclrtHostRegister(ACL_HOST_REGISTER_MAPPED)``,
  which returns the NPU-accessible device pointer directly; see
  :meth:`register_acl_host_memory`.

Both providers record into the same table so the AIV kv_exchange kernel
resolves interior tensor views of either kind of block by byte offset.
"""

import atexit
import logging
import mmap
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


class HostMemoryMapping(NamedTuple):
    """Device-visible mapping of one registered host block."""

    device_ptr: int
    registered_host_ptr: int
    owned: bool
    # "memfabric" (offload.host_register) or "acl" (aclrtHostRegister).
    kind: str = "memfabric"


@dataclass
class _AclRegistration:
    host_ptr: int
    nbytes: int
    registered_nbytes: int
    mapping: HostMemoryMapping
    storage_ref: Optional[weakref.ref] = None
    finalizer: Optional[weakref.finalize] = None
    used_streams: Dict[int, Any] = field(default_factory=dict)
    inflight_events: Dict[int, Any] = field(default_factory=dict)
    active: bool = True


@dataclass
class _PendingAclUnregister:
    reg_ptr: Optional[int]
    registered_nbytes: int
    base_dev_ptr: int
    events: Dict[int, Any]
    keepalive: Any


_LOCK = threading.RLock()

# Registered blocks: (base_hva, nbytes, HostMemoryMapping). The table also
# resolves interior tensor views to device pointer + byte offset.
_G_MAPPINGS: List[Tuple[int, int, HostMemoryMapping]] = []
_ACL_REGISTRATIONS: List[_AclRegistration] = []
# Owned ACL base registrations: registered_host_ptr -> [refcount, registered_nbytes, base_dev_ptr].
_OWNED_ACL_REFS: Dict[int, List[int]] = {}
# Deferred unregistrations waiting on in-flight NPU events or retry after failure.
_PENDING_ACL_UNREGISTERS: List[_PendingAclUnregister] = []


def _lookup_mapping_entry(
    host_ptr: int,
) -> Tuple[Optional[HostMemoryMapping], int, Optional[_AclRegistration]]:
    if host_ptr:
        with _LOCK:
            for reg_ptr, nbytes, mapping in reversed(_G_MAPPINGS):
                if reg_ptr <= host_ptr < reg_ptr + nbytes:
                    acl_entry = None
                    if mapping.kind == "acl":
                        for entry in reversed(_ACL_REGISTRATIONS):
                            if entry.active and entry.mapping is mapping:
                                acl_entry = entry
                                break
                    return mapping, reg_ptr, acl_entry
    return None, 0, None


def _lookup_mapping(host_ptr: int) -> Tuple[Optional[HostMemoryMapping], int]:
    mapping, reg_ptr, _ = _lookup_mapping_entry(host_ptr)
    return mapping, reg_ptr


def _load_offload():
    from memfabric_hybrid import offload

    return offload


# The Offload instance that owns the registered host pool. The memfabric
# backend's register/get-device-pointer calls live on the instance, so the
# pool owner (SGLang's MemfabricHostMemoryBackend) publishes it here once
# after initialize; None falls back to the legacy module-level API.
_MF_POOL = None


def set_memfabric_pool(pool) -> None:
    """Publish the memfabric Offload instance that owns the host pool."""
    global _MF_POOL
    _MF_POOL = pool


def get_memfabric_pool():
    """Return the initialized Offload instance published by the host pool."""
    return _MF_POOL


def _register_mf_block(host_ptr: int) -> int:
    """Register one MF-allocated block; return 0 on success.

    Prefers the published Offload instance (release/1.3 instance API,
    idempotent on the pre-registered pool); falls back to the legacy
    module-level ``offload.host_register`` when no pool was published.
    """
    if _MF_POOL is not None:
        return int(_MF_POOL.host_register(host_ptr))
    offload = _load_offload()
    legacy = getattr(offload, "host_register", None)
    if legacy is None:
        raise RuntimeError(
            "memfabric host_register is only available on an Offload "
            "instance in this build; call set_memfabric_pool(pool) after "
            "pool.initialize first"
        )
    return int(legacy(host_ptr))


def _mf_device_pointer(host_ptr: int) -> int:
    """Return the device pointer of an MF host block, 0 on failure."""
    if _MF_POOL is not None:
        return int(_MF_POOL.host_get_device_pointer(host_ptr))
    offload = _load_offload()
    legacy = getattr(offload, "host_get_device_pointer", None)
    if legacy is None:
        return 0
    return int(legacy(host_ptr))


def _uninitialize_memfabric() -> None:
    # Verified against release/1.3: the binding still exports the module-level
    # ``offload.uninitialize`` (process-global entry manager), so this
    # fallback is valid for legacy builds that register blocks through the
    # module-level API.  On release/1.3 it is unreachable, because
    # ``host_register`` only exists on an Offload instance, so MF mappings
    # cannot exist without a published pool.
    if _MF_POOL is not None:
        _MF_POOL.uninitialize()
        return
    _load_offload().uninitialize()


def _register_host_block(host_ptr: int, nbytes: int) -> HostMemoryMapping:
    """Register one MF-allocated block and return its kernel-visible DVA.

    MemFabric only accepts the base pointer returned by pool.malloc/empty.
    Registered blocks remain alive until uninitialize_host_memory().
    """
    if host_ptr <= 0 or nbytes <= 0:
        raise ValueError(
            f"host_ptr and nbytes must be positive, got {host_ptr}, {nbytes}"
        )

    ret = _register_mf_block(host_ptr)
    if ret != 0:
        raise RuntimeError(
            f"MF host_register failed for {hex(host_ptr)} "
            f"({nbytes} bytes): ret={ret}; allocate the tensor with "
            "pool.empty before registering it"
        )
    device_ptr = _mf_device_pointer(host_ptr)
    if not device_ptr:
        raise RuntimeError(
            f"MF host_get_device_pointer failed for registered host block {hex(host_ptr)}"
        )
    return HostMemoryMapping(
        device_ptr=int(device_ptr), registered_host_ptr=int(host_ptr), owned=True
    )


def register_host_memory(tensor: torch.Tensor) -> HostMemoryMapping:
    """Register an MF-allocated CPU tensor and record its DVA mapping."""
    if not tensor.is_cpu:
        raise RuntimeError("register_host_memory: tensor must be host (CPU) memory")
    host_ptr = tensor.data_ptr()
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes <= 0:
        raise RuntimeError("register_host_memory: tensor must be non-empty")

    mapping = _register_host_block(host_ptr, nbytes)
    with _LOCK:
        _G_MAPPINGS.append((host_ptr, nbytes, mapping))
    return mapping


# ---------------------------------------------------------------------------
# aclrt registration (SGLANG_HICACHE_HOST_MEM_BACKEND=acl)
#
# Mirrors the aclrt_aiv branch's host_memory.py (sgl-project/sglang PR
# #39548 style) call-for-call: the aclrt calls go through the ``acl.rt``
# python binding exactly as that branch does -- never ctypes or
# torch.ops.npu.  Key binding contract:
#   * ``acl_rt.host_register(host_ptr, nbytes, ACL_HOST_REGISTER_MAPPED)``
#     returns ``(dev_ptr, ret)``, NOT (ret, dev_ptr);
#   * ``acl_rt.host_get_device_pointer(host_ptr, 0)`` likewise returns
#     ``(dev_ptr, ret)`` -- borrow existing mappings (e.g. torch_npu's
#     pinned-memory allocator) instead of re-registering;
#   * registration is page-aligned (mmap.PAGESIZE); interior offsets are
#     added back to the returned device pointer;
#   * failure is soft (returns None); the caller decides whether a missing
#     mapping is fatal.  aclrtHostRegister maps an existing host range into
#     the device VA space, so acl-registered blocks coexist with MF blocks
#     in the same table and the AIV kv_exchange kernel dereferences either.
# ---------------------------------------------------------------------------

# aclrtHostRegisterType: map the host range into the device address space.
ACL_HOST_REGISTER_MAPPED = 0


def _load_acl_rt():
    import acl.rt as acl_rt

    return acl_rt


def _aligned_range(host_ptr: int, nbytes: int) -> Tuple[int, int, int]:
    """Return page-aligned ``(base, size, offset)`` for a host range."""
    page_size = mmap.PAGESIZE
    base = host_ptr - host_ptr % page_size
    offset = host_ptr - base
    size = ((offset + nbytes + page_size - 1) // page_size) * page_size
    return base, size, offset


def _get_device_pointer(acl_rt, host_ptr: int) -> Optional[int]:
    """Return an existing device mapping without taking ownership of it."""
    getter = getattr(acl_rt, "host_get_device_pointer", None)
    if getter is None:
        return None
    try:
        # NOTE: the binding returns (dev_ptr, ret), not (ret, dev_ptr).
        dev_ptr, ret = getter(host_ptr, 0)
    except Exception:  # an unregistered range is an expected miss
        return None
    if ret == 0 and dev_ptr:
        return int(dev_ptr)
    return None


def _get_active_npu_stream() -> Tuple[Any, Any]:
    """Return ``(torch.npu, current_stream)`` when NPU is initialized and not capturing."""
    try:
        npu_mod = getattr(torch, "npu", None)
        if (
            npu_mod is None
            or not npu_mod.is_available()
            or not npu_mod.is_initialized()
        ):
            return None, None
        is_capturing = getattr(npu_mod, "is_current_stream_capturing", None)
        if is_capturing is not None and is_capturing():
            return None, None
        return npu_mod, npu_mod.current_stream()
    except Exception:
        return None, None


def _record_used_stream(entry: Optional[_AclRegistration]) -> None:
    """Record the current NPU stream on an ACL entry without creating an Event.

    Because lookup_host_dva/resolve_host_dva runs before the transfer kernel is
    enqueued on the stream, recording an Event here would order before the
    kernel. Instead we remember the stream and fence it at unregister time.
    """
    if entry is None:
        return
    _, stream = _get_active_npu_stream()
    if stream is None:
        return
    stream_key = getattr(stream, "npu_stream", id(stream))
    with _LOCK:
        if entry.active:
            entry.used_streams[stream_key] = stream


def _event_done(event: Any) -> bool:
    try:
        return bool(event.query())
    except Exception:
        return True


def _sync_events(events: Dict[int, Any]) -> None:
    for ev in events.values():
        try:
            if not _event_done(ev):
                ev.synchronize()
        except Exception:
            pass


def _collect_pending_events(
    streams: Dict[int, Any],
    existing_events: Dict[int, Any],
    *,
    synchronize: bool,
) -> Dict[int, Any]:
    """Fence busy streams after queued transfers; sync when ``synchronize`` is True."""
    npu_mod, cur_stream = _get_active_npu_stream()
    if cur_stream is not None:
        streams[getattr(cur_stream, "npu_stream", id(cur_stream))] = cur_stream

    events = {k: v for k, v in existing_events.items() if not _event_done(v)}
    if synchronize:
        _sync_events(events)
        events.clear()
        for stream in streams.values():
            try:
                if not stream.query():
                    stream.synchronize()
            except Exception:
                pass
        return events

    for stream_key, stream in streams.items():
        try:
            if not stream.query():
                if npu_mod is not None:
                    ev = npu_mod.Event()
                    ev.record(stream)
                    events[stream_key] = ev
        except Exception:
            pass
    return events


def _unregister_acl_ptr(acl_rt, reg_ptr: int) -> bool:
    """Call aclrtHostUnregister on an owned base pointer; return True on success."""
    if acl_rt is None:
        return False
    try:
        ret = acl_rt.host_unregister(reg_ptr)
    except Exception as exc:  # depends on the CANN install
        logger.warning("aclrtHostUnregister unavailable: %s", exc)
        return False
    if ret != 0:
        logger.warning("aclrtHostUnregister failed for %#x: ret=%s", reg_ptr, ret)
        return False
    return True


def _ranges_overlap(start_a: int, size_a: int, start_b: int, size_b: int) -> bool:
    return start_a < start_b + size_b and start_b < start_a + size_a


def _flush_pending_acl_unregisters(
    *,
    synchronize: bool = False,
    overlap_range: Optional[Tuple[int, int]] = None,
) -> None:
    """Retry deferred unregistrations once their in-flight NPU events complete."""
    with _LOCK:
        if not _PENDING_ACL_UNREGISTERS:
            return
        pending = list(_PENDING_ACL_UNREGISTERS)
        _PENDING_ACL_UNREGISTERS.clear()

    try:
        acl_rt = _load_acl_rt()
    except Exception as exc:  # depends on the CANN install
        logger.warning("aclrtHostUnregister unavailable: %s", exc)
        acl_rt = None

    still_pending: List[_PendingAclUnregister] = []
    for item in pending:
        must_sync = synchronize and (
            overlap_range is None
            or (
                item.reg_ptr is not None
                and _ranges_overlap(
                    item.reg_ptr,
                    item.registered_nbytes,
                    overlap_range[0],
                    overlap_range[1],
                )
            )
        )
        if must_sync:
            _sync_events(item.events)
            item.events = {}
        else:
            item.events = {k: v for k, v in item.events.items() if not _event_done(v)}
            if item.events:
                still_pending.append(item)
                continue
        if item.reg_ptr is not None and not _unregister_acl_ptr(acl_rt, item.reg_ptr):
            still_pending.append(item)

    if still_pending:
        with _LOCK:
            _PENDING_ACL_UNREGISTERS.extend(still_pending)


def _find_covering_owned_acl_unlocked(
    reg_ptr: int, reg_nbytes: int
) -> Optional[Tuple[int, List[int]]]:
    reg_end = reg_ptr + reg_nbytes
    for base, info in _OWNED_ACL_REFS.items():
        if base <= reg_ptr and reg_end <= base + info[1]:
            return base, info
    return None


def _reclaim_pending_covering_acl_unlocked(
    reg_ptr: int, reg_nbytes: int
) -> Optional[Tuple[int, int, int]]:
    reg_end = reg_ptr + reg_nbytes
    for idx, item in enumerate(_PENDING_ACL_UNREGISTERS):
        if (
            item.reg_ptr is not None
            and not item.events
            and item.reg_ptr <= reg_ptr
            and reg_end <= item.reg_ptr + item.registered_nbytes
        ):
            _PENDING_ACL_UNREGISTERS.pop(idx)
            _OWNED_ACL_REFS[item.reg_ptr] = [
                1,
                item.registered_nbytes,
                item.base_dev_ptr,
            ]
            return item.reg_ptr, item.registered_nbytes, item.base_dev_ptr
    return None


def _remove_mapping_unlocked(entry: _AclRegistration) -> None:
    for idx in range(len(_G_MAPPINGS) - 1, -1, -1):
        _, _, mapping = _G_MAPPINGS[idx]
        if mapping is entry.mapping:
            _G_MAPPINGS.pop(idx)
            break
    for idx in range(len(_ACL_REGISTRATIONS) - 1, -1, -1):
        if _ACL_REGISTRATIONS[idx] is entry:
            _ACL_REGISTRATIONS.pop(idx)
            break


def _release_acl_entry(
    entry: _AclRegistration,
    *,
    storage_keepalive: Any = None,
    synchronize: bool = False,
) -> bool:
    """Detach and unregister one ACL entry; return True if it was active."""
    base_reg_nbytes = entry.registered_nbytes
    base_dev_ptr = entry.mapping.device_ptr - (
        entry.host_ptr - entry.mapping.registered_host_ptr
    )
    with _LOCK:
        if not entry.active:
            return False
        entry.active = False
        finalizer = entry.finalizer
        entry.finalizer = None
        _remove_mapping_unlocked(entry)
        if finalizer is not None:
            finalizer.detach()
        if not entry.mapping.owned:
            return True
        reg_ptr = entry.mapping.registered_host_ptr
        streams = dict(entry.used_streams)
        existing_events = dict(entry.inflight_events)
        entry.used_streams.clear()
        entry.inflight_events.clear()
        ref_info = _OWNED_ACL_REFS.get(reg_ptr)
        still_referenced = False
        if ref_info is not None:
            base_reg_nbytes = ref_info[1]
            base_dev_ptr = ref_info[2]
            ref_info[0] -= 1
            if ref_info[0] > 0:
                still_referenced = True
            else:
                del _OWNED_ACL_REFS[reg_ptr]

    events = _collect_pending_events(streams, existing_events, synchronize=synchronize)
    if still_referenced:
        if events:
            with _LOCK:
                _PENDING_ACL_UNREGISTERS.append(
                    _PendingAclUnregister(
                        reg_ptr=None,
                        registered_nbytes=0,
                        base_dev_ptr=0,
                        events=events,
                        keepalive=storage_keepalive,
                    )
                )
        return True

    if events:
        with _LOCK:
            _PENDING_ACL_UNREGISTERS.append(
                _PendingAclUnregister(
                    reg_ptr=reg_ptr,
                    registered_nbytes=base_reg_nbytes,
                    base_dev_ptr=base_dev_ptr,
                    events=events,
                    keepalive=storage_keepalive,
                )
            )
        return True

    try:
        acl_rt = _load_acl_rt()
    except Exception as exc:  # depends on the CANN install
        logger.warning("aclrtHostUnregister unavailable: %s", exc)
        acl_rt = None

    if not _unregister_acl_ptr(acl_rt, reg_ptr):
        with _LOCK:
            _PENDING_ACL_UNREGISTERS.append(
                _PendingAclUnregister(
                    reg_ptr=reg_ptr,
                    registered_nbytes=base_reg_nbytes,
                    base_dev_ptr=base_dev_ptr,
                    events={},
                    keepalive=storage_keepalive,
                )
            )
    return True


def _on_acl_storage_finalized(entry: _AclRegistration) -> None:
    _release_acl_entry(entry, storage_keepalive=None, synchronize=True)


def _register_acl_host_block(host_ptr: int, nbytes: int) -> Optional[HostMemoryMapping]:
    """Map ``[host_ptr, host_ptr + nbytes)`` into the device address space.

    Existing mappings (including mappings owned by torch_npu's pinned-memory
    allocator) are borrowed and must not be unregistered here.  New mappings
    are page-aligned to satisfy ``aclrtHostRegister`` and marked as owned.
    Returns None on failure; the caller decides whether that is fatal.
    """
    if host_ptr <= 0 or nbytes <= 0:
        return None
    _flush_pending_acl_unregisters(synchronize=False)
    registered_host_ptr, registered_nbytes, offset = _aligned_range(host_ptr, nbytes)
    with _LOCK:
        has_pending_overlap = any(
            item.reg_ptr is not None
            and _ranges_overlap(
                item.reg_ptr,
                item.registered_nbytes,
                registered_host_ptr,
                registered_nbytes,
            )
            for item in _PENDING_ACL_UNREGISTERS
        )
    if has_pending_overlap:
        _flush_pending_acl_unregisters(
            synchronize=True,
            overlap_range=(registered_host_ptr, registered_nbytes),
        )

    with _LOCK:
        covering = _find_covering_owned_acl_unlocked(
            registered_host_ptr, registered_nbytes
        )
        if covering is not None:
            base, info = covering
            info[0] += 1
            return HostMemoryMapping(
                device_ptr=info[2] + (host_ptr - base),
                registered_host_ptr=base,
                owned=True,
                kind="acl",
            )
        reclaimed = _reclaim_pending_covering_acl_unlocked(
            registered_host_ptr, registered_nbytes
        )
        if reclaimed is not None:
            base, _, base_dev_ptr = reclaimed
            return HostMemoryMapping(
                device_ptr=base_dev_ptr + (host_ptr - base),
                registered_host_ptr=base,
                owned=True,
                kind="acl",
            )

    try:
        acl_rt = _load_acl_rt()

        existing_ptr = _get_device_pointer(acl_rt, registered_host_ptr)
        if existing_ptr is not None:
            logger.info(
                "Using an existing host-memory device mapping: host=%#x -> device=%#x",
                registered_host_ptr,
                existing_ptr,
            )
            return HostMemoryMapping(
                device_ptr=existing_ptr + offset,
                registered_host_ptr=registered_host_ptr,
                owned=False,
                kind="acl",
            )

        # NOTE: the binding returns (dev_ptr, ret), not (ret, dev_ptr).
        dev_ptr, ret = acl_rt.host_register(
            registered_host_ptr, registered_nbytes, ACL_HOST_REGISTER_MAPPED
        )
    except Exception as exc:  # depends on the CANN install
        logger.warning("aclrtHostRegister unavailable: %s", exc)
        return None
    if ret != 0 or not dev_ptr:
        # Another component may have registered the range between the lookup
        # and the register call. Query once more and borrow that mapping if
        # present.
        existing_ptr = _get_device_pointer(acl_rt, registered_host_ptr)
        if existing_ptr is not None:
            return HostMemoryMapping(
                device_ptr=existing_ptr + offset,
                registered_host_ptr=registered_host_ptr,
                owned=False,
                kind="acl",
            )
        logger.warning(
            "aclrtHostRegister failed for %#x (%d bytes): ret=%s",
            registered_host_ptr,
            registered_nbytes,
            ret,
        )
        return None
    logger.info(
        "Mapped %d bytes of host memory for device access: host=%#x -> device=%#x",
        registered_nbytes,
        registered_host_ptr,
        dev_ptr,
    )
    with _LOCK:
        _OWNED_ACL_REFS[registered_host_ptr] = [1, registered_nbytes, int(dev_ptr)]
    return HostMemoryMapping(
        device_ptr=int(dev_ptr) + offset,
        registered_host_ptr=registered_host_ptr,
        owned=True,
        kind="acl",
    )


def register_acl_host_memory(tensor: torch.Tensor) -> HostMemoryMapping:
    """Register a plain CPU tensor via aclrtHostRegister (acl backend).

    Unlike the memfabric provider this accepts any host tensor (e.g. a
    pageable torch.empty block allocated by alloc_with_acl in SGLang); the
    runtime pins and maps the range, and the AIV kv_exchange kernel
    dereferences the returned device pointer directly.  A failed mapping is
    fatal here: the host pool would otherwise look registered while AIV
    transfers read stale data.
    """
    if not tensor.is_cpu:
        raise RuntimeError("register_acl_host_memory: tensor must be host (CPU) memory")
    host_ptr = tensor.data_ptr()
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes <= 0:
        raise RuntimeError("register_acl_host_memory: tensor must be non-empty")

    mapping = _register_acl_host_block(host_ptr, nbytes)
    if mapping is None:
        raise RuntimeError(
            f"aclrtHostRegister failed for {hex(host_ptr)} ({nbytes} bytes); "
            "host memory is not device-mapped and transfers would read "
            "stale data"
        )
    _, registered_nbytes, _ = _aligned_range(host_ptr, nbytes)
    entry = _AclRegistration(
        host_ptr=host_ptr,
        nbytes=nbytes,
        registered_nbytes=registered_nbytes,
        mapping=mapping,
    )
    storage = tensor.untyped_storage()
    try:
        entry.storage_ref = weakref.ref(storage)
        entry.finalizer = weakref.finalize(storage, _on_acl_storage_finalized, entry)
    except TypeError:
        entry.finalizer = weakref.finalize(tensor, _on_acl_storage_finalized, entry)
    # Interior views resolve against the tensor base pointer through the
    # table, so store the tensor range, not the page-aligned range.
    with _LOCK:
        _G_MAPPINGS.append((host_ptr, nbytes, mapping))
        _ACL_REGISTRATIONS.append(entry)
    return mapping


def unregister_acl_host_memory(tensor: torch.Tensor) -> bool:
    """Unregister a previously ACL-registered CPU tensor and drop its mapping.

    Safe to call on interior views (no-op), borrowed mappings (drops the table
    entry without calling aclrtHostUnregister), or already-unregistered tensors.
    If an async NPU transfer is still in flight or aclrtHostUnregister fails,
    the underlying storage is kept alive until unregistration completes.
    """
    if not tensor.is_cpu:
        return False
    host_ptr = tensor.data_ptr()
    nbytes = tensor.numel() * tensor.element_size()
    storage = tensor.untyped_storage()
    target_entry: Optional[_AclRegistration] = None
    with _LOCK:
        for entry in reversed(_ACL_REGISTRATIONS):
            if entry.active and entry.host_ptr == host_ptr and entry.nbytes == nbytes:
                target_entry = entry
                break
    if target_entry is None:
        _flush_pending_acl_unregisters(synchronize=False)
        return False
    _flush_pending_acl_unregisters(synchronize=False)
    return _release_acl_entry(
        target_entry, storage_keepalive=storage, synchronize=False
    )


def lookup_host_dva(tensor: torch.Tensor) -> int:
    """Resolve a registered MF host tensor (or interior view) to its DVA.

    Returns 0 when the tensor does not fall into any registered block; there
    is no fallback because the caller decides how to handle unregistered
    memory (e.g. resolve through ``get_dva`` on the Offload instance).
    """
    host_ptr = tensor.data_ptr() if tensor.is_cpu else 0
    mapping, reg_ptr, acl_entry = _lookup_mapping_entry(host_ptr)
    if mapping is None:
        return 0
    _record_used_stream(acl_entry)
    return int(mapping.device_ptr + (host_ptr - reg_ptr))


def resolve_host_dva(tensor: torch.Tensor) -> int:
    """Resolve a registered host tensor (or interior view) to its DVA.

    Unlike lookup_host_dva, unregistered CPU memory is an error: AIV
    kv_exchange kernels can only de-reference host virtual addresses mapped
    into the device VA space (MemFabric or aclrt registration), so there is
    no fallback.
    """
    dva = lookup_host_dva(tensor)
    if not dva:
        raise RuntimeError(
            "Host memory is not registered; call register_host_memory "
            "(MemFabric pool.empty) or register_acl_host_memory "
            "(aclrt) with the host tensor before transfer"
        )
    return dva


def _cleanup_acl_mappings(*, synchronize: bool = True) -> None:
    """Unregister all active and pending owned ACL mappings."""
    with _LOCK:
        entries = [e for e in _ACL_REGISTRATIONS if e.active]
    for entry in entries:
        storage = entry.storage_ref() if entry.storage_ref is not None else None
        _release_acl_entry(entry, storage_keepalive=storage, synchronize=synchronize)
    _flush_pending_acl_unregisters(synchronize=synchronize)


def uninitialize_host_memory() -> None:
    """Release every owned mapping and invalidate the mapping table."""
    global _MF_POOL
    _cleanup_acl_mappings(synchronize=True)
    with _LOCK:
        has_mf = any(mapping.kind == "memfabric" for _, _, mapping in _G_MAPPINGS)
    try:
        if has_mf:
            _uninitialize_memfabric()
    finally:
        with _LOCK:
            _G_MAPPINGS.clear()
            _ACL_REGISTRATIONS.clear()
            # Drop the published pool so a later register/lookup cannot reach a
            # stale, uninitialized Offload instance.
            _MF_POOL = None


def _atexit_cleanup() -> None:
    try:
        if _ACL_REGISTRATIONS or _PENDING_ACL_UNREGISTERS:
            _cleanup_acl_mappings(synchronize=True)
    except Exception:
        pass


atexit.register(_atexit_cleanup)
