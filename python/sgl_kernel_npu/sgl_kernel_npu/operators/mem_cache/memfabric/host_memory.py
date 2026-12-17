"""Registered host-memory device-address table for the AIV kv_exchange kernel.

Two registration providers map host DRAM into the device VA space, selected
by SGLANG_HICACHE_HOST_MEM_BACKEND in the SGLang process:

- ``memfabric``: register each block allocated with ``pool.empty`` using
  :func:`register_host_memory_for_pool` and its owning Offload instance.
  Callers that publish a default instance via :func:`set_memfabric_pool`
  can continue using :func:`register_host_memory`.
- ``acl``: plain pageable host tensors (torch.empty) are registered with
  the standard CANN runtime ``aclrtHostRegister(ACL_HOST_REGISTER_MAPPED)``,
  which returns the NPU-accessible device pointer directly; see
  :meth:`register_acl_host_memory`.

Both providers record into the same table so the AIV kv_exchange kernel
resolves interior tensor views of either kind of block by byte offset.
"""

import logging
from threading import Lock
from typing import NamedTuple, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


class HostMemoryMapping(NamedTuple):
    """Device-visible mapping of one registered host block."""

    device_ptr: int
    registered_host_ptr: int
    owned: bool
    # "memfabric" (offload.host_register) or "acl" (aclrtHostRegister).
    kind: str = "memfabric"


class _RegisteredHostBlock(NamedTuple):
    host_ptr: int
    nbytes: int
    mapping: HostMemoryMapping
    pool: Optional[object] = None

    def device_address(self, host_ptr: int) -> int:
        return int(self.mapping.device_ptr + (host_ptr - self.host_ptr))


_G_MAPPINGS: list[_RegisteredHostBlock] = []
_mf_registration_lock = Lock()


def _lookup_mapping(host_ptr: int) -> Optional[_RegisteredHostBlock]:
    if host_ptr:
        for block in reversed(_G_MAPPINGS):
            if block.host_ptr <= host_ptr < block.host_ptr + block.nbytes:
                return block
    return None


def _load_offload():
    from memfabric_hybrid import offload

    return offload


# Default Offload owner for the legacy registration API. Explicit registration
# does not change this default.
_MF_POOL = None


def set_memfabric_pool(pool) -> None:
    """Publish the default MemFabric Offload instance."""
    global _MF_POOL
    _MF_POOL = pool


def get_memfabric_pool():
    """Return the published default Offload instance."""
    return _MF_POOL


def _register_host_block(host_ptr: int, nbytes: int, pool) -> _RegisteredHostBlock:
    """Register one MF-allocated block and record its owner and DVA.

    The pool must provide host_register() and host_get_device_pointer().
    """
    if host_ptr <= 0 or nbytes <= 0:
        raise ValueError(
            f"host_ptr and nbytes must be positive, got {host_ptr}, {nbytes}"
        )

    register = getattr(pool, "host_register", None)
    if register is None:
        raise RuntimeError(
            "memfabric host_register is only available on an Offload "
            "instance in this build; call set_memfabric_pool(pool) or "
            "register_host_memory_for_pool(tensor, pool) after pool.initialize"
        )

    ret = int(register(host_ptr))
    if ret != 0:
        raise RuntimeError(
            f"MF host_register failed for {hex(host_ptr)} "
            f"({nbytes} bytes): ret={ret}; allocate the tensor with "
            "pool.empty before registering it"
        )
    get_device_pointer = getattr(pool, "host_get_device_pointer", None)
    device_ptr = int(get_device_pointer(host_ptr)) if get_device_pointer else 0
    if not device_ptr:
        raise RuntimeError(
            f"MF host_get_device_pointer failed for registered host block {hex(host_ptr)}"
        )
    mapping = HostMemoryMapping(
        device_ptr=device_ptr, registered_host_ptr=host_ptr, owned=True
    )
    return _RegisteredHostBlock(host_ptr, nbytes, mapping, pool)


def register_host_memory(tensor: torch.Tensor) -> HostMemoryMapping:
    """Register a CPU tensor allocated by the default MemFabric pool."""
    return _register_host_memory(tensor, _MF_POOL)


def register_host_memory_for_pool(tensor: torch.Tensor, pool) -> HostMemoryMapping:
    """Register a CPU tensor with its owning MemFabric Offload instance."""
    if pool is None:
        raise ValueError("register_host_memory_for_pool requires an Offload instance")
    return _register_host_memory(tensor, pool)


def _register_host_memory(tensor: torch.Tensor, pool) -> HostMemoryMapping:
    if not tensor.is_cpu:
        raise RuntimeError("register_host_memory: tensor must be host (CPU) memory")
    host_ptr = tensor.data_ptr()
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes <= 0:
        raise RuntimeError("register_host_memory: tensor must be non-empty")

    if pool is None:
        pool = _load_offload()

    # MF releases the GIL during registration. Keep the check and insert atomic.
    end = host_ptr + nbytes
    with _mf_registration_lock:
        for block in _G_MAPPINGS:
            if block.pool is None:
                continue
            if block.host_ptr >= end or block.host_ptr + block.nbytes <= host_ptr:
                continue
            if block.pool is not pool:
                raise ValueError("Host range overlaps another MemFabric pool")
            if block.host_ptr == host_ptr and block.nbytes == nbytes:
                return block.mapping

        block = _register_host_block(host_ptr, nbytes, pool)
        _G_MAPPINGS.append(block)
        return block.mapping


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

import mmap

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


def _register_acl_host_block(host_ptr: int, nbytes: int) -> Optional[HostMemoryMapping]:
    """Map ``[host_ptr, host_ptr + nbytes)`` into the device address space.

    Existing mappings (including mappings owned by torch_npu's pinned-memory
    allocator) are borrowed and must not be unregistered here.  New mappings
    are page-aligned to satisfy ``aclrtHostRegister`` and marked as owned.
    Returns None on failure; the caller decides whether that is fatal.
    """
    if host_ptr <= 0 or nbytes <= 0:
        return None
    registered_host_ptr, registered_nbytes, offset = _aligned_range(host_ptr, nbytes)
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
    # Interior views resolve against the tensor base pointer through the
    # table, so store the tensor range, not the page-aligned range.
    _G_MAPPINGS.append(_RegisteredHostBlock(host_ptr, nbytes, mapping))
    return mapping


def lookup_host_dva(tensor: torch.Tensor) -> int:
    """Resolve a registered MF host tensor (or interior view) to its DVA.

    Returns 0 when the tensor does not fall into any registered block; there
    is no fallback because the caller decides how to handle unregistered
    memory (e.g. resolve through ``get_dva`` on the Offload instance).
    """
    host_ptr = tensor.data_ptr() if tensor.is_cpu else 0
    block = _lookup_mapping(host_ptr)
    if block is None:
        return 0
    return block.device_address(host_ptr)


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


def uninitialize_host_memory() -> None:
    """Release the mappings after their users have finished all transfers."""
    global _MF_POOL
    acl_mappings = [
        block.mapping for block in _G_MAPPINGS if block.mapping.kind == "acl"
    ]
    if acl_mappings:
        try:
            acl_rt = _load_acl_rt()
        except Exception as exc:  # depends on the CANN install
            logger.warning("aclrtHostUnregister unavailable: %s", exc)
            acl_rt = None
        if acl_rt is not None:
            for mapping in acl_mappings:
                # Borrowed mappings (e.g. torch_npu pinned-memory allocator
                # registrations) are left untouched; only owned ones go.
                if not mapping.owned:
                    continue
                try:
                    ret = acl_rt.host_unregister(mapping.registered_host_ptr)
                except Exception as exc:  # depends on the CANN install
                    logger.warning("aclrtHostUnregister unavailable: %s", exc)
                    continue
                if ret != 0:
                    logger.warning(
                        "aclrtHostUnregister failed for %#x: ret=%s",
                        mapping.registered_host_ptr,
                        ret,
                    )
    pools = {
        id(block.pool): block.pool for block in _G_MAPPINGS if block.pool is not None
    }
    first_error = None
    try:
        for pool in pools.values():
            try:
                pool.uninitialize()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
    finally:
        _G_MAPPINGS.clear()
        _MF_POOL = None
