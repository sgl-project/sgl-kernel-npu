import ctypes
import logging
import os
from contextlib import contextmanager
from typing import Optional
from weakref import WeakValueDictionary

import torch
import torch_npu

from .binary_wrapper import BinaryWrapper
from .hooks.base import HookMode, HookUtilBase

logger = logging.getLogger(__name__)

_TAG_DEFAULT = "default"


class TorchMemorySaver:
    def __init__(self):
        self._impl_ctor_kwargs = {}
        self._impl: Optional[_TorchMemorySaverImpl] = None

    @contextmanager
    def region(self, tag: str = _TAG_DEFAULT, enable_cpu_backup: bool = False):
        """Context manager for memory saving with optional tag"""
        self._ensure_initialized()
        with self._impl.region(tag=tag, enable_cpu_backup=enable_cpu_backup):
            yield

    @contextmanager
    def cuda_graph(
        self,
        cuda_graph,
        pool=None,
        stream=None,
        capture_error_mode="global",
        tag: str = _TAG_DEFAULT,
        enable_cpu_backup: bool = False,
        auto_dispatch_capture: bool = False,
    ):
        """Similar to `torch.cuda.graph`, but ensures memory in it to be pauseable."""
        self._ensure_initialized()
        with self._impl.cuda_graph(
            cuda_graph=cuda_graph,
            pool=pool,
            stream=stream,
            capture_error_mode=capture_error_mode,
            tag=tag,
            enable_cpu_backup=enable_cpu_backup,
            auto_dispatch_capture=auto_dispatch_capture,
        ):
            yield

    @contextmanager
    def disable(self):
        self._ensure_initialized()
        with self._impl.disable():
            yield

    def pause(self, tag: Optional[str] = None):
        """Pause memory for specific tag or all memory if tag is None"""
        self._ensure_initialized()
        self._impl.pause(tag=tag)

    def resume(self, tag: Optional[str] = None):
        """Resume memory for specific tag or all memory if tag is None"""
        self._ensure_initialized()
        self._impl.resume(tag=tag)

    # for compatibility
    @property
    def enabled(self):
        return True

    @property
    def hook_mode(self):
        raise AttributeError

    @hook_mode.setter
    def hook_mode(self, hook_mode: HookMode):
        assert (
            self._impl_ctor_kwargs is not None
        ), "Cannot configure after initialization"
        self._impl_ctor_kwargs["hook_mode"] = hook_mode

    def _ensure_initialized(self):
        if self._impl is not None:
            return
        self._impl = _TorchMemorySaverImpl(**self._impl_ctor_kwargs)
        del self._impl_ctor_kwargs


class _TorchMemorySaverImpl:
    def __init__(self, hook_mode: HookMode = None):
        if hook_mode is None:
            hook_mode = os.environ.get("TMS_HOOK_MODE", "torch")
        self._hook_mode = hook_mode
        self._hook_util = HookUtilBase.create(hook_mode=hook_mode)
        self._binary_wrapper = BinaryWrapper(
            path_binary=self._hook_util.get_path_binary()
        )
        self._mem_pool = torch.npu.MemPool(allocator=self._hook_util.get_allocator())
        self._graph_pools = WeakValueDictionary()
        _sanity_checks()

    @contextmanager
    def region(self, tag: str, enable_cpu_backup: bool):
        with torch.npu.use_mem_pool(self._mem_pool):
            with self._with_region_config(tag=tag, enable_cpu_backup=enable_cpu_backup):
                yield

    @contextmanager
    def cuda_graph(
        self,
        cuda_graph,
        pool,
        stream,
        capture_error_mode,
        tag: str,
        enable_cpu_backup: bool,
        auto_dispatch_capture: bool = False,
    ):
        if self._hook_mode == "torch":
            # Share only across graphs that explicitly share a pool and backup
            # policy. Never reuse cached weight or KV blocks for graph scratch.
            key = (torch.npu.current_device(), pool, tag, enable_cpu_backup)
            graph_pool = self._graph_pools.get(key) if pool is not None else None
            if graph_pool is None:
                graph_pool = torch.npu.MemPool(allocator=self._hook_util.get_allocator())
                if pool is not None:
                    self._graph_pools[key] = graph_pool
            # Keep the pool alive until the last graph using it is destroyed.
            cuda_graph._tms_pool = graph_pool

        with torch.npu.graph(
            cuda_graph,
            pool=pool,
            stream=stream,
            capture_error_mode=capture_error_mode,
            auto_dispatch_capture=auto_dispatch_capture,
        ):
            # The innermost allocation scope wins during NPU graph capture.
            with self._with_region_config(tag=tag, enable_cpu_backup=enable_cpu_backup):
                if self._hook_mode == "torch":
                    with torch.npu.use_mem_pool(graph_pool):
                        yield
                else:
                    yield

    @contextmanager
    def _with_region_config(self, tag: str, enable_cpu_backup: bool):
        assert not self._binary_wrapper.cdll.tms_get_interesting_region()
        self._binary_wrapper.set_config(
            tag=tag, interesting_region=True, enable_cpu_backup=enable_cpu_backup
        )
        try:
            yield
        finally:
            assert self._binary_wrapper.cdll.tms_get_interesting_region()
            self._binary_wrapper.set_config(
                tag=_TAG_DEFAULT, interesting_region=False, enable_cpu_backup=False
            )

    @contextmanager
    def disable(self, dispose_mem_pool_after_use: bool = True):
        if not dispose_mem_pool_after_use:
            raise ValueError("Only dispose_mem_pool_after_use=True is supported now")
        if not self._binary_wrapper.cdll.tms_get_interesting_region():
            raise RuntimeError("disable() should be called only when tms is active")

        self._binary_wrapper.cdll.tms_set_interesting_region(False)
        try:
            # Affected by the memory allocation mechanism of torch_npu, a new mempool must be adopted.
            # Otherwise, paused virtual addresses may be reused, causing memory conflicts and trigger errors.
            pool = torch.npu.MemPool()
            with torch.npu.use_mem_pool(pool):
                yield

            torch.npu.synchronize()
            # Note that this operation does not release the device memory immediately. The memory will
            # only be released after the memory region is resumed and empty_cache() is invoked.
            torch_npu._C._npu_releasePool(torch.npu.current_device(), pool.id)
            del pool
        finally:
            self._binary_wrapper.cdll.tms_set_interesting_region(True)

    def pause(self, tag: Optional[str]):
        tag_bytes = tag.encode("utf-8") if tag else None
        self._binary_wrapper.cdll.tms_pause(tag_bytes)

    def resume(self, tag: Optional[str]):
        tag_bytes = tag.encode("utf-8") if tag else None
        self._binary_wrapper.cdll.tms_resume(tag_bytes)


def _sanity_checks():
    if "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        raise RuntimeError(
            "TorchMemorySaver is disabled for the current process because expandable_segments is not supported yet."
        )
