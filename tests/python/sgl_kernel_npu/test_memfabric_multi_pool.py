"""CPU tests for the MemFabric Python registry and transfer dispatch."""

import importlib
import sys
import unittest
from contextlib import ExitStack, nullcontext
from math import prod
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

_CPU = SimpleNamespace(type="cpu")
_NPU = SimpleNamespace(type="npu")
_SHAPE = (1, 1, 1, 1, 8)


def _tensor(ptr, *, device=_CPU, shape=_SHAPE, dtype="uint8"):
    tensor = SimpleNamespace(
        data_ptr=lambda: ptr,
        device=device,
        dtype=dtype,
        element_size=lambda: 1,
        is_cpu=device is _CPU,
        ndim=len(shape),
        numel=lambda: prod(shape),
        shape=shape,
        stride=lambda dim: prod(shape[dim + 1 :]),
    )
    tensor.contiguous = lambda: tensor
    return tensor


def _pool(offset):
    return Mock(
        host_register=Mock(return_value=0),
        host_get_device_pointer=Mock(side_effect=lambda ptr: ptr + offset),
    )


class TestMemFabricMultiPool(unittest.TestCase):
    def setUp(self):
        self.context = ExitStack()
        self.addCleanup(self.context.close)
        # Load the actual Python implementations without the package initializer,
        # which imports torch_npu and the compiled Ascend library.
        package = ModuleType("_test_memfabric")
        package.__path__ = [
            str(
                Path(__file__).resolve().parents[3]
                / "python/sgl_kernel_npu/sgl_kernel_npu/operators/mem_cache/memfabric"
            )
        ]
        self.kv_directions = ModuleType("_test_memfabric.kv_transfer")
        self.kv_directions.H2D, self.kv_directions.D2H = 1, 2

        self.kv_exchange = Mock()
        torch = ModuleType("torch")
        torch.Tensor = object
        torch.int64 = "int64"
        torch.npu = SimpleNamespace(
            device=lambda _: nullcontext(), is_current_stream_capturing=lambda: False
        )
        torch.ops = SimpleNamespace(npu=SimpleNamespace(kv_exchange=self.kv_exchange))
        self.context.enter_context(
            patch.dict(
                sys.modules,
                {
                    package.__name__: package,
                    self.kv_directions.__name__: self.kv_directions,
                    "torch": torch,
                },
            )
        )
        self.host_memory = importlib.import_module("_test_memfabric.host_memory")
        self.transfer_impl = importlib.import_module("_test_memfabric.kv_transfer_impl")
        self.submit = Mock()
        self.context.enter_context(
            patch.object(
                self.transfer_impl, "_get_aicpu_submit", return_value=self.submit
            )
        )

    def _transfer(self, host_k, *, host_v=None, direction=None, backend="auto"):
        indices = _tensor(1, device=_NPU, shape=(1,), dtype="int64")
        device_v = _tensor(2, device=_NPU, shape=_SHAPE if host_v is not None else (0,))
        self.transfer_impl.transfer_kv(
            indices,
            indices,
            _tensor(3, device=_NPU),
            host_k,
            device_v,
            host_v if host_v is not None else _tensor(0, shape=(0,)),
            page_size=1,
            host_layout="page_first",
            direction=self.kv_directions.H2D if direction is None else direction,
            kv_layers=(0, 0, 1),
            index_layers=(0, 0, 0),
            backend=backend,
        )

    def test_explicit_owners_route_interior_views_and_cleanup_once(self):
        first = _pool(0x4000)
        second = _pool(0x8000)
        register = self.host_memory.register_host_memory_for_pool
        register(_tensor(0x1000, shape=(2, 1, 1, 1, 8)), first)
        register(_tensor(0x2000, shape=(2, 1, 1, 1, 8)), second)
        register(_tensor(0x3000), first)

        self.assertIsNone(self.host_memory.get_memfabric_pool())
        self.assertEqual(
            [call.args[0] for call in first.host_register.call_args_list],
            [0x1000, 0x3000],
        )
        self.assertEqual(
            [call.args[0] for call in first.host_get_device_pointer.call_args_list],
            [0x1000, 0x3000],
        )
        second.host_register.assert_called_once_with(0x2000)
        second.host_get_device_pointer.assert_called_once_with(0x2000)

        view_a, view_b = _tensor(0x1008), _tensor(0x2008)
        self._transfer(view_a, host_v=_tensor(0x3000))
        self._transfer(view_b)
        self.assertEqual(
            [call.args[0] for call in self.submit.call_args_list],
            [first.sparse_copy, second.sparse_copy],
        )

        self._transfer(view_a, host_v=view_b, direction=self.kv_directions.D2H)
        self.kv_exchange.assert_called_once()
        self.assertEqual(self.kv_exchange.call_args.args[4], [0x5008, 0xA008])

        self.host_memory.uninitialize_host_memory()
        self.host_memory.uninitialize_host_memory()
        first.uninitialize.assert_called_once_with()
        second.uninitialize.assert_called_once_with()
        self.assertEqual(self.host_memory.lookup_host_dva(view_a), 0)
        self.assertEqual(self.host_memory.lookup_host_dva(view_b), 0)

    def test_duplicate_and_overlapping_registrations(self):
        first, second = _pool(0x4000), _pool(0x8000)
        register = self.host_memory.register_host_memory_for_pool
        self.host_memory.set_memfabric_pool(first)
        mapping = self.host_memory.register_host_memory(_tensor(0x1000))
        self.assertIs(register(_tensor(0x1000), first), mapping)
        first.host_register.assert_called_once_with(0x1000)
        self.assertEqual(len(self.host_memory._G_MAPPINGS), 1)

        # Each tensor spans eight bytes. Check both edges and an exact overlap.
        for addr in (0x0FFC, 0x1000, 0x1004):
            with self.subTest(addr=addr), self.assertRaisesRegex(ValueError, "overlap"):
                register(_tensor(addr), second)
        second.host_register.assert_not_called()
        register(_tensor(0x1008), second)
        self.assertEqual(self.host_memory.resolve_host_dva(_tensor(0x1000)), 0x5000)
        self.assertEqual(self.host_memory.resolve_host_dva(_tensor(0x1008)), 0x9008)

    def test_explicit_aicpu_rejects_partial_registration(self):
        pool = _pool(0x4000)
        self.host_memory.set_memfabric_pool(pool)
        self.host_memory.register_host_memory(_tensor(0x1000))
        with (
            patch.dict("os.environ", SGLANG_HICACHE_HOST_MEM_BACKEND="memfabric"),
            self.assertRaisesRegex(ValueError, "registered"),
        ):
            self._transfer(
                _tensor(0x1000), host_v=_tensor(0x2000), backend="memfabric_aicpu"
            )
        self.submit.assert_not_called()

    def test_aicpu_rejects_components_from_different_pools(self):
        first, second = _pool(0x4000), _pool(0x8000)
        host_k, host_v = _tensor(0x1000), _tensor(0x2000)
        self.host_memory.register_host_memory_for_pool(host_k, first)
        self.host_memory.register_host_memory_for_pool(host_v, second)

        with self.assertRaisesRegex((RuntimeError, ValueError), "pool|owner"):
            self._transfer(host_k, host_v=host_v)
        self.submit.assert_not_called()

    def test_cleanup_releases_remaining_owners_after_an_error(self):
        first, second = _pool(0x4000), _pool(0x8000)
        first.uninitialize.side_effect = RuntimeError("teardown failed")
        host_a, host_b = _tensor(0x1000), _tensor(0x2000)
        self.host_memory.register_host_memory_for_pool(host_a, first)
        self.host_memory.register_host_memory_for_pool(host_b, second)

        with self.assertRaisesRegex(RuntimeError, "teardown failed"):
            self.host_memory.uninitialize_host_memory()
        self.host_memory.uninitialize_host_memory()

        first.uninitialize.assert_called_once_with()
        second.uninitialize.assert_called_once_with()
        self.assertEqual(self.host_memory.lookup_host_dva(host_a), 0)
        self.assertEqual(self.host_memory.lookup_host_dva(host_b), 0)

    def test_legacy_published_pool_coexists_with_explicit_owner(self):
        legacy, explicit = _pool(0x4000), _pool(0x8000)
        self.host_memory.set_memfabric_pool(legacy)
        host_a, host_b = _tensor(0x1000), _tensor(0x2000)
        mapping = self.host_memory.register_host_memory(host_a)
        self.host_memory.register_host_memory_for_pool(host_b, explicit)

        self.assertEqual(tuple(mapping), (0x5000, 0x1000, True, "memfabric"))

        self.assertIs(self.host_memory.get_memfabric_pool(), legacy)
        self._transfer(host_a)
        self._transfer(host_b)
        self.assertEqual(
            [call.args[0] for call in self.submit.call_args_list],
            [legacy.sparse_copy, explicit.sparse_copy],
        )
        self.host_memory.uninitialize_host_memory()
        legacy.uninitialize.assert_called_once_with()
        explicit.uninitialize.assert_called_once_with()

    def _register_acl(self, host):
        acl = Mock(
            host_get_device_pointer=Mock(return_value=(0, 1)),
            host_register=Mock(return_value=(0x4000, 0)),
            host_unregister=Mock(return_value=0),
        )
        self.context.enter_context(
            patch.object(self.host_memory, "_load_acl_rt", return_value=acl)
        )
        self.host_memory.register_acl_host_memory(host)
        return acl

    def test_auto_rejects_mixed_registrations_in_either_order(self):
        acl, mf = _tensor(0x1000), _tensor(0x2000)
        self._register_acl(acl)
        self.host_memory.register_host_memory_for_pool(mf, _pool(0x4000))
        for k, v in ((acl, mf), (mf, acl)):
            with self.subTest(k=k.data_ptr()), self.assertRaisesRegex(
                ValueError, "ACL"
            ):
                self._transfer(k, host_v=v)
        self.submit.assert_not_called()
        self.kv_exchange.assert_not_called()

    def test_acl_registration_still_uses_aiv(self):
        host = _tensor(0x1000)
        acl = self._register_acl(host)
        self._transfer(host)

        self.submit.assert_not_called()
        self.assertEqual(self.kv_exchange.call_args.args[4], [0x4000])
        self.host_memory.uninitialize_host_memory()
        acl.host_unregister.assert_called_once_with(0x1000)

    def test_legacy_explicit_aicpu_still_accepts_unregistered_buffers(self):
        legacy = _pool(0x4000)
        self.host_memory.set_memfabric_pool(legacy)

        with patch.dict("os.environ", {"SGLANG_HICACHE_HOST_MEM_BACKEND": "memfabric"}):
            self._transfer(_tensor(0x1000), backend="memfabric_aicpu")

        self.assertEqual(self.submit.call_args.args[0], legacy.sparse_copy)
        legacy.host_register.assert_not_called()

    def test_legacy_module_fallback_still_registers_transfers_and_cleans_up(self):
        legacy = _pool(0x4000)
        memfabric_hybrid = ModuleType("memfabric_hybrid")
        memfabric_hybrid.offload = legacy
        self.context.enter_context(
            patch.dict(sys.modules, {"memfabric_hybrid": memfabric_hybrid})
        )

        host = _tensor(0x1000)
        self.host_memory.register_host_memory(host)
        self._transfer(host)
        legacy.host_register.assert_called_once_with(0x1000)
        legacy.host_get_device_pointer.assert_called_once_with(0x1000)
        self.assertEqual(self.submit.call_args.args[0], legacy.sparse_copy)

        self.host_memory.uninitialize_host_memory()
        legacy.uninitialize.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
