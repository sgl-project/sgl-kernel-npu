"""Numerical tests for the Arch22 Ascend C DSV4.1 prolog."""

import unittest
from importlib import import_module
from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_npu
from sgl_kernel_npu.implementation.torch_native.attention.dsv41_mla_prolog import (
    _store_kv,
)
from sgl_kernel_npu.operators.attention import dsv41_mla_prolog
from sgl_kernel_npu.operators.attention.dsv41_mla_prolog import (
    _fake_prolog,
    load_dsv41_mla_prolog,
)

_DEVICE = "npu"
_EPS = 1e-6


def _norm(x, weight):
    x = x.float()
    return (
        x * torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS) * weight
    ).bfloat16()


def _rope(x, cos, sin):
    tail = x[..., 448:].float()
    pairs = tail.unflatten(-1, (32, 2))
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return torch.cat((x[..., :448], (tail * cos + rotated * sin).bfloat16()), dim=-1)


class TestDSV41PrologSchema(unittest.TestCase):
    def test_weight_layout_dispatch(self):
        module = import_module("sgl_kernel_npu.operators.attention.dsv41_mla_prolog")
        slots = torch.tensor([1], dtype=torch.int32)
        with (
            patch.object(module, "load_dsv41_mla_prolog") as load,
            patch.object(
                torch.ops.npu,
                "get_npu_format",
                create=True,
                side_effect=lambda fmt: fmt,
            ),
        ):
            for a, b, kv in ((2, 2, None), (2, 29, 2), (29, 29, 29)):
                module._ascendc_impl(
                    None, a, b, kv, None, None, None, None, slots, None, _EPS, 1
                )
                args = load.return_value.call_args.args
                self.assertEqual(len(args), 16)
                self.assertEqual(args[-3:], (b == 29, True, a == 29))
                self.assertEqual(args[8].dtype, torch.int64)
            for a, b, kv in ((29, 29, 2), (29, 2, None), (2, 29, 2)):
                with self.assertRaises(ValueError):
                    module._ascendc_impl(
                        None, a, b, kv, None, None, None, None, slots, None, _EPS
                    )
            self.assertEqual(load.return_value.call_count, 3)
            for dynamic in (False, True):
                module._ascendc_impl(
                    None,
                    29,
                    29,
                    29,
                    None,
                    None,
                    None,
                    None,
                    slots,
                    None,
                    _EPS,
                    1,
                    dynamic_tiling=dynamic,
                )
                self.assertEqual(
                    load.return_value.call_args.args[-3:], (True, dynamic, True)
                )

    def test_fixed_shape_cache_update(self):
        current = torch.arange(1, 5, dtype=torch.bfloat16)[:, None].expand(-1, 512)
        store = torch.compile(_store_kv, backend="eager", fullgraph=True)
        for slots, expected in (
            ([1, 4, 3, 99], [9, 1, 9, 3]),
            ([1, -1, 3, 99], [0, 1, 9, 3]),
            ([0, 4, 0, 2], [0, 9, 4, 9]),
        ):
            cache = torch.full((1, 4, 1, 512), 9, dtype=current.dtype)
            store(cache, torch.tensor(slots), current)
            ref = current.new_tensor(expected)[:, None].expand(-1, 512)
            torch.testing.assert_close(cache.view(-1, 512), ref)

    def test_graph_shapes(self):
        x = torch.empty(33, 5120, device="meta", dtype=torch.bfloat16)
        for quant in (True, False):
            qb = x.new_empty((1280, 16384), dtype=torch.int8 if quant else x.dtype)
            for replay in (True, False):
                q, latent, kv = _fake_prolog(
                    x,
                    None,
                    qb,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    _EPS,
                    x.new_empty(16384) if quant else None,
                    replay,
                    quant,
                )
                self.assertEqual(q.shape, (33, 32, 512))
                self.assertEqual(latent.shape, (33, 1280))
                self.assertEqual(kv.shape, (33 if replay else 0, 512))


@unittest.skipUnless(
    torch.npu.is_available() and hasattr(torch.ops.npu, "mla_preprocess_dsv41"),
    "Requires an Arch22 wheel built with mla_preprocess_dsv41",
)
class TestDSV41MLAProlog(unittest.TestCase):
    def assert_bf16_close(self, result, ref):
        self.assertEqual(result.shape, ref.shape)
        self.assertEqual(result.dtype, torch.bfloat16)
        result, ref = result.cpu().float(), ref.cpu().float()
        self.assertLessEqual((result - ref).norm().item(), 0.01 * ref.norm().item())

    @torch.inference_mode()
    def _run(
        self,
        joint,
        return_kv,
        int8=False,
        rows=35,
        heads=8,
        nz_first=False,
        probe=False,
        scale_dtype=torch.float32,
    ):
        # This option is write-only. The test runner exits after this suite.
        torch_npu.npu.config.allow_internal_format = True
        torch.manual_seed(41)
        hidden = 5120

        def rand(*shape):
            return torch.randn(*shape).to(device=_DEVICE, dtype=torch.bfloat16)

        x = rand(rows, hidden)
        qa, kv = rand(1280, hidden), rand(512, hidden)
        q_norm, kv_norm = rand(1280), rand(512)
        if probe:
            # A unit projection leaves BF16 gamma unchanged after RMSNorm.
            x[:, 0] = 1
            x[-1].zero_()
            qa.zero_()
            qa[:, 0] = 1
            q_norm.zero_()
            q_norm[:3] = q_norm.new_tensor([4.46875, 2.234375, -2.234375])
        angle = torch.randn(rows, 1, 32).repeat_interleave(2, dim=-1)
        cos, sin = (
            v.to(device=_DEVICE, dtype=x.dtype) for v in (angle.cos(), angle.sin())
        )
        locations = [7, -1, 3, 0, 5] + list(range(8, rows + 3))
        slots = torch.tensor(locations, dtype=torch.int64, device=_DEVICE)
        cache = rand((rows + 34) // 32, 32, 1, 512)
        expected = cache.clone().view(-1, 512)

        latent = _norm(F.linear(x, qa), q_norm)
        kv_ref = _rope(_norm(F.linear(x, kv), kv_norm)[:, None], cos, sin)[:, 0]
        if int8:

            def npu_format_cast(weight):
                return torch_npu.npu_format_cast(weight, 29)

            qb = torch.randint(-127, 128, (1280, heads * 512), dtype=torch.int8)
            scale = torch.full((heads * 512,), 0.01, dtype=torch.float32)
            if probe:
                # Isolate signed INT8 ties and a BF16 rounding boundary at acc=9525.
                qb[:, :3].zero_()
                qb[1, 0] = qb[2, 1] = 1
                qb[0, 2] = 75
                scale[0:2] = 1
                scale[3:] = torch.linspace(0.001, 0.025, scale.numel() - 3)
            qb = npu_format_cast(qb.to(_DEVICE))
            scale = scale.to(device=_DEVICE, dtype=scale_dtype)

            def project(value):
                quantized, per_token = torch_npu.npu_dynamic_quant(value)
                q = torch_npu.npu_quant_matmul(
                    quantized,
                    qb,
                    scale,
                    pertoken_scale=per_token.flatten(),
                    output_dtype=x.dtype,
                ).view(rows, heads, 512)
                return _rope(q, cos, sin)

            latent = torch_npu.npu_rms_norm(F.linear(x, qa), q_norm, epsilon=_EPS)[0]
            kv_ref = torch_npu.npu_rms_norm(F.linear(x, kv), kv_norm, epsilon=_EPS)[0]
            kv_ref = _rope(kv_ref[:, None], cos, sin)[:, 0]
            q_ref = project(latent)
        else:
            qb, scale = rand(heads * 512, 1280), None
            projected = F.linear(latent, qb)
            qb = qb.t().contiguous()
            q_ref = _rope(projected.view(rows, heads, 512), cos, sin)
        if joint:
            qa, kv = torch.cat((qa, kv)), None
        qa = qa.t().contiguous()
        kv = kv.t().contiguous() if kv is not None else None
        if nz_first:
            qa, kv = npu_format_cast(qa), npu_format_cast(kv)
            self.assertEqual(torch.ops.npu.get_npu_format(qa), 29)
            self.assertEqual(torch.ops.npu.get_npu_format(kv), 29)
            self.assertEqual(torch.ops.npu.get_npu_format(qb), 29)
        inputs = (
            x,
            qa,
            qb,
            kv,
            q_norm,
            kv_norm,
            cos[:, None],
            sin[:, None],
            slots,
        )
        baseline_cache = cache.clone()
        if rows in (5, 48, 129):
            ref_cache = cache.clone()
            native_outputs = dsv41_mla_prolog(
                *inputs, ref_cache, _EPS, scale, return_kv, impl="torch_native"
            )
        baseline = dsv41_mla_prolog(
            *inputs,
            baseline_cache,
            _EPS,
            scale,
            return_kv,
            dynamic_tiling=False,
            impl="ascendc",
        )
        q, q_lora, current = dsv41_mla_prolog(
            *inputs, cache, _EPS, scale, return_kv, dynamic_tiling=True
        )
        if nz_first:
            for dynamic, full, full_cache in (
                (False, baseline, baseline_cache),
                (True, (q, q_lora, current), cache),
            ):
                # Isolate WQB and RoPE using the exact latent returned by this call.
                self.assertEqual(full[0].shape, (rows, heads, 512))
                projected_q = project(full[1])
                if probe:
                    torch.testing.assert_close(
                        full[1][0, :3], q_norm[:3], atol=0, rtol=0
                    )
                    self.assertEqual(full[0][-1].count_nonzero().item(), 0)
                valid = slots[slots > 0]
                for name, result, ref in (
                    ("latent", full[1], latent),
                    ("q", full[0], q_ref),
                    ("projected_q", projected_q, q_ref),
                    ("q_same_latent", full[0], projected_q),
                    ("q_nope", full[0][..., :448], projected_q[..., :448]),
                    ("q_rope", full[0][..., 448:], projected_q[..., 448:]),
                    ("swa", full_cache.view(-1, 512)[valid], kv_ref[slots > 0]),
                ):
                    with self.subTest(dynamic=dynamic, output=name):
                        self.assert_bf16_close(result, ref)
                if rows <= 96:
                    with self.subTest(dynamic=dynamic, probe=probe):
                        torch.testing.assert_close(full[0], projected_q, atol=0, rtol=0)
        for actual, fixed in zip((q, q_lora, current), baseline):
            self.assert_bf16_close(actual, fixed)
        self.assert_bf16_close(cache, baseline_cache)
        if rows in (5, 48, 129):
            for result, target in zip((q, q_lora, current), native_outputs):
                self.assert_bf16_close(result, target)
            self.assert_bf16_close(cache, ref_cache)
        self.assert_bf16_close(q_lora, latent)
        self.assert_bf16_close(q[..., :448], q_ref[..., :448])
        self.assert_bf16_close(q[..., 448:], q_ref[..., 448:])
        if return_kv:
            self.assert_bf16_close(current, kv_ref)
        else:
            self.assertEqual(current.shape, (0, 512))

        expected[0].zero_()
        for row, slot in enumerate(locations):
            if slot <= 0:
                continue
            stored = cache.view(-1, 512)[slot]
            self.assert_bf16_close(stored, kv_ref[row])
            if return_kv:
                self.assertTrue(torch.equal(stored, current[row]))
            expected[slot] = stored
        self.assertTrue(torch.equal(cache.view(-1, 512), expected))

    @torch.inference_mode()
    def test_rebind_and_queued_swa_writes(self):
        torch.manual_seed(73)
        rows = 8
        torch_npu.npu.config.allow_internal_format = True

        def bf16(*shape):
            return torch.randn(*shape).bfloat16().to(_DEVICE)

        def nz(t):
            return torch_npu.npu_format_cast(t, 29)

        qa, kv = nz(bf16(5120, 1280)), nz(bf16(5120, 512))
        qb = nz(torch.randint(-127, 128, (1280, 4096), dtype=torch.int8).to(_DEVICE))
        scale = torch.full((4096,), 0.01, device=_DEVICE)
        qnorm, knorm = bf16(1280), bf16(512)
        caches = [bf16(1, 32, 1, 512) for _ in range(2)]
        expected = [cache.clone() for cache in caches]
        batches = []
        for i in range(8):
            angle = torch.randn(rows, 1, 1, 32).repeat_interleave(2, dim=-1)
            cos, sin = (v.bfloat16().to(_DEVICE) for v in (angle.cos(), angle.sin()))
            slots = (torch.randperm(rows) + 1 + (i % 3) * rows).to(_DEVICE)
            args = (bf16(rows, 5120), qa, qb, kv, qnorm, knorm, cos, sin, slots)
            batches.append((args, i % 2, i >= 4))

        refs = [
            dsv41_mla_prolog(
                *args, expected[k], _EPS, scale, replay, impl="torch_native"
            )
            for args, k, replay in batches
        ]
        torch.npu.synchronize()
        outputs = []
        for i, (args, k, replay) in enumerate(batches):
            outputs.append(
                dsv41_mla_prolog(*args, caches[k], _EPS, scale, replay, impl="ascendc")
            )
            if i in (1, 5):
                torch.npu.synchronize()
        torch.npu.synchronize()
        for actual, ref in zip(outputs, refs):
            for value, target in zip(actual, ref):
                self.assert_bf16_close(value, target)
        for cache, ref in zip(caches, expected):
            self.assert_bf16_close(cache, ref)

    def test_separate_projections_replay(self):
        self._run(joint=False, return_kv=True, rows=5)

    def test_joint_projection_cache_only(self):
        self._run(joint=True, return_kv=False, rows=129, heads=32)

    @torch.inference_mode()
    def test_storage_and_alignment(self):
        torch_npu.npu.config.allow_internal_format = True
        rows = 16

        def bf16(*shape):
            return torch.ones(*shape, device=_DEVICE, dtype=torch.bfloat16)

        x = bf16(rows * 5120 + 1)[1:].view(rows, 5120)
        slots = torch.arange(rows + 1, device=_DEVICE, dtype=torch.int64)[1:]
        cache = bf16(1, 32, 1, 512).zero_()
        args = (
            bf16(5120, 1792),
            bf16(1280, 512),
            None,
            bf16(1280),
            bf16(512),
            bf16(rows, 64),
            bf16(rows, 64),
        )
        self.assertNotEqual(x.data_ptr() % 32, 0)
        self.assertNotEqual(slots.data_ptr() % 32, 0)
        expected = dsv41_mla_prolog(x.clone(), *args, slots.clone(), cache, _EPS)
        expected_cache = cache.clone()
        torch.npu.synchronize()
        cache.zero_()
        actual = dsv41_mla_prolog(x, *args, slots, cache, _EPS)
        for result, ref in zip(actual, expected):
            torch.testing.assert_close(result, ref, rtol=0, atol=0)
        torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)

        unaligned_cache = bf16(cache.numel() + 1)[1:].view_as(cache)
        with self.assertRaisesRegex(RuntimeError, "swa_cache must be 32-byte aligned"):
            dsv41_mla_prolog(x, *args, slots, unaligned_cache, _EPS)
        with self.assertRaisesRegex(RuntimeError, "expected plain storage"):
            dsv41_mla_prolog(
                torch_npu.npu_format_cast(x.clone(), 29), *args, slots, cache, _EPS
            )
        with self.assertRaisesRegex(RuntimeError, "expected NZ storage"):
            load_dsv41_mla_prolog()(
                x, *args, slots, cache, _EPS, None, True, False, True, True
            )

    def test_empty_batch_and_schema(self):
        def empty(*shape):
            return torch.empty(*shape, device=_DEVICE, dtype=torch.bfloat16)

        args = (
            empty(0, 5120),
            empty(5120, 1792),
            empty(1280, 512),
            None,
            empty(1280),
            empty(512),
            empty(0, 64),
            empty(0, 64),
            torch.empty(0, device=_DEVICE, dtype=torch.int64),
            empty(1, 4, 1, 512),
            _EPS,
        )
        q, latent, current = dsv41_mla_prolog(*args)
        self.assertEqual(q.shape, (0, 1, 512))
        self.assertEqual(latent.shape, (0, 1280))
        self.assertEqual(current.shape, (0, 512))
        torch.library.opcheck(
            load_dsv41_mla_prolog(), args, test_utils=("test_schema", "test_faketensor")
        )

    def test_dynamic_int8_wqb(self):
        self._run(joint=False, return_kv=True, int8=True, rows=129, heads=16)

    def test_nz_cache_only_and_current_kv(self):
        for scale_dtype in (torch.float32, torch.bfloat16):
            for return_kv in (False, True):
                with self.subTest(scale_dtype=scale_dtype, return_kv=return_kv):
                    self._run(
                        joint=False,
                        return_kv=return_kv,
                        int8=True,
                        rows=48,
                        heads=32,
                        nz_first=True,
                        scale_dtype=scale_dtype,
                    )

    def test_decode_int8_nz_same_latent(self):
        for rows in (6, 12, 24, 60, 72, 96, 129):
            with self.subTest(rows=rows):
                self._run(
                    joint=False,
                    return_kv=rows == 129,
                    int8=True,
                    rows=rows,
                    heads=32,
                    nz_first=True,
                )
        self._run(
            joint=False,
            return_kv=False,
            int8=True,
            rows=12,
            heads=32,
            nz_first=True,
            probe=True,
        )

    def test_decode_int8_nz_eight_heads(self):
        for rows in (16, 96, 257):
            with self.subTest(rows=rows):
                self._run(
                    joint=False,
                    return_kv=True,
                    int8=True,
                    rows=rows,
                    heads=8,
                    nz_first=True,
                )


if __name__ == "__main__":
    unittest.main()
