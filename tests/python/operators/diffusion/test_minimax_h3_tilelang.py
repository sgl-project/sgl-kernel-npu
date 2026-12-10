# SPDX-License-Identifier: Apache-2.0
"""Unit and numerical parity tests for Ascend 950 (arch35) MiniMax-H3 TileLang ops."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F
from sgl_kernel_npu.operators.diffusion import minimax_h3 as mh3


def _dequant_mxfp8_rowwise(q_u8: torch.Tensor, sc_u8: torch.Tensor) -> torch.Tensor:
    q_f32 = q_u8.view(torch.float8_e4m3fn).float()
    sc_f32 = (sc_u8.to(torch.int32) << 23).view(torch.float32)
    return (q_f32.view(*q_f32.shape[:-1], -1, 32) * sc_f32.unsqueeze(-1)).reshape_as(
        q_f32
    )


def _kaiser_sinc_filter1d_k12() -> torch.Tensor:
    kernel_size = 12
    cutoff = 0.25
    half_width = 0.3
    half_size = kernel_size // 2
    delta_f = 4 * half_width
    att = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    beta = (
        0.1102 * (att - 8.7)
        if att > 50.0
        else 0.5842 * (att - 21) ** 0.4 + 0.07886 * (att - 21.0)
    )
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    time = torch.arange(-half_size, half_size) + 0.5
    filt = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    filt = filt / filt.sum()
    return filt.view(1, 1, kernel_size)


@unittest.skipUnless(
    mh3.is_minimax_h3_tilelang_available()
    and hasattr(torch, "npu")
    and torch.npu.is_available(),
    "Requires Ascend 950 (arch35) NPU with TileLang-Ascend installed",
)
class TestMiniMaxH3Arch35TileLang(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.dev = torch.device("npu:0")

    def test_k2_bit_exact_with_k3_plus_k1_and_native_parity(self):
        m_val, hidden, k_tbl = 256, 5376, 6
        eps = 1e-6
        res = torch.randn(m_val, hidden, device=self.dev, dtype=torch.bfloat16)
        upd = torch.randn(m_val, hidden, device=self.dev, dtype=torch.bfloat16)
        gate = torch.randn(k_tbl, hidden, device=self.dev, dtype=torch.bfloat16) * 0.2
        shift = torch.randn(k_tbl, hidden, device=self.dev, dtype=torch.bfloat16) * 0.2
        ws = torch.randn(k_tbl, hidden, device=self.dev, dtype=torch.float32) + 1.0
        idx = torch.randint(0, k_tbl, (m_val,), device=self.dev, dtype=torch.int32)

        # Unfused k3 -> k1 (TileLang)
        res_u = torch.empty_like(res)
        q_u = torch.empty(m_val, hidden, device=self.dev, dtype=torch.uint8)
        s_u = torch.empty(m_val, hidden // 32, device=self.dev, dtype=torch.uint8)
        mh3.indexed_gate_add(res, upd, gate, idx, res_u, impl="tilelang")
        mh3.rmsnorm_indexed_adaln_mxfp8(
            res_u, shift, ws, idx, q_u, s_u, eps, impl="tilelang"
        )

        # Fused k2 (TileLang)
        res_f = torch.empty_like(res)
        q_f = torch.empty_like(q_u)
        s_f = torch.empty_like(s_u)
        mh3.indexed_gate_rmsnorm_adaln_mxfp8(
            res, upd, gate, shift, ws, idx, res_f, q_f, s_f, eps, impl="tilelang"
        )

        # Independent torch_native reference
        res_n = torch.empty_like(res)
        q_n = torch.empty_like(q_u)
        s_n = torch.empty_like(s_u)
        mh3.indexed_gate_rmsnorm_adaln_mxfp8(
            res, upd, gate, shift, ws, idx, res_n, q_n, s_n, eps, impl="torch_native"
        )
        torch.npu.synchronize()

        self.assertTrue(torch.equal(res_f, res_u))
        self.assertTrue(torch.equal(q_f, q_u))
        self.assertTrue(torch.equal(s_f, s_u))

        deq_tl = _dequant_mxfp8_rowwise(q_f, s_f)
        deq_ref = _dequant_mxfp8_rowwise(q_n, s_n)
        self.assertEqual(torch.isnan(deq_tl).sum().item(), 0)
        cos = F.cosine_similarity(deq_tl.flatten(), deq_ref.flatten(), dim=0).item()
        self.assertGreater(cos, 0.999)

    def test_swiglu_accuracy_and_extreme_negative_safety(self):
        m_val, h_half = 64, 14336
        x = torch.randn(m_val, h_half * 2, device=self.dev, dtype=torch.bfloat16)
        x[0, :64] = -100.0
        x[1, :64] = -1000.0
        x[2, :64] = 1000.0
        x[3, :64] = 0.0

        q_tl = torch.empty(m_val, h_half, device=self.dev, dtype=torch.uint8)
        s_tl = torch.empty(m_val, h_half // 32, device=self.dev, dtype=torch.uint8)
        q_ref = torch.empty_like(q_tl)
        s_ref = torch.empty_like(s_tl)
        mh3.swiglu_mxfp8(x, q_tl, s_tl, impl="tilelang")
        mh3.swiglu_mxfp8(x, q_ref, s_ref, impl="torch_native")
        torch.npu.synchronize()

        deq_tl = _dequant_mxfp8_rowwise(q_tl, s_tl)
        deq_ref = _dequant_mxfp8_rowwise(q_ref, s_ref)
        self.assertEqual(torch.isnan(deq_tl).sum().item(), 0)
        self.assertEqual(torch.isinf(deq_tl).sum().item(), 0)
        cos = F.cosine_similarity(
            deq_tl[4:].flatten(), deq_ref[4:].flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.999)

    def test_cv_qk_v_and_fa_post_tail_shapes(self):
        h_rot, shuf = mh3.build_permuted_hadamard_and_shuf(self.dev)
        qw = torch.randn(128, device=self.dev, dtype=torch.bfloat16) * 0.2 + 1.0
        kw = torch.randn(128, device=self.dev, dtype=torch.bfloat16) * 0.2 + 1.0

        for chunk_h in (8, 14):
            num_chunks = 56 // chunk_h
            for t_real in (32, 33, 63, 65, 500):
                t_pad = ((t_real + 63) // 64) * 64
                t_blk64 = t_pad // 64
                qkv = torch.randn(
                    t_pad, 56 * 3 * 128, device=self.dev, dtype=torch.bfloat16
                )
                cos_p = F.pad(
                    torch.cos(torch.randn(t_pad, 48, device=self.dev)), (0, 16)
                ).contiguous()
                sin_p = F.pad(
                    torch.sin(torch.randn(t_pad, 48, device=self.dev)), (0, 16)
                ).contiguous()

                q_fp8 = torch.empty(
                    num_chunks,
                    t_real,
                    chunk_h * 128,
                    device=self.dev,
                    dtype=torch.uint8,
                )
                q_sc = torch.empty(
                    num_chunks, t_real, chunk_h * 4, device=self.dev, dtype=torch.uint8
                )
                k_fp8 = torch.empty_like(q_fp8)
                k_sc = torch.empty_like(q_sc)
                v_fp8 = torch.empty(
                    num_chunks, t_pad, chunk_h, 128, device=self.dev, dtype=torch.uint8
                )
                v_sc = torch.empty(
                    num_chunks,
                    t_blk64,
                    chunk_h,
                    128,
                    2,
                    device=self.dev,
                    dtype=torch.uint8,
                )

                mh3.cv_qk_interleaved_mxfp8(
                    qkv,
                    qw,
                    kw,
                    h_rot,
                    cos_p,
                    sin_p,
                    shuf,
                    q_fp8,
                    q_sc,
                    k_fp8,
                    k_sc,
                    t_real,
                    1e-6,
                    chunk_h=chunk_h,
                    impl="tilelang",
                )
                mh3.v_chunked_mxfp8(
                    qkv.view(t_pad, 168, 128),
                    v_fp8,
                    v_sc,
                    t_real,
                    chunk_h=chunk_h,
                    impl="tilelang",
                )

                fa_in = torch.randn(
                    t_real, 56 * 128, device=self.dev, dtype=torch.bfloat16
                )
                q_7168 = torch.zeros(t_pad, 7168, device=self.dev, dtype=torch.uint8)
                s_7168 = torch.zeros(t_pad, 224, device=self.dev, dtype=torch.uint8)
                for ci in range(num_chunks):
                    c_d = chunk_h * 128
                    c_s = chunk_h * 4
                    chunk_slice = fa_in[:, ci * c_d : (ci + 1) * c_d].contiguous()
                    mh3.fa_chunk_to_mxfp8(
                        chunk_slice,
                        q_7168,
                        s_7168,
                        ci * c_d,
                        ci * c_s,
                        t_real,
                        chunk_h=chunk_h,
                        impl="tilelang",
                    )
                torch.npu.synchronize()

                # Verify zero NaNs everywhere and parity with torch_native on t_real=500
                self.assertEqual(
                    torch.isnan(_dequant_mxfp8_rowwise(q_fp8, q_sc)).sum().item(), 0
                )
                self.assertEqual(
                    torch.isnan(_dequant_mxfp8_rowwise(k_fp8, k_sc)).sum().item(), 0
                )
                if t_real == 500:
                    qn, qsn = torch.empty_like(q_fp8), torch.empty_like(q_sc)
                    kn, ksn = torch.empty_like(k_fp8), torch.empty_like(k_sc)
                    vn, vsn = torch.empty_like(v_fp8), torch.empty_like(v_sc)
                    mh3.cv_qk_interleaved_mxfp8(
                        qkv,
                        qw,
                        kw,
                        h_rot,
                        cos_p,
                        sin_p,
                        shuf,
                        qn,
                        qsn,
                        kn,
                        ksn,
                        t_real,
                        1e-6,
                        chunk_h=chunk_h,
                        impl="torch_native",
                    )
                    mh3.v_chunked_mxfp8(
                        qkv.view(t_pad, 168, 128),
                        vn,
                        vsn,
                        t_real,
                        chunk_h=chunk_h,
                        impl="torch_native",
                    )
                    torch.npu.synchronize()
                    self.assertGreater(
                        F.cosine_similarity(
                            _dequant_mxfp8_rowwise(q_fp8, q_sc).flatten(),
                            _dequant_mxfp8_rowwise(qn, qsn).flatten(),
                            dim=0,
                        ).item(),
                        0.999,
                    )
                    self.assertGreater(
                        F.cosine_similarity(
                            _dequant_mxfp8_rowwise(k_fp8, k_sc).flatten(),
                            _dequant_mxfp8_rowwise(kn, ksn).flatten(),
                            dim=0,
                        ).item(),
                        0.999,
                    )
                    self.assertTrue(torch.equal(v_fp8, vn))
                    self.assertTrue(torch.equal(v_sc, vsn))
                if t_real < t_pad:
                    self.assertEqual(v_fp8[:, t_real:].abs().max().item(), 0)
                deq_fa = _dequant_mxfp8_rowwise(q_7168[:t_real], s_7168[:t_real])
                self.assertEqual(torch.isnan(deq_fa).sum().item(), 0)
                cos_fa = F.cosine_similarity(
                    deq_fa.flatten(), fa_in.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos_fa, 0.998)

    def test_adaln_unpack_and_final_norm(self):
        raw = torch.randn(6, 6, 5376, device=self.dev, dtype=torch.bfloat16)
        w12 = torch.randn(2, 5376, device=self.dev, dtype=torch.float32)
        sg_tl = torch.empty(4, 6, 5376, device=self.dev, dtype=torch.bfloat16)
        ws_tl = torch.empty(2, 6, 5376, device=self.dev, dtype=torch.float32)
        sg_ref = torch.empty_like(sg_tl)
        ws_ref = torch.empty_like(ws_tl)
        mh3.adaln_unpack(raw, w12, sg_tl, ws_tl, impl="tilelang")
        mh3.adaln_unpack(raw, w12, sg_ref, ws_ref, impl="torch_native")
        torch.npu.synchronize()
        self.assertTrue(torch.equal(sg_tl, sg_ref))
        self.assertEqual((ws_tl - ws_ref).abs().max().item(), 0.0)

        m_val = 128
        x = torch.randn(m_val, 5376, device=self.dev, dtype=torch.bfloat16)
        sh = torch.randn(2, 5376, device=self.dev, dtype=torch.bfloat16) * 0.2
        ws = torch.randn(2, 5376, device=self.dev, dtype=torch.float32) + 1.0
        idx = torch.randint(0, 2, (m_val,), device=self.dev, dtype=torch.int32)
        out_tl = torch.empty(m_val, 5376, device=self.dev, dtype=torch.float32)
        out_ref = torch.empty_like(out_tl)
        mh3.final_norm_adaln_f32(x, sh, ws, idx, out_tl, 1e-6, impl="tilelang")
        mh3.final_norm_adaln_f32(x, sh, ws, idx, out_ref, 1e-6, impl="torch_native")
        torch.npu.synchronize()
        self.assertEqual(torch.isnan(out_tl).sum().item(), 0)
        cos = F.cosine_similarity(out_tl.flatten(), out_ref.flatten(), dim=0).item()
        self.assertGreater(cos, 0.9999)

    def test_video_and_audio_vae_kernels(self):
        bsz, seq_len, hidden = 2, 1797, 2048
        m_val = bsz * seq_len
        eps = 1e-5
        res = torch.randn(m_val, hidden, device=self.dev, dtype=torch.float32)
        upd = torch.randn(m_val, hidden, device=self.dev, dtype=torch.float16) * 0.5
        sc = torch.randn(hidden, device=self.dev, dtype=torch.float32) * 0.1
        nw = torch.randn(hidden, device=self.dev, dtype=torch.float32) + 1.0

        y_tl = torch.empty(m_val, hidden, device=self.dev, dtype=torch.float16)
        y_ref = torch.empty_like(y_tl)
        mh3.vae_rmsnorm_f32_to_f16(res, nw, y_tl, eps, impl="tilelang")
        mh3.vae_rmsnorm_f32_to_f16(res, nw, y_ref, eps, impl="torch_native")

        res_tl, res_ref = res.clone(), res.clone()
        y2_tl, y2_ref = torch.empty_like(y_tl), torch.empty_like(y_tl)
        mh3.vae_scale_add_rmsnorm_f32_f16(
            res_tl, upd, sc, nw, res_tl, y2_tl, eps, impl="tilelang"
        )
        mh3.vae_scale_add_rmsnorm_f32_f16(
            res_ref, upd, sc, nw, res_ref, y2_ref, eps, impl="torch_native"
        )

        res3_tl, res3_ref = res.clone(), res.clone()
        mh3.vae_scale_add_f32_f16(res3_tl, upd, sc, res3_tl, impl="tilelang")
        mh3.vae_scale_add_f32_f16(res3_ref, upd, sc, res3_ref, impl="torch_native")
        torch.npu.synchronize()

        self.assertLess((y_tl.float() - y_ref.float()).abs().max().item(), 5e-3)
        self.assertLess((res_tl - res_ref).abs().max().item(), 1e-5)
        self.assertLess((y2_tl.float() - y2_ref.float()).abs().max().item(), 5e-3)
        self.assertLess((res3_tl - res3_ref).abs().max().item(), 1e-5)

        qkv = torch.randn(bsz, seq_len, 32, 192, device=self.dev, dtype=torch.float16)
        ang = torch.randn(1, seq_len, 1, 24, device=self.dev, dtype=torch.float32)
        ang = torch.cat((ang, ang), dim=-1)
        cos = torch.cos(ang).expand(bsz, -1, -1, -1)
        sin = torch.sin(ang).expand(bsz, -1, -1, -1)
        shuf = mh3.build_vae_rope_shuf(self.dev)
        cos64, sin64 = mh3.build_vae_cos_sin_64(cos, sin)

        q_tl = torch.empty(m_val, 32, 64, device=self.dev, dtype=torch.float16)
        k_tl, v_tl = torch.empty_like(q_tl), torch.empty_like(q_tl)
        q_rf, k_rf, v_rf = (
            torch.empty_like(q_tl),
            torch.empty_like(q_tl),
            torch.empty_like(q_tl),
        )
        mh3.vae_qkv_qknorm_rope_bsnd(
            qkv.view(m_val, 32, 192),
            cos64,
            sin64,
            shuf,
            q_tl,
            k_tl,
            v_tl,
            seq_len,
            eps,
            impl="tilelang",
        )
        mh3.vae_qkv_qknorm_rope_bsnd(
            qkv.view(m_val, 32, 192),
            cos64,
            sin64,
            shuf,
            q_rf,
            k_rf,
            v_rf,
            seq_len,
            eps,
            impl="torch_native",
        )
        torch.npu.synchronize()

        self.assertGreater(
            F.cosine_similarity(
                q_tl.float().flatten(), q_rf.float().flatten(), dim=0
            ).item(),
            0.9999,
        )
        self.assertGreater(
            F.cosine_similarity(
                k_tl.float().flatten(), k_rf.float().flatten(), dim=0
            ).item(),
            0.9999,
        )
        self.assertTrue(torch.equal(v_tl, v_rf))

        # AudioVAE UpSample1d(ratio=2, k=12) vs CPU FP32 reference across edge lengths
        filt_cpu = _kaiser_sinc_filter1d_k12()
        sh_a, sh_b = mh3.build_shift_tables_6(self.dev)
        w_eo = mh3.build_polyphase_weights(filt_cpu, self.dev)
        for length in (1, 2, 3, 7, 511, 512, 513, 1035):
            x_cpu = torch.randn(2, 16, length, dtype=torch.float32)
            xp_ref = F.pad(x_cpu, (5, 5), mode="replicate")
            ref_cpu = (
                F.conv_transpose1d(
                    xp_ref, filt_cpu.expand(16, -1, -1), stride=2, groups=16
                )
                * 2.0
            )
            ref_cpu = ref_cpu[..., 15:-15]

            n_val = 2 * 16
            l_blk = (length + 511) // 512
            l_pad = l_blk * 512
            pad_r = (l_pad - length) + 64
            xp = F.pad(
                x_cpu.to(self.dev).view(n_val, length), (3, pad_r), mode="replicate"
            )
            y = torch.empty(n_val, 2 * l_pad, device=self.dev, dtype=torch.float32)
            y_nat = torch.empty_like(y)
            mh3.audio_upsample1d_k12_s2(
                xp, w_eo, sh_a, sh_b, y, l_blk, bt=512, impl="tilelang"
            )
            mh3.audio_upsample1d_k12_s2(
                xp, w_eo, sh_a, sh_b, y_nat, l_blk, bt=512, impl="torch_native"
            )
            torch.npu.synchronize()
            out_cpu = y[:, : 2 * length].reshape(2, 16, 2 * length).cpu()
            nat_cpu = y_nat[:, : 2 * length].reshape(2, 16, 2 * length).cpu()
            max_abs = (out_cpu - ref_cpu).abs().max().item()
            self.assertLess(
                max_abs, 2e-5, f"UpSample1d mismatch at L={length}: {max_abs}"
            )
            self.assertLess((out_cpu - nat_cpu).abs().max().item(), 2e-5)


if __name__ == "__main__":
    unittest.main()
