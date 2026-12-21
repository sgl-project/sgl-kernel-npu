#!/usr/bin/env python3
"""
End-to-end (E2E) throughput and accuracy benchmark comparing BF16 vs Soft-FP8
(softfp8_w8a16_matmul and softfp8_w8a16_grouped_matmul) at identical parallel
configuration (TP=1 on a single Ascend NPU die).

Supports:
  1. Dense Transformer models (e.g., Qwen2.5-7B):
     Replaces all transformer linear layers (q/k/v/o/gate/up/down_proj) with
     blockwise 128x128 E4M3FN quantized weights executed via softfp8_w8a16_matmul.
  2. MoE Transformer models (e.g., Qwen3-30B-A3B):
     Uses fused NPU grouped matmul for MoE experts in BOTH BF16
     (torch_npu.npu_grouped_matmul) and Soft-FP8 (softfp8_w8a16_grouped_matmul),
     plus softfp8_w8a16_matmul for attention linear projections.

Measures:
  - Prefill E2E latency (ms) and throughput (tokens/s) across multiple sequence lengths.
  - Decode E2E latency (ms/token) and throughput (tokens/s) with KV cache across batch sizes.
  - Accuracy: next-token logit cosine similarity, top-1/top-5 agreement, perplexity (PPL),
    and greedy generation exact token match rate.

Example usage:
  python3 benchmark/softfp8/bench_softfp8_e2e.py \
      --model /path/to/Qwen2.5-7B --model-type dense --out-json e2e_qwen25_7b.json
  python3 benchmark/softfp8/bench_softfp8_e2e.py \
      --model /path/to/Qwen3-30B-A3B --model-type moe --num-layers 24 --out-json e2e_qwen3_moe.json
"""

import argparse
import gc
import json
import math
import os
import time

import sgl_kernel_npu  # noqa: F401
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
from sgl_kernel_npu.operators.matmul import (
    softfp8_w8a16_grouped_matmul,
    softfp8_w8a16_matmul,
)
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

BLOCK_SIZE = 128
FP8_E4M3_MAX = 448.0

EVAL_PROMPTS = [
    "Explain the key architectural differences between dense transformers and Mixture-of-Experts models in large language models:",
    "Write a concise Python function to compute the longest increasing subsequence of an integer array using binary search:\n```python\n",
    "In computer architecture, L2 cache residency is critical for matrix multiplication performance because",
]

PPL_PASSAGE = (
    "Large language models rely heavily on matrix multiplication during both prompt processing "
    "(prefill) and autoregressive token generation (decode). During prefill, large batch-sequence "
    "dimensions make linear projections compute-bound on matrix engines, whereas during decode "
    "small batch sizes shift the bottleneck to high-bandwidth memory weight loading. Blockwise "
    "8-bit floating-point (FP8 E4M3FN) weight quantization halves weight storage and HBM traffic "
    "relative to BF16 while preserving model quality through fine-grained 128x128 scaling factors."
)


def quantize_weight_blockwise_fp8(weight_kn: torch.Tensor):
    """Quantize a 2D [K, N] BF16/FP32 weight matrix to blockwise 128x128 FP8 E4M3FN."""
    orig_device = weight_kn.device
    k, n = weight_kn.shape
    w = weight_kn.float()
    k_pad = math.ceil(k / BLOCK_SIZE) * BLOCK_SIZE
    n_pad = math.ceil(n / BLOCK_SIZE) * BLOCK_SIZE
    if k_pad != k or n_pad != n:
        w_padded = torch.zeros((k_pad, n_pad), dtype=torch.float32, device=w.device)
        w_padded[:k, :n] = w
    else:
        w_padded = w
    kb = k_pad // BLOCK_SIZE
    nb = n_pad // BLOCK_SIZE
    blocks = w_padded.view(kb, BLOCK_SIZE, nb, BLOCK_SIZE)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale = (amax / FP8_E4M3_MAX).contiguous()
    q = (blocks / scale[:, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    q_u8 = (
        q.view(k_pad, n_pad)[:k, :n]
        .cpu()
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
        .to(orig_device)
    )
    return q_u8, scale.to(torch.float32).contiguous()


def quantize_weight_3d_blockwise_fp8(weight_gkn: torch.Tensor):
    """Vectorized blockwise 128x128 FP8 E4M3FN quantization for [G, K, N] expert weights."""
    orig_device = weight_gkn.device
    g, k, n = weight_gkn.shape
    w = weight_gkn.float()
    k_pad = math.ceil(k / BLOCK_SIZE) * BLOCK_SIZE
    n_pad = math.ceil(n / BLOCK_SIZE) * BLOCK_SIZE
    if k_pad != k or n_pad != n:
        w_padded = torch.zeros((g, k_pad, n_pad), dtype=torch.float32, device=w.device)
        w_padded[:, :k, :n] = w
    else:
        w_padded = w
    kb = k_pad // BLOCK_SIZE
    nb = n_pad // BLOCK_SIZE
    blocks = w_padded.view(g, kb, BLOCK_SIZE, nb, BLOCK_SIZE)
    amax = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-12)
    scale = (amax / FP8_E4M3_MAX).contiguous()
    q = (blocks / scale[:, :, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    q_u8 = (
        q.view(g, k_pad, n_pad)[:, :k, :n]
        .cpu()
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
        .to(orig_device)
    )
    return q_u8, scale.to(torch.float32).contiguous()


class SoftFP8Linear(nn.Module):
    def __init__(self, linear: nn.Linear, row_parallel: bool = False):
        super().__init__()
        self.row_parallel = row_parallel
        # linear.weight is [N, K]; softfp8_w8a16_matmul expects [K, N]
        w_kn = linear.weight.data.t().contiguous()
        w_u8, scale = quantize_weight_blockwise_fp8(w_kn)
        self.register_buffer("weight_fp8", w_u8)
        self.register_buffer("weight_scale", scale)
        if linear.bias is not None:
            self.register_buffer(
                "bias", linear.bias.data.to(torch.bfloat16).contiguous()
            )
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = (
            x.view(-1, orig_shape[-1])
            if x.is_contiguous()
            else x.reshape(-1, orig_shape[-1]).contiguous()
        )
        out = softfp8_w8a16_matmul(x_2d, self.weight_fp8, self.weight_scale, "bf16")
        if self.row_parallel and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(out)
        if self.bias is not None:
            out.add_(self.bias)
        return out.view(*orig_shape[:-1], out.shape[-1])


class RowParallelBF16Linear(nn.Module):
    """BF16 nn.Linear wrapper with HCCL all_reduce for TP > 1."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = nn.Linear(
            linear.in_features,
            linear.out_features,
            bias=False,
            dtype=linear.weight.dtype,
        )
        self.linear.weight.data.copy_(linear.weight.data)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.data.clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(out)
        if self.bias is not None:
            out = out + self.bias
        return out


def shard_linear(linear: nn.Linear, tp_rank: int, tp_size: int, dim: int) -> nn.Linear:
    """Shard an nn.Linear along output dim (dim=0, col-parallel) or input dim (dim=1, row-parallel)."""
    if tp_size <= 1:
        return linear
    w = linear.weight.data
    shard_len = w.shape[dim] // tp_size
    start = tp_rank * shard_len
    end = start + shard_len
    w_shard = w[start:end, :].contiguous() if dim == 0 else w[:, start:end].contiguous()
    has_bias = linear.bias is not None
    out_f = shard_len if dim == 0 else linear.out_features
    in_f = linear.in_features if dim == 0 else shard_len
    new_lin = nn.Linear(in_f, out_f, bias=has_bias, dtype=w.dtype)
    new_lin.weight.data.copy_(w_shard)
    if has_bias:
        b = linear.bias.data
        new_lin.bias.data.copy_(b[start:end] if dim == 0 else b)
    return new_lin


class _FusedProjectionProxy(nn.Module):
    """Slices a single fused projection (QKV or gate+up) without altering HF attention/MLP logic."""

    def __init__(self, holder, idx: int):
        super().__init__()
        self._holder = [holder]  # keep non-submodule ref for non-owning proxies
        if idx == 0:
            self.fused = holder
        self.idx = idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._holder[0].get_slice(x, self.idx)


class FusedMultiLinear(nn.Module):
    """Fuses multiple nn.Linear modules sharing input x into one projection (BF16 or Soft-FP8)."""

    def __init__(self, linears, use_fp8: bool):
        super().__init__()
        self.dims = [m.out_features for m in linears]
        w_cat = torch.cat([m.weight.data for m in linears], dim=0).contiguous()
        has_bias = any(m.bias is not None for m in linears)
        fused = nn.Linear(
            linears[0].in_features, sum(self.dims), bias=has_bias, dtype=w_cat.dtype
        )
        fused.weight.data.copy_(w_cat)
        if has_bias:
            b_list = [
                (
                    m.bias.data
                    if m.bias is not None
                    else torch.zeros(
                        m.out_features, dtype=w_cat.dtype, device=w_cat.device
                    )
                )
                for m in linears
            ]
            fused.bias.data.copy_(torch.cat(b_list, dim=0))
        self.proj = SoftFP8Linear(fused) if use_fp8 else fused
        self._cached_x_ptr = None
        self._cached_outs = None

    def get_slice(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        if idx == 0 or self._cached_outs is None or x.data_ptr() != self._cached_x_ptr:
            out = self.proj(x)
            self._cached_outs = out.split(self.dims, dim=-1)
            self._cached_x_ptr = x.data_ptr()
        res = self._cached_outs[idx]
        if idx == len(self.dims) - 1:
            self._cached_outs = None
            self._cached_x_ptr = None
        return res


class FusedNpuMoeExperts(nn.Module):
    """Drop-in replacement for Qwen3MoeExperts using NPU grouped matmul (BF16 or Soft-FP8)."""

    def __init__(
        self,
        experts_mod: nn.Module = None,
        use_fp8: bool = False,
        tp_rank: int = 0,
        tp_size: int = 1,
        w1_gkn: torch.Tensor = None,
        w2_gkn: torch.Tensor = None,
    ):
        super().__init__()
        self.use_fp8 = use_fp8
        self.tp_size = tp_size

        if w1_gkn is not None and w2_gkn is not None:
            self.num_experts = w1_gkn.shape[0]
            self.hidden_dim = w1_gkn.shape[1]
            self.intermediate_dim = w2_gkn.shape[1]
            w1 = w1_gkn
            w2 = w2_gkn
        else:
            self.num_experts = experts_mod.num_experts
            self.hidden_dim = experts_mod.hidden_dim
            self.intermediate_dim = experts_mod.intermediate_dim // tp_size
            # gate_up_proj: [G, 2*I, H] -> [G, H, 2*I]; down_proj: [G, H, I] -> [G, I, H]
            w1 = experts_mod.gate_up_proj.data.transpose(1, 2).contiguous()
            w2 = experts_mod.down_proj.data.transpose(1, 2).contiguous()
            if tp_size > 1:
                g_w, u_w = w1.chunk(2, dim=-1)
                i_shard = self.intermediate_dim
                s, e = tp_rank * i_shard, (tp_rank + 1) * i_shard
                w1 = torch.cat([g_w[:, :, s:e], u_w[:, :, s:e]], dim=-1).contiguous()
                w2 = w2[:, s:e, :].contiguous()
        if use_fp8:
            w1_u8, s1 = quantize_weight_3d_blockwise_fp8(w1)
            w2_u8, s2 = quantize_weight_3d_blockwise_fp8(w2)
            self.register_buffer("w1_fp8", w1_u8)
            self.register_buffer("s1", s1)
            self.register_buffer("w2_fp8", w2_u8)
            self.register_buffer("s2", s2)
        else:
            self.register_buffer("w1_bf16", w1.to(torch.bfloat16))
            self.register_buffer("w2_bf16", w2.to(torch.bfloat16))

    def quantize_inplace(self):
        if self.use_fp8:
            return
        w1_u8, s1 = quantize_weight_3d_blockwise_fp8(self.w1_bf16)
        delattr(self, "w1_bf16")
        w2_u8, s2 = quantize_weight_3d_blockwise_fp8(self.w2_bf16)
        delattr(self, "w2_bf16")
        self.register_buffer("w1_fp8", w1_u8)
        self.register_buffer("s1", s1)
        self.register_buffer("w2_fp8", w2_u8)
        self.register_buffer("s2", s2)
        self.use_fp8 = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        top_k = top_k_index.shape[1]

        flat_experts = top_k_index.reshape(-1)
        flat_weights = top_k_weights.reshape(-1).to(hidden_states.dtype)
        sorted_experts, perm = torch.sort(flat_experts)
        token_ids = torch.div(perm, top_k, rounding_mode="floor")

        x_perm = hidden_states.index_select(0, token_ids).contiguous()
        counts = torch.bincount(sorted_experts, minlength=self.num_experts).to(
            torch.int64
        )
        group_list = torch.cumsum(counts, dim=0).contiguous()

        if self.use_fp8:
            gate_up = softfp8_w8a16_grouped_matmul(
                x_perm, self.w1_fp8, self.s1, group_list, "bf16"
            )
        else:
            gate_up = torch_npu.npu_grouped_matmul(
                [x_perm],
                [self.w1_bf16],
                group_list=group_list,
                split_item=2,
                group_type=0,
                group_list_type=0,
            )[0]

        gate, up = gate_up.chunk(2, dim=-1)
        act = (F.silu(gate) * up).contiguous()

        if self.use_fp8:
            down = softfp8_w8a16_grouped_matmul(
                act, self.w2_fp8, self.s2, group_list, "bf16"
            )
        else:
            down = torch_npu.npu_grouped_matmul(
                [act],
                [self.w2_bf16],
                group_list=group_list,
                split_item=2,
                group_type=0,
                group_list_type=0,
            )[0]

        weighted = down * flat_weights.index_select(0, perm).unsqueeze(-1)
        out = torch.zeros(
            (num_tokens, hidden_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        out.index_add_(0, token_ids, weighted)
        if self.tp_size > 1 and dist.is_initialized():
            dist.all_reduce(out)
        return out


def convert_model_layers(
    model,
    model_type: str,
    use_fp8: bool,
    fuse_projections: bool = False,
    tp_rank: int = 0,
    tp_size: int = 1,
):
    """Replace linear and/or MoE blocks in-place (with optional TP sharding) and move to NPU."""
    for layer in model.model.layers:
        if tp_size > 1:
            for attr in ("q_proj", "k_proj", "v_proj"):
                if hasattr(layer.self_attn, attr):
                    setattr(
                        layer.self_attn,
                        attr,
                        shard_linear(
                            getattr(layer.self_attn, attr), tp_rank, tp_size, dim=0
                        ),
                    )
            if hasattr(layer.self_attn, "o_proj"):
                layer.self_attn.o_proj = shard_linear(
                    layer.self_attn.o_proj, tp_rank, tp_size, dim=1
                )
            for h_attr in ("num_heads", "num_attention_heads"):
                if hasattr(layer.self_attn, h_attr):
                    setattr(
                        layer.self_attn,
                        h_attr,
                        getattr(layer.self_attn, h_attr) // tp_size,
                    )
            for kv_attr in ("num_key_value_heads",):
                if hasattr(layer.self_attn, kv_attr):
                    setattr(
                        layer.self_attn,
                        kv_attr,
                        getattr(layer.self_attn, kv_attr) // tp_size,
                    )

        if fuse_projections and all(
            hasattr(layer.self_attn, attr) for attr in ("q_proj", "k_proj", "v_proj")
        ):
            fused_qkv = FusedMultiLinear(
                [
                    layer.self_attn.q_proj,
                    layer.self_attn.k_proj,
                    layer.self_attn.v_proj,
                ],
                use_fp8=use_fp8,
            )
            layer.self_attn.q_proj = _FusedProjectionProxy(fused_qkv, 0)
            layer.self_attn.k_proj = _FusedProjectionProxy(fused_qkv, 1)
            layer.self_attn.v_proj = _FusedProjectionProxy(fused_qkv, 2)
        elif use_fp8:
            for attr in ("q_proj", "k_proj", "v_proj"):
                if hasattr(layer.self_attn, attr):
                    setattr(
                        layer.self_attn,
                        attr,
                        SoftFP8Linear(getattr(layer.self_attn, attr)),
                    )

        if hasattr(layer.self_attn, "o_proj"):
            if use_fp8:
                layer.self_attn.o_proj = SoftFP8Linear(
                    layer.self_attn.o_proj, row_parallel=(tp_size > 1)
                )
            elif tp_size > 1:
                layer.self_attn.o_proj = RowParallelBF16Linear(layer.self_attn.o_proj)

        if model_type == "dense":
            if tp_size > 1:
                for attr in ("gate_proj", "up_proj"):
                    if hasattr(layer.mlp, attr):
                        setattr(
                            layer.mlp,
                            attr,
                            shard_linear(
                                getattr(layer.mlp, attr), tp_rank, tp_size, dim=0
                            ),
                        )
                if hasattr(layer.mlp, "down_proj"):
                    layer.mlp.down_proj = shard_linear(
                        layer.mlp.down_proj, tp_rank, tp_size, dim=1
                    )
            if fuse_projections and all(
                hasattr(layer.mlp, attr) for attr in ("gate_proj", "up_proj")
            ):
                fused_gu = FusedMultiLinear(
                    [layer.mlp.gate_proj, layer.mlp.up_proj], use_fp8=use_fp8
                )
                layer.mlp.gate_proj = _FusedProjectionProxy(fused_gu, 0)
                layer.mlp.up_proj = _FusedProjectionProxy(fused_gu, 1)
            elif use_fp8:
                for attr in ("gate_proj", "up_proj"):
                    if hasattr(layer.mlp, attr):
                        setattr(
                            layer.mlp, attr, SoftFP8Linear(getattr(layer.mlp, attr))
                        )
            if hasattr(layer.mlp, "down_proj"):
                if use_fp8:
                    layer.mlp.down_proj = SoftFP8Linear(
                        layer.mlp.down_proj, row_parallel=(tp_size > 1)
                    )
                elif tp_size > 1:
                    layer.mlp.down_proj = RowParallelBF16Linear(layer.mlp.down_proj)
        elif model_type == "moe":
            if hasattr(layer.mlp, "experts"):
                layer.mlp.experts = FusedNpuMoeExperts(
                    layer.mlp.experts, use_fp8=use_fp8, tp_rank=tp_rank, tp_size=tp_size
                )
    return model


def _to_fp8_linear(mod: nn.Module, row_parallel: bool = False) -> nn.Module:
    if isinstance(mod, RowParallelBF16Linear):
        fp8 = SoftFP8Linear(mod.linear, row_parallel=True)
        if mod.bias is not None:
            fp8.register_buffer("bias", mod.bias.data.to(torch.bfloat16).contiguous())
        return fp8
    if isinstance(mod, nn.Linear):
        return SoftFP8Linear(mod, row_parallel=row_parallel)
    return mod


def convert_bf16_model_to_fp8_inplace(
    model: nn.Module, model_type: str, tp_size: int = 1
):
    """Quantize an already-loaded BF16 model to Soft-FP8 layer-by-layer in place."""
    for layer in model.model.layers:
        if hasattr(layer.self_attn, "q_proj") and isinstance(
            layer.self_attn.q_proj, _FusedProjectionProxy
        ):
            fused = layer.self_attn.q_proj.fused
            fused.proj = _to_fp8_linear(fused.proj)
        else:
            for attr in ("q_proj", "k_proj", "v_proj"):
                if hasattr(layer.self_attn, attr):
                    setattr(
                        layer.self_attn,
                        attr,
                        _to_fp8_linear(getattr(layer.self_attn, attr)),
                    )
        if hasattr(layer.self_attn, "o_proj"):
            layer.self_attn.o_proj = _to_fp8_linear(
                layer.self_attn.o_proj, row_parallel=(tp_size > 1)
            )

        if model_type == "dense":
            if hasattr(layer.mlp, "gate_proj") and isinstance(
                layer.mlp.gate_proj, _FusedProjectionProxy
            ):
                fused = layer.mlp.gate_proj.fused
                fused.proj = _to_fp8_linear(fused.proj)
            else:
                for attr in ("gate_proj", "up_proj"):
                    if hasattr(layer.mlp, attr):
                        setattr(
                            layer.mlp,
                            attr,
                            _to_fp8_linear(getattr(layer.mlp, attr)),
                        )
            if hasattr(layer.mlp, "down_proj"):
                layer.mlp.down_proj = _to_fp8_linear(
                    layer.mlp.down_proj, row_parallel=(tp_size > 1)
                )
        elif model_type == "moe":
            if hasattr(layer.mlp, "experts") and isinstance(
                layer.mlp.experts, FusedNpuMoeExperts
            ):
                layer.mlp.experts.quantize_inplace()
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.synchronize()
    return model


def _make_linear_from_weight(w: torch.Tensor, b: torch.Tensor = None) -> nn.Linear:
    lin = nn.Linear(w.shape[1], w.shape[0], bias=(b is not None), dtype=w.dtype)
    lin.weight.data.copy_(w)
    if b is not None:
        lin.bias.data.copy_(b)
    return lin


def load_qwen3_moe_streaming(
    model_path: str,
    cfg,
    use_fp8: bool,
    fuse_projections: bool,
    tp_rank: int,
    tp_size: int,
):
    """Stream safetensors shards layer-by-layer onto NPU (< 4 GB host RAM, works for full 48L TP=2)."""
    from safetensors import safe_open

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    weight_map = json.load(open(index_path))["weight_map"]
    handles = {}

    def get_handle(fname):
        if fname not in handles:
            if len(handles) >= 4:
                oldest = next(iter(handles))
                handles.pop(oldest)
            handles[fname] = safe_open(
                os.path.join(model_path, fname), framework="pt", device="cpu"
            )
        return handles[fname]

    def load_tensor(key):
        return get_handle(weight_map[key]).get_tensor(key).to(torch.bfloat16)

    def load_slice(key, dim, rank, size):
        sl = get_handle(weight_map[key]).get_slice(key)
        shape = sl.get_shape()
        if size <= 1:
            return sl[:].to(torch.bfloat16)
        chunk = shape[dim] // size
        s, e = rank * chunk, (rank + 1) * chunk
        t = sl[s:e, :] if dim == 0 else sl[:, s:e]
        return t.contiguous().to(torch.bfloat16)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)

    rotary_cls = type(model.model.rotary_emb)
    try:
        model.model.rotary_emb = rotary_cls(config=cfg, device="npu")
    except TypeError:
        model.model.rotary_emb = rotary_cls(config=cfg).to("npu")
    model.model.embed_tokens.weight = nn.Parameter(
        load_tensor("model.embed_tokens.weight").to("npu"), requires_grad=False
    )
    model.model.norm.weight = nn.Parameter(
        load_tensor("model.norm.weight").to("npu"), requires_grad=False
    )
    model.lm_head.weight = nn.Parameter(
        load_tensor("lm_head.weight").to("npu"), requires_grad=False
    )

    num_experts = cfg.num_experts
    for i, layer in enumerate(model.model.layers):
        p = f"model.layers.{i}"
        layer.input_layernorm.weight = nn.Parameter(
            load_tensor(f"{p}.input_layernorm.weight").to("npu"), requires_grad=False
        )
        layer.post_attention_layernorm.weight = nn.Parameter(
            load_tensor(f"{p}.post_attention_layernorm.weight").to("npu"),
            requires_grad=False,
        )
        if hasattr(layer.self_attn, "q_norm"):
            layer.self_attn.q_norm.weight = nn.Parameter(
                load_tensor(f"{p}.self_attn.q_norm.weight").to("npu"),
                requires_grad=False,
            )
        if hasattr(layer.self_attn, "k_norm"):
            layer.self_attn.k_norm.weight = nn.Parameter(
                load_tensor(f"{p}.self_attn.k_norm.weight").to("npu"),
                requires_grad=False,
            )
        layer.mlp.gate.weight = nn.Parameter(
            load_tensor(f"{p}.mlp.gate.weight").to("npu"), requires_grad=False
        )

        qkv_lins = []
        for attr in ("q_proj", "k_proj", "v_proj"):
            w = load_slice(f"{p}.self_attn.{attr}.weight", 0, tp_rank, tp_size)
            bk = f"{p}.self_attn.{attr}.bias"
            b = load_slice(bk, 0, tp_rank, tp_size) if bk in weight_map else None
            qkv_lins.append(_make_linear_from_weight(w, b))

        if fuse_projections:
            fused_qkv = FusedMultiLinear(qkv_lins, use_fp8=use_fp8).to("npu")
            layer.self_attn.q_proj = _FusedProjectionProxy(fused_qkv, 0)
            layer.self_attn.k_proj = _FusedProjectionProxy(fused_qkv, 1)
            layer.self_attn.v_proj = _FusedProjectionProxy(fused_qkv, 2)
        else:
            for attr, lin in zip(("q_proj", "k_proj", "v_proj"), qkv_lins):
                mod = SoftFP8Linear(lin) if use_fp8 else lin
                setattr(layer.self_attn, attr, mod.to("npu"))

        wo = load_slice(f"{p}.self_attn.o_proj.weight", 1, tp_rank, tp_size)
        o_lin = _make_linear_from_weight(wo)
        if use_fp8:
            layer.self_attn.o_proj = SoftFP8Linear(
                o_lin, row_parallel=(tp_size > 1)
            ).to("npu")
        elif tp_size > 1:
            layer.self_attn.o_proj = RowParallelBF16Linear(o_lin).to("npu")
        else:
            layer.self_attn.o_proj = o_lin.to("npu")

        # Stream & shard all experts for layer i directly onto NPU
        w1_list = []
        w2_list = []
        for e_idx in range(num_experts):
            wg = load_slice(
                f"{p}.mlp.experts.{e_idx}.gate_proj.weight", 0, tp_rank, tp_size
            )
            wu = load_slice(
                f"{p}.mlp.experts.{e_idx}.up_proj.weight", 0, tp_rank, tp_size
            )
            wd = load_slice(
                f"{p}.mlp.experts.{e_idx}.down_proj.weight", 1, tp_rank, tp_size
            )
            w1_list.append(torch.cat([wg, wu], dim=0).t().contiguous())
            w2_list.append(wd.t().contiguous())
        w1_npu = torch.stack(w1_list, dim=0).to("npu")
        w2_npu = torch.stack(w2_list, dim=0).to("npu")
        del w1_list, w2_list
        layer.mlp.experts = FusedNpuMoeExperts(
            use_fp8=use_fp8,
            tp_rank=tp_rank,
            tp_size=tp_size,
            w1_gkn=w1_npu,
            w2_gkn=w2_npu,
        )
        del w1_npu, w2_npu

    handles.clear()
    gc.collect()
    model.eval()
    torch.npu.synchronize()
    return model


def load_model(
    model_path: str,
    model_type: str,
    use_fp8: bool,
    num_layers: int,
    fuse_projections: bool = False,
    tp_rank: int = 0,
    tp_size: int = 1,
):
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if num_layers > 0 and num_layers < cfg.num_hidden_layers:
        cfg.num_hidden_layers = num_layers
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if model_type == "moe" and os.path.exists(index_path):
        return load_qwen3_moe_streaming(
            model_path,
            cfg,
            use_fp8=use_fp8,
            fuse_projections=fuse_projections,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
    # Load sequentially across TP ranks so host RAM holds at most one unsharded checkpoint
    model = None
    for r in range(tp_size):
        if tp_rank == r:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                config=cfg,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
            model.eval()
            convert_model_layers(
                model,
                model_type=model_type,
                use_fp8=use_fp8,
                fuse_projections=fuse_projections,
                tp_rank=tp_rank,
                tp_size=tp_size,
            )
            model.to("npu")
            gc.collect()
            torch.npu.synchronize()
        if tp_size > 1 and dist.is_initialized():
            dist.barrier()
    return model


@torch.no_grad()
def bench_prefill(model, vocab_size: int, batch: int, seq_len: int, warmup=3, iters=10):
    torch.manual_seed(1000 + seq_len)
    input_ids = torch.randint(10, vocab_size - 10, (batch, seq_len), device="npu")
    for _ in range(warmup):
        _ = model(input_ids=input_ids, use_cache=False)
    torch.npu.synchronize()

    times_ms = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        _ = model(input_ids=input_ids, use_cache=False)
        e.record()
        torch.npu.synchronize()
        times_ms.append(s.elapsed_time(e))
    times_ms.sort()
    med_ms = times_ms[len(times_ms) // 2]
    tok_s = (batch * seq_len) / (med_ms * 1e-3)
    return med_ms, tok_s


@torch.no_grad()
def bench_decode(
    model,
    vocab_size: int,
    batch: int,
    prompt_len=64,
    decode_steps=20,
    warmup_steps=5,
    use_npu_graph=False,
):
    torch.manual_seed(2000 + batch)
    prompt_ids = torch.randint(10, vocab_size - 10, (batch, prompt_len), device="npu")

    fallback_reason = None
    if use_npu_graph:
        try:
            from transformers import StaticCache

            max_cache_len = prompt_len + warmup_steps + decode_steps + 16
            pkv = StaticCache(config=model.config, max_cache_len=max_cache_len)
            cache_pos = torch.arange(prompt_len, device="npu", dtype=torch.long)
            out = model(
                input_ids=prompt_ids,
                past_key_values=pkv,
                cache_position=cache_pos,
                use_cache=True,
            )
            next_tok = out.logits[:, -1:, :].argmax(dim=-1).contiguous()
            cur_pos = torch.tensor([prompt_len], device="npu", dtype=torch.long)
            for _ in range(warmup_steps):
                out = model(
                    input_ids=next_tok,
                    past_key_values=pkv,
                    cache_position=cur_pos,
                    use_cache=True,
                )
                next_tok.copy_(out.logits[:, -1:, :].argmax(dim=-1))
                cur_pos.add_(1)
            torch.npu.synchronize()

            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                static_out = model(
                    input_ids=next_tok,
                    past_key_values=pkv,
                    cache_position=cur_pos,
                    use_cache=True,
                )
            torch.npu.synchronize()
            g.replay()
            torch.npu.synchronize()
            next_tok.copy_(static_out.logits[:, -1:, :].argmax(dim=-1))
            cur_pos.add_(1)

            step_ms = []
            for _ in range(decode_steps):
                s = torch.npu.Event(enable_timing=True)
                e = torch.npu.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                torch.npu.synchronize()
                next_tok.copy_(static_out.logits[:, -1:, :].argmax(dim=-1))
                cur_pos.add_(1)
                step_ms.append(s.elapsed_time(e))
            del g, static_out, pkv
            step_ms.sort()
            med_ms = step_ms[len(step_ms) // 2]
            tok_s = batch / (med_ms * 1e-3)
            return med_ms, tok_s, "npu_graph_autoregressive", None
        except Exception as exc:
            fallback_reason = str(exc)
            if not dist.is_initialized() or dist.get_rank() == 0:
                print(f"  [NPUGraph fallback to eager for B={batch}: {exc}]")

    out = model(input_ids=prompt_ids, use_cache=True)
    pkv = out.past_key_values
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)

    for _ in range(warmup_steps):
        out = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    torch.npu.synchronize()

    step_ms = []
    for _ in range(decode_steps):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        out = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
        e.record()
        torch.npu.synchronize()
        pkv = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        step_ms.append(s.elapsed_time(e))
    step_ms.sort()
    med_ms = step_ms[len(step_ms) // 2]
    tok_s = batch / (med_ms * 1e-3)
    return med_ms, tok_s, "eager", fallback_reason


@torch.no_grad()
def eval_model_outputs(model, tokenizer, max_new_tokens=32):
    # 1. Perplexity on real text passage
    enc = tokenizer(PPL_PASSAGE, return_tensors="pt").to("npu")
    out = model(input_ids=enc["input_ids"], use_cache=False)
    logits = out.logits[:, :-1, :].float()
    labels = enc["input_ids"][:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
    ppl = math.exp(loss.item())

    # 2. Next-token logits + greedy generation on real prompts
    prompt_logits = []
    prompt_gens = []
    for p in EVAL_PROMPTS:
        ids = tokenizer(p, return_tensors="pt")["input_ids"].to("npu")
        cur_logits = (
            model(input_ids=ids, use_cache=False).logits[0, -1, :].float().cpu()
        )
        prompt_logits.append(cur_logits)
        gen = model.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        prompt_gens.append(gen[0, ids.shape[1] :].cpu().tolist())
    return {
        "ppl": ppl,
        "logits": prompt_logits,
        "gens": prompt_gens,
        "passage_logits": logits[0].cpu(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="E2E BF16 vs Soft-FP8 benchmark & accuracy validation on Ascend NPU"
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--model-type", choices=["dense", "moe"], required=True)
    parser.add_argument(
        "--num-layers",
        type=int,
        default=0,
        help="Optional layer count override (0 = full model)",
    )
    parser.add_argument("--prefill-lens", type=str, default="512,1024,2048")
    parser.add_argument("--decode-batches", type=str, default="1,8,16,32")
    parser.add_argument(
        "--fuse-projections",
        action="store_true",
        help="Fuse QKV and gate+up projections identically for both BF16 and Soft-FP8 (matches SGLang)",
    )
    parser.add_argument(
        "--use-npu-graph",
        action="store_true",
        help="Capture decode steps in torch.npu.NPUGraph with StaticCache for both BF16 and Soft-FP8",
    )
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    tp_size = int(os.environ.get("WORLD_SIZE", "1"))
    tp_rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    if tp_size > 1:
        dist.init_process_group(backend="hccl")
    is_main = tp_rank == 0

    prefill_lens = [int(x) for x in args.prefill_lens.split(",") if x]
    decode_batches = [int(x) for x in args.decode_batches.split(",") if x]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    vocab_size = cfg.vocab_size
    used_layers = (
        args.num_layers
        if (args.num_layers > 0 and args.num_layers < cfg.num_hidden_layers)
        else cfg.num_hidden_layers
    )

    if is_main:
        print(
            f"\n=== E2E Benchmark: {args.model} ({args.model_type}, {used_layers}/{cfg.num_hidden_layers} layers, TP={tp_size}, graph={args.use_npu_graph}) ==="
        )

    bench_data = {
        "bf16": {"prefill": {}, "decode": {}},
        "fp8": {"prefill": {}, "decode": {}},
    }
    eval_data = {}

    model = None
    for mode, use_fp8 in [("bf16", False), ("fp8", True)]:
        t0 = time.time()
        if not use_fp8:
            model = load_model(
                args.model,
                args.model_type,
                use_fp8=False,
                num_layers=args.num_layers,
                fuse_projections=args.fuse_projections,
                tp_rank=tp_rank,
                tp_size=tp_size,
            )
            action = "Loaded"
        else:
            model = convert_bf16_model_to_fp8_inplace(
                model, model_type=args.model_type, tp_size=tp_size
            )
            action = "Quantized in-place"
        mem_gb = torch.npu.memory_allocated() / (1024**3)
        if is_main:
            print(
                f"\n[{mode.upper()}] {action} in {time.time() - t0:.1f}s | NPU memory/rank: {mem_gb:.2f} GB"
            )

        eval_data[mode] = eval_model_outputs(model, tokenizer, max_new_tokens=32)
        if is_main:
            print(f"[{mode.upper()}] Passage PPL: {eval_data[mode]['ppl']:.4f}")

        for sl in prefill_lens:
            if tp_size > 1:
                dist.barrier()
            ms, tps = bench_prefill(model, vocab_size, batch=1, seq_len=sl)
            bench_data[mode]["prefill"][sl] = {
                "ms": round(ms, 3),
                "tok_s": round(tps, 1),
            }
            if is_main:
                print(f"  Prefill B=1, S={sl:4d}: {ms:7.2f} ms ({tps:8.1f} tok/s)")

        for bs in decode_batches:
            if tp_size > 1:
                dist.barrier()
            ms, tps, actual_mode, fallback_reason = bench_decode(
                model, vocab_size, batch=bs, use_npu_graph=args.use_npu_graph
            )
            bench_data[mode]["decode"][bs] = {
                "ms": round(ms, 3),
                "tok_s": round(tps, 1),
                "mode": actual_mode,
                "fallback_reason": fallback_reason,
            }
            if is_main:
                print(
                    f"  Decode  B={bs:2d} [{actual_mode}]: {ms:7.2f} ms/step ({tps:8.1f} tok/s)"
                )

    del model
    gc.collect()
    torch.npu.empty_cache()

    if is_main:
        # Accuracy comparison
        cos_sims = []
        top1_matches = 0
        top5_matches = 0
        tok_match = 0
        tok_total = 0
        for l_bf, l_fp, g_bf, g_fp in zip(
            eval_data["bf16"]["logits"],
            eval_data["fp8"]["logits"],
            eval_data["bf16"]["gens"],
            eval_data["fp8"]["gens"],
        ):
            cos = F.cosine_similarity(l_bf.unsqueeze(0), l_fp.unsqueeze(0)).item()
            cos_sims.append(cos)
            if l_bf.argmax().item() == l_fp.argmax().item():
                top1_matches += 1
            if l_fp.argmax().item() in l_bf.topk(5).indices.tolist():
                top5_matches += 1
            for a, b in zip(g_bf, g_fp):
                tok_total += 1
                if a == b:
                    tok_match += 1

        p_bf = eval_data["bf16"]["passage_logits"]
        p_fp = eval_data["fp8"]["passage_logits"]
        passage_cos = F.cosine_similarity(p_bf, p_fp, dim=-1).mean().item()
        passage_top1 = (
            (p_bf.argmax(dim=-1) == p_fp.argmax(dim=-1)).float().mean().item()
        )

        print("\n" + "=" * 86)
        print(f"{'E2E Summary':28s} {'BF16':>14s} {'Soft-FP8':>14s} {'% of BF16':>12s}")
        print("-" * 86)
        for sl in prefill_lens:
            b = bench_data["bf16"]["prefill"][sl]
            f = bench_data["fp8"]["prefill"][sl]
            pct = 100.0 * f["tok_s"] / b["tok_s"]
            print(
                f"{f'Prefill (B=1, S={sl})':28s} {b['tok_s']:10.1f} t/s {f['tok_s']:10.1f} t/s {pct:11.1f}%"
            )
        decode_comparisons = {}
        for bs in decode_batches:
            b = bench_data["bf16"]["decode"][bs]
            f = bench_data["fp8"]["decode"][bs]
            same_mode = b["mode"] == f["mode"]
            if same_mode:
                pct = round(100.0 * f["tok_s"] / b["tok_s"], 2)
                pct_str = f"{pct:11.1f}%"
                label = f"Decode (B={bs}, {b['mode']})"
            else:
                pct = None
                pct_str = f"N/A (mixed)"
                label = f"Decode (B={bs}, {b['mode']} vs {f['mode']})"
            decode_comparisons[bs] = {
                "bf16_mode": b["mode"],
                "fp8_mode": f["mode"],
                "same_mode": same_mode,
                "pct_of_bf16": pct,
            }
            print(
                f"{label:28s} {b['tok_s']:10.1f} t/s {f['tok_s']:10.1f} t/s {pct_str:>12s}"
            )
        print("-" * 86)
        print(
            f"Accuracy: PPL BF16={eval_data['bf16']['ppl']:.4f} vs FP8={eval_data['fp8']['ppl']:.4f} | "
            f"Passage cos={passage_cos:.6f}, top1={100*passage_top1:.1f}% | "
            f"Prompt cos={sum(cos_sims)/len(cos_sims):.6f}, top1={top1_matches}/{len(cos_sims)}, "
            f"greedy_tok_match={tok_match}/{tok_total} ({100*tok_match/max(1,tok_total):.1f}%)"
        )

        summary = {
            "model": args.model,
            "model_type": args.model_type,
            "num_layers": used_layers,
            "tp_size": tp_size,
            "fuse_projections": args.fuse_projections,
            "requested_use_npu_graph": args.use_npu_graph,
            "device": torch.npu.get_device_name(0),
            "bench": bench_data,
            "decode_comparisons": decode_comparisons,
            "accuracy": {
                "ppl_bf16": round(eval_data["bf16"]["ppl"], 5),
                "ppl_fp8": round(eval_data["fp8"]["ppl"], 5),
                "passage_logit_cosine": round(passage_cos, 6),
                "passage_top1_agree": round(passage_top1, 4),
                "prompt_logit_cosine": round(sum(cos_sims) / len(cos_sims), 6),
                "prompt_top1_agree": f"{top1_matches}/{len(cos_sims)}",
                "prompt_top5_agree": f"{top5_matches}/{len(cos_sims)}",
                "greedy_token_match": f"{tok_match}/{tok_total}",
            },
        }
        if args.out_json:
            with open(args.out_json, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"Saved E2E summary to {args.out_json}")

    if tp_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
