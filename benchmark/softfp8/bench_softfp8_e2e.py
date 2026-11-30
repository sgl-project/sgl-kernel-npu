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
import time

import sgl_kernel_npu  # noqa: F401
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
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
    q = q.view(k_pad, n_pad)[:k, :n].to(torch.float8_e4m3fn)
    return q.view(torch.uint8).contiguous(), scale.to(torch.float32).contiguous()


def quantize_weight_3d_blockwise_fp8(weight_gkn: torch.Tensor):
    """Vectorized blockwise 128x128 FP8 E4M3FN quantization for [G, K, N] expert weights."""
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
    q = q.view(g, k_pad, n_pad)[:, :k, :n].to(torch.float8_e4m3fn)
    return q.view(torch.uint8).contiguous(), scale.to(torch.float32).contiguous()


class SoftFP8Linear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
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
        out = torch.ops.npu.softfp8_w8a16_matmul(
            x_2d, self.weight_fp8, self.weight_scale, "bf16"
        )
        if self.bias is not None:
            out.add_(self.bias)
        return out.view(*orig_shape[:-1], out.shape[-1])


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

    def __init__(self, experts_mod: nn.Module, use_fp8: bool):
        super().__init__()
        self.num_experts = experts_mod.num_experts
        self.hidden_dim = experts_mod.hidden_dim
        self.intermediate_dim = experts_mod.intermediate_dim
        self.use_fp8 = use_fp8

        # gate_up_proj: [G, 2*I, H] -> [G, H, 2*I]; down_proj: [G, H, I] -> [G, I, H]
        w1 = experts_mod.gate_up_proj.data.transpose(1, 2).contiguous()
        w2 = experts_mod.down_proj.data.transpose(1, 2).contiguous()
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
            gate_up = torch.ops.npu.softfp8_w8a16_grouped_matmul(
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
            down = torch.ops.npu.softfp8_w8a16_grouped_matmul(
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
        return out


def convert_model_layers(
    model, model_type: str, use_fp8: bool, fuse_projections: bool = False
):
    """Replace linear and/or MoE blocks in-place and move to NPU."""
    for layer in model.model.layers:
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
            if use_fp8 and hasattr(layer.self_attn, "o_proj"):
                layer.self_attn.o_proj = SoftFP8Linear(layer.self_attn.o_proj)
        elif use_fp8:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(layer.self_attn, attr):
                    setattr(
                        layer.self_attn,
                        attr,
                        SoftFP8Linear(getattr(layer.self_attn, attr)),
                    )
        if model_type == "dense":
            if fuse_projections and all(
                hasattr(layer.mlp, attr) for attr in ("gate_proj", "up_proj")
            ):
                fused_gu = FusedMultiLinear(
                    [layer.mlp.gate_proj, layer.mlp.up_proj], use_fp8=use_fp8
                )
                layer.mlp.gate_proj = _FusedProjectionProxy(fused_gu, 0)
                layer.mlp.up_proj = _FusedProjectionProxy(fused_gu, 1)
                if use_fp8 and hasattr(layer.mlp, "down_proj"):
                    layer.mlp.down_proj = SoftFP8Linear(layer.mlp.down_proj)
            elif use_fp8:
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    if hasattr(layer.mlp, attr):
                        setattr(
                            layer.mlp, attr, SoftFP8Linear(getattr(layer.mlp, attr))
                        )
        elif model_type == "moe":
            if hasattr(layer.mlp, "experts"):
                layer.mlp.experts = FusedNpuMoeExperts(
                    layer.mlp.experts, use_fp8=use_fp8
                )
    return model


def load_model(
    model_path: str,
    model_type: str,
    use_fp8: bool,
    num_layers: int,
    fuse_projections: bool = False,
):
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if num_layers > 0 and num_layers < cfg.num_hidden_layers:
        cfg.num_hidden_layers = num_layers
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=cfg,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    convert_model_layers(
        model, model_type=model_type, use_fp8=use_fp8, fuse_projections=fuse_projections
    )
    model.to("npu")
    torch.npu.synchronize()
    return model


@torch.no_grad()
def bench_prefill(model, vocab_size: int, batch: int, seq_len: int, warmup=3, iters=10):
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
    model, vocab_size: int, batch: int, prompt_len=64, decode_steps=20, warmup_steps=5
):
    prompt_ids = torch.randint(10, vocab_size - 10, (batch, prompt_len), device="npu")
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
    return med_ms, tok_s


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
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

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

    print(
        f"\n=== E2E Benchmark: {args.model} ({args.model_type}, {used_layers}/{cfg.num_hidden_layers} layers, TP=1) ==="
    )

    bench_data = {
        "bf16": {"prefill": {}, "decode": {}},
        "fp8": {"prefill": {}, "decode": {}},
    }
    eval_data = {}

    for mode, use_fp8 in [("bf16", False), ("fp8", True)]:
        t0 = time.time()
        model = load_model(
            args.model,
            args.model_type,
            use_fp8=use_fp8,
            num_layers=args.num_layers,
            fuse_projections=args.fuse_projections,
        )
        mem_gb = torch.npu.memory_allocated() / (1024**3)
        print(
            f"\n[{mode.upper()}] Loaded in {time.time() - t0:.1f}s | NPU memory: {mem_gb:.2f} GB"
        )

        eval_data[mode] = eval_model_outputs(model, tokenizer, max_new_tokens=32)
        print(f"[{mode.upper()}] Passage PPL: {eval_data[mode]['ppl']:.4f}")

        for sl in prefill_lens:
            ms, tps = bench_prefill(model, vocab_size, batch=1, seq_len=sl)
            bench_data[mode]["prefill"][sl] = {
                "ms": round(ms, 3),
                "tok_s": round(tps, 1),
            }
            print(f"  Prefill B=1, S={sl:4d}: {ms:7.2f} ms ({tps:8.1f} tok/s)")

        for bs in decode_batches:
            ms, tps = bench_decode(model, vocab_size, batch=bs)
            bench_data[mode]["decode"][bs] = {
                "ms": round(ms, 3),
                "tok_s": round(tps, 1),
            }
            print(f"  Decode  B={bs:2d}      : {ms:7.2f} ms/step ({tps:8.1f} tok/s)")

        del model
        gc.collect()
        torch.npu.empty_cache()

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
    passage_top1 = (p_bf.argmax(dim=-1) == p_fp.argmax(dim=-1)).float().mean().item()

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
    for bs in decode_batches:
        b = bench_data["bf16"]["decode"][bs]
        f = bench_data["fp8"]["decode"][bs]
        pct = 100.0 * f["tok_s"] / b["tok_s"]
        print(
            f"{f'Decode  (B={bs})':28s} {b['tok_s']:10.1f} t/s {f['tok_s']:10.1f} t/s {pct:11.1f}%"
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
        "fuse_projections": args.fuse_projections,
        "device": torch.npu.get_device_name(0),
        "bench": bench_data,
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


if __name__ == "__main__":
    main()
