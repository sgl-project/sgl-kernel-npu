"""Isolated real SGLang KDA layer replay. No server, MoE, or token generation."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from safetensors import safe_open
from sglang.srt.hardware_backend.npu.attention.ascend_kda_backend import AscendKDAAttnBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.models.glm5_next import Glm5NextLinearAttention
from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention
from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.srt.plugins import load_plugins


class Projection(torch.nn.Module):
    """Single rank BF16 projection with SGLang's output/bias contract."""

    def __init__(self, w):
        super().__init__()
        self.register_buffer("weight", w)

    def forward(self, x):
        return F.linear(x, self.weight), None


class IsolatedBackend(AscendKDAAttnBackend):
    # Keep the real decode, gate handoff and tracking logic. Only one layer
    # is resident so the benchmark owns its state instead of ModelRunner.
    def __init__(self, cache, metadata):
        self.cache = cache
        self.forward_metadata = metadata

    def state_layer_cache(self, layer_id):
        assert layer_id == 0
        return self.cache


class LayerCache:
    def __init__(self, heads):
        self.conv = [torch.zeros(1, 3, 384 * heads, dtype=torch.bfloat16, device="npu")]
        self.temporal = torch.zeros(1, heads, 128, 128, dtype=torch.bfloat16,
                                    device="npu").transpose(-1, -2)


def load_layer(root, count, token_ids=None):
    config = json.loads((root / "config.json").read_text())
    config = config.get("text_config", config)
    kda = config["linear_attn_config"]
    h = kda["num_heads"]
    assert kda["head_dim"] == 128 and kda["short_conv_kernel_size"] == 4
    kimi = config["model_type"] == "kimi_linear"
    cls = KimiK3DeltaAttention if kimi else Glm5NextLinearAttention
    prefix = "language_model.model" if kimi else "model.language_model"
    mapping = json.loads((root / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]

    def read(key, rows=None):
        file = (root / mapping[key]).resolve()
        if not file.is_relative_to(root.resolve()):
            raise ValueError("unexpected checkpoint path")
        with safe_open(file, framework="pt") as f:
            t = f.get_tensor(key) if rows is None else f.get_slice(key)[1:1 + rows]
            return t.npu()

    def weight(name):
        key = prefix + ".layers.0.self_attn." + name
        t = read(key)
        if t.dtype == torch.int8:
            scale = read(key + "_scale")
            offset = read(key + "_offset")
            assert not offset.count_nonzero().item(), "asymmetric checkpoint not supported"
            t = (t.float() * scale).bfloat16()
        return t

    # Materialize only the attention submodule. Distributed linear wrappers
    # are replaced with single-rank BF16 projections of the loaded weights.
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.head_dim = 128
    model.do_fuse_qkvbfg = False
    qkv = Projection(torch.cat([weight(c + "_proj.weight") for c in "qkv"]))
    if kimi:
        model.use_full_rank_gate = True
        model._qkvg_gate_float_shard = True
        model._kda_hip_fused_decode_ready = False
        model._kda_fused_decode_ready = False
        model._bfa_w = model._o_proj_out_buffer = None
        model.fused_qkv_proj = qkv
        model.g_proj = Projection(weight("g_proj.weight"))
    else:
        model.fuse_bfg = False
        model._kda_fused_decode_max_tokens = 0
        model.qkv_proj = qkv
        model.g_a_proj = Projection(weight("g_a_proj.weight"))
        model.g_b_proj = Projection(weight("g_b_proj.weight"))
    gate = "" if kimi else "forget_gate."
    model.f_a_proj = Projection(weight(gate + "f_a_proj.weight"))
    model.f_b_proj = Projection(weight(gate + "f_b_proj.weight"))
    model.b_proj = Projection(weight("b_proj.weight"))
    model.o_proj = Projection(weight("o_proj.weight"))
    conv = torch.cat([weight(c + "_conv1d.weight").view(-1, 4) for c in "qkv"])
    # Kimi K3 loader narrows its 128-element checkpoint to the first H heads.
    model.attn = RadixLinearAttention(
        0, h, h, h, 128, 128, 128, conv_weights=conv,
        A_log=weight(gate + "A_log").float().flatten()[:h].view(1, 1, h, 1),
        dt_bias=weight(gate + "dt_bias").float().flatten(), lower_bound=kda["gate_lower_bound"],
    )
    emb_key = prefix + ".embed_tokens.weight"
    if token_ids is None:
        emb = read(emb_key, count)
    else:
        # Gather just the requested rows, preserving repeats and prompt order.
        file = (root / mapping[emb_key]).resolve()
        if not file.is_relative_to(root.resolve()):
            raise ValueError("unexpected checkpoint path")
        with safe_open(file, framework="pt") as f:
            table = f.get_slice(emb_key)
            if any(type(i) is not int or not 0 <= i < table.get_shape()[0] for i in token_ids):
                raise ValueError("invalid embedding index")
            rows = {i: table[i:i + 1] for i in sorted(set(token_ids))}
            emb = torch.cat([rows[i] for i in token_ids]).npu()
    gamma = read(prefix + ".layers.0.input_layernorm.weight")
    eps = config["rms_norm_eps"]
    hidden = F.rms_norm(emb.float(), (emb.shape[-1],), gamma.float(), eps).bfloat16()
    return model, weight("o_norm.weight"), hidden, eps, kimi


def reference(model, norm, x, batch, hist, state, eps, kimi):
    qkv, beta, a, z = model.forward_qkvbfg_fused(x) if kimi else model.forward_qkvbfg(x, batch)
    layer = model.attn
    seq = torch.cat((hist[0], qkv))
    hist.copy_(seq[1:].unsqueeze(0))
    raw = (seq.float() * layer.conv_weights.T.float()).sum(0)
    q, k, v = F.silu(raw).bfloat16().float().view(3, -1, 128)
    q = q * torch.rsqrt(q.square().sum(-1, True) + 1e-6) * 128**-0.5
    k = k * torch.rsqrt(k.square().sum(-1, True) + 1e-6)
    logits = (a.float() + layer.dt_bias).view(-1, 128) * layer.A_log.view(-1, 1).exp()
    decay = (layer.lower_bound * logits.sigmoid()).exp()
    work = state[0].float() * decay[:, None]
    delta = (v - (work * k[:, None]).sum(-1)) * beta.float().view(-1, 1).sigmoid()
    work = work + delta[..., None] * k[:, None]
    state[0].copy_(work)
    r = (work * q[:, None]).sum(-1).bfloat16().float()
    r = F.rms_norm(r, (128,), norm.float(), eps) * z.float().view(-1, 128).sigmoid()
    return model.o_proj(r.bfloat16().view(1, -1))[0]


def unpack_state(cache, bits):
    state = cache.temporal.cpu().float()
    if bits:
        lanes = 16 // bits
        packed = cache.kda_decode_residual.cpu().view(torch.int16).int().view(1, state.size(1), -1, 1, 64)
        shift = torch.arange(lanes, dtype=torch.int32).view(1, 1, 1, lanes, 1) * bits
        codes = (packed >> shift) & ((1 << bits) - 1)
        sign = 1 << (bits - 1)
        delta = ((codes ^ sign) - sign) << (16 - bits)
        correction = delta.view_as(state).transpose(-1, -2)
        state = (state.view(torch.int32) + correction).view(torch.float32)
    return state.double()


def choose_narrow(prefix):
    """Use only observed tokens. Use full dither for repetitive windows."""
    if len(prefix) < 256:
        return True
    tail = prefix[-256:]
    unique = len(set(zip(tail, tail[1:], tail[2:], tail[3:])))
    return 4 * unique >= 3 * (len(tail) - 3)


@torch.no_grad()
def run(root, count, drift_interval=0, fp32_cache=False, bits=0, fp16_cache=False, dither=False, token_ids=None, graph_refs=False, adaptive=False):
    model, norm, hidden, eps, kimi = load_layer(root, count, token_ids)
    h = model.attn.num_v_heads
    cache = LayerCache(h)
    idx = torch.zeros(1, dtype=torch.int32, device="npu")
    meta = ForwardMetadata(query_start_loc=torch.arange(2, device="npu", dtype=torch.int32),
                           mamba_cache_indices=idx)
    backend = IsolatedBackend(cache, meta)
    model.o_norm = FusedRMSNormGated(128, eps=eps, activation="sigmoid", device="npu",
                                     dtype=torch.bfloat16)
    model.o_norm.weight.copy_(norm)
    hybrid = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
    hybrid.full_attn_layers = []
    hybrid.linear_attn_backend = backend
    batch = ForwardBatch(forward_mode=ForwardMode.DECODE, batch_size=1,
                         input_ids=idx.clone(), req_pool_indices=idx, seq_lens=idx + 1,
                         out_cache_loc=idx, seq_lens_sum=1)
    hist, state = cache.conv[0].clone(), cache.temporal.clone()
    if bits:
        cache.kda_decode_residual = torch.zeros((1, h, 2048 * bits), dtype=torch.uint8, device="npu")
    if adaptive:
        cache.kda_narrow = torch.ones(1, dtype=torch.int32, device="npu")
        observed = token_ids if token_ids is not None else range(1, count + 1)
        narrow = True
    cache.kda_dither = dither
    if fp16_cache:
        cache.temporal = cache.temporal.half()
    if fp32_cache:
        cache.temporal = cache.temporal.float()
    if hidden.shape[0] != count:
        raise ValueError("requested token count exceeds available embeddings")
    if drift_interval:
        # Identical weights, inputs and gate math. Only the persistent state
        # precision changes between these two independent trajectories.
        fp_hist, fp_state = hist.clone(), state.float()
    buf = hidden[:1].clone()

    def invoke():
        if kimi:
            return model(buf, positions=idx, forward_batch=batch, zero_allocator=None)
        return model(buf, forward_batch=batch)

    with forward_context(ForwardContext(attn_backend=hybrid)):
        invoke()
        assert model.attn._k3_onorm_consumed
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream(), auto_dispatch_capture=True):
            out = invoke()
        cache.conv[0].zero_()
        cache.temporal.zero_()
        if bits:
            cache.kda_decode_residual.zero_()
        if graph_refs:
            ref_graph = torch.npu.NPUGraph()
            with torch.npu.graph(ref_graph, stream=torch.npu.current_stream(), auto_dispatch_capture=True):
                ref = reference(model, norm, buf, batch, hist, state, eps, kimi)
                fp_out = reference(model, norm, buf, batch, fp_hist, fp_state, eps, kimi)
            for tensor in (hist, state, fp_hist, fp_state):
                tensor.zero_()
        for step in range(count):
            if adaptive and step and step % 256 == 0:
                # Scheduler metadata changes outside capture. No device readback.
                selected = choose_narrow(observed[step - 256:step])
                if selected != narrow:
                    narrow = selected
                    cache.kda_narrow.fill_(int(narrow))
            buf.copy_(hidden[step:step + 1])
            if graph_refs:
                ref_graph.replay()
            else:
                ref = reference(model, norm, buf, batch, hist, state, eps, kimi)
            graph.replay()
            if drift_interval:
                if not graph_refs:
                    fp_out = reference(model, norm, buf, batch, fp_hist, fp_state, eps, kimi)
                if (step + 1) % drift_interval and step + 1 not in (1, 32, 128, count):
                    continue
            actual = out.cpu().double()
            target = ref.cpu().double()
            s, r = unpack_state(cache, bits), state.cpu().double()
            torch.testing.assert_close(cache.conv[0].cpu(), hist.cpu(), rtol=0, atol=0)
            if not torch.isfinite(actual).all() or not torch.isfinite(s).all():
                raise ArithmeticError("non-finite layer or state output")
            drift = {"cache_dtype": str(cache.temporal.dtype), "residual_bits": bits, "dither": dither}
            if adaptive:
                drift["narrow"] = narrow
            if drift_interval:
                torch.testing.assert_close(fp_hist.cpu(), hist.cpu(), rtol=0, atol=0)
                for key, left, right in (
                    ("state", s, r), ("out", actual, target),
                    ("state_vs_fp32", s, fp_state.cpu().double()),
                    ("ref_state_vs_fp32", r, fp_state.cpu().double()),
                    ("out_vs_fp32", actual, fp_out.cpu().double()),
                    ("ref_out_vs_fp32", target, fp_out.cpu().double()),
                ):
                    err = left - right
                    drift[key + "_rel_l2"] = (err.norm() / right.norm().clamp_min(1e-20)).item()
                    drift[key + "_max_abs"] = err.abs().max().item()
            print(json.dumps(dict(model=root.name, step=step, heads=h, **drift,
                                  out_abs=(actual - target).abs().max().item(),
                                  out_cos=F.cosine_similarity(actual, target).item(),
                                  state_abs=(s - r).abs().max().item(),
                                  state_cos=F.cosine_similarity(s.flatten(), r.flatten(), dim=0).item(),
                                  history_exact=True), allow_nan=False), flush=True)

        if drift_interval:
            return

        # Fixed-input graph timings including the in/out projections.
        # These are not language-model TPOT or generated-token throughput.
        split = torch.npu.NPUGraph()
        with torch.npu.graph(split, stream=torch.npu.current_stream(), auto_dispatch_capture=True):
            split_out = reference(model, norm, buf, batch, hist, state, eps, kimi)
        for i in range(17):
            buf.copy_(hidden[i % count:i % count + 1])
            hist.zero_()
            state.zero_()
            cache.conv[0].zero_()
            cache.temporal.zero_()
            if bits:
                cache.kda_decode_residual.zero_()
            timing = {}
            order = [("split", split), ("cce", graph)]
            for name, replay in (order if i % 2 else reversed(order)):
                begin = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                begin.record()
                for _ in range(16):
                    replay.replay()
                end.record()
                end.synchronize()
                timing[name + "_us"] = begin.elapsed_time(end) * 1000 / 16
            if i >= 2:
                print(json.dumps(dict(model=root.name, sample=i - 2, cache_dtype=str(cache.temporal.dtype),
                                      residual_bits=bits, dither=dither, **timing)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--prompts", type=Path, help="Replay the first token-ID array from a service benchmark JSON")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--adaptive", action="store_true", help="Update the R4 slot flag from past token diversity")
    parser.add_argument("--graph-refs", action="store_true", help="Replay both split references in a second graph")
    parser.add_argument("--drift-interval", type=int, default=0,
                        help="Track FP32-state reference at this interval, skipping graph timing")
    parser.add_argument("--fp32-cache", action="store_true",
                        help="Run CCE with FP32 temporal state alongside both split references")
    parser.add_argument("--residual-bits", type=int, choices=[0, 2, 4], default=0)
    parser.add_argument("--fp16-cache", action="store_true", help="Experimental KV-only FP16 storage")
    parser.add_argument("--dither", action="store_true")
    parser.add_argument("--compare-caches", action="store_true",
                        help="Time all decode storage variants on the same first-layer inputs")
    args = parser.parse_args()
    if sum((args.fp16_cache, args.fp32_cache, args.dither, bool(args.residual_bits), args.compare_caches)) > 1:
        parser.error("choose one cache mode")
    if args.adaptive and (args.residual_bits != 4 or not args.drift_interval):
        parser.error("--adaptive requires --residual-bits 4 and --drift-interval")
    if args.graph_refs and not args.drift_interval:
        parser.error("--graph-refs requires --drift-interval")
    if args.compare_caches and args.drift_interval:
        parser.error("--compare-caches is a timing pass")
    if args.fp32_cache and not args.drift_interval:
        parser.error("--fp32-cache requires --drift-interval")
    if args.count < 1 or args.drift_interval < 0:
        parser.error("count must be positive and drift interval nonnegative")
    ids = None
    if args.prompts:
        prompts = json.loads(args.prompts.read_text())
        if not isinstance(prompts, list) or not prompts or not isinstance(prompts[0], list) or len(prompts[0]) < args.count:
            parser.error("expected at least --count token IDs in the first prompt")
        ids = prompts[0][:args.count]
    load_plugins()
    with torch.npu.stream(torch.npu.Stream()):
        if args.compare_caches:
            for params in ({}, {"dither": True}, {"bits": 2}, {"bits": 4},
                           {"fp16_cache": True}, {"fp32_cache": True}):
                run(args.root, args.count, token_ids=ids, **params)
        else:
            run(args.root, args.count, args.drift_interval, args.fp32_cache, args.residual_bits,
                args.fp16_cache, args.dither, ids, args.graph_refs, args.adaptive)
