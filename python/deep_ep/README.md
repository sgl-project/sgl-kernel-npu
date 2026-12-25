# DeepEP-Ascend

<div align="center">

[![Platform](https://img.shields.io/badge/Platform-A2%20%7C%20A3%20%7C%20A5-blue)]()
[![CANN](https://img.shields.io/badge/CANN-9.1.0%20%7C%209.2.0-green)]()
[![Python](https://img.shields.io/badge/Python-3.9%2B-yellow)]()

English | [中文](#中文)

[Normal API](doc/NORMAL_API.md) · [Low-Latency API](doc/LOW_LATENCY_API.md) · [Fused MoE](doc/FUSED_DEEP_MOE.md) · [A2 Guide](doc/A2_DEEPEP.md)

</div>

---

## English

### Introduction

**DeepEP-Ascend** is the Ascend NPU implementation of [DeepEP](https://github.com/deepseek-ai/DeepEP), providing highly optimized Expert Parallelism (EP) communication kernels for Mixture-of-Experts (MoE) models on Ascend hardware. It supports two communication modes:

- **Normal Mode**: High-throughput MoE dispatch and combine kernels for training and prefill phases.
- **Low-Latency Mode**: Low-latency MoE dispatch and combine kernels for inference decode.

DeepEP-Ascend uses a **strategy-based architecture** that allows flexible selection of communication implementations via environment variables, supporting various hardware topologies (A2, A3, A5) and communication backends (HCCS, RDMA, AlltoAll).

### Software and Hardware

Supported Hardware Models: Atlas A2, A3, and A5. CI validates CANN 9.1.0 and 9.2.0 on all three platforms. CANN 9.0.0 and earlier are no longer supported.

Platform: aarch64/x86

Supporting Software:
- Driver (per platform): A2 HDK ≥ 25.3.RC1; A3 HDK > 25.5.1; A5 HDK > 25.6.RC3. CANN Community Edition 9.1.0 or 9.2.0, with firmware and dependencies matching the selected CANN release.
- Python >= 3.9, Recommendation: Python 3.11
- PyTorch >= 2.8.0, torch-npu >= 2.8.0

### Quick Start

DeepEP-Ascend supports A2, A3 and A5 and needs to generate packages separately on each platform.

#### Compile and Build

1. Prepare the CANN environment variables (modify according to the installation path)
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

2. Build DeepEP only

The `deepep` target builds only DeepEP, skips unrelated modules such as the attention kernels, and automatically detects whether the current platform is A2, A3, A5, or A6:

```bash
bash build.sh -a deepep
```

The following explicit commands remain available when automatic detection is not desired:

- **A6**: `bash build.sh -a deepep Ascend960`
- **A5**: `bash build.sh -a deepep Ascend950`
- **A3**: `bash build.sh -a deepep`
- **A2**: `bash build.sh -a deepep2`

> **Note**: Running `bash build.sh` without `-a` performs a full A3 build, including DeepEP, attention kernels, SGLang kernels, and torch-memory-saver.
>
> **Tip**: Add the `-d` flag to enable debug logging (e.g., `bash build.sh -a deepep -d`).

#### Installation

1. Pip install the `.whl` file into your Python environment
```bash
pip install output/deep_ep*.whl

# Link to the deep_ep_cpp.*.so file
cd "$(pip show deep-ep | grep -E '^Location:' | awk '{print $2}')" && ln -s deep_ep/deep_ep_cpp*.so && cd -

# (Optional) Confirm whether the import can be successful
python -c "import deep_ep; print(deep_ep.__path__)"
```

2. Execute the environment variables for CANN (modify according to the installation path)
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

3. In the Python project, import `deep_ep`
```python
import deep_ep
```

### Architecture

DeepEP-Ascend employs a **strategy-based architecture** where communication implementations are abstracted into interchangeable strategies, selected via environment variables.

#### Core Components

| Component | File | Description |
|-----------|------|-------------|
| **Buffer** | `buffer.py` | Main entry point. Initializes communication buffer and delegates to strategy objects. |
| **NormalStrategy** | `ep_strategy.py` / `strategies/normal_strategy.py` | Normal mode dispatch/combine strategies (default, alltoall). |
| **LowLatencyStrategy** | `ep_strategy.py` / `strategies/low_latency_strategy.py` | Low-latency mode dispatch/combine strategies (default, ops, alltoall). |
| **FusedStrategy** | `ep_strategy.py` / `strategies/fused_strategy.py` | Fused MoE mode strategies (fused_deep_moe, dispatch_ffn_combine, mega_moe). |
| **EventOverlap** | `utils.py` | Event synchronization utility for async operations. |
| **FuseMode** | `ep_strategy.py` (re-exported via `buffer.py`) | Enum for fused MoE computation modes. |

#### Strategy Selection

Strategies are configured via environment variables at Buffer initialization:

| Environment Variable | Value | Normal Strategy | Low-Latency Strategy |
|---------------------|-------|-----------------|---------------------|
| `DEEP_USE_MODE=default` | default | `DefaultNormalCommStrategy` (deep_ep_cpp custom ops) | `DefaultLowLatencyCommStrategy` (deep_ep_cpp custom ops) |
| `DEEP_USE_MODE=alltoall` | alltoall | `AlltoAllNormalCommStrategy` (torch.distributed alltoallv) | `AllToAllLowLatencyCommStrategy` (torch.distributed alltoall) |
| `DEEP_USE_MODE=ops` | ops | `DefaultNormalCommStrategy` (deep_ep_cpp custom ops) | `OpsLowLatencyCommStrategy` (torch_npu ops) |

> **Note**: Invalid env (e.g., `DEEP_USE_MODE=error`) will raise a `ValueError`.

### API Overview

The `Buffer` class is the primary interface. Below is a summary of the core APIs:

| API | Mode | Description |
|-----|------|-------------|
| `Buffer(group, num_nvl_bytes, num_rdma_bytes, ...)` | — | Initialize communication buffer with strategy selection. |
| `get_dispatch_layout(topk_idx, num_experts, ...)` | Normal | Calculate layout for subsequent dispatch. Returns `num_tokens_per_rank`, `num_tokens_per_rdma_rank`, `num_tokens_per_expert`, `is_token_in_rank`. |
| `dispatch(x, topk_idx, topk_weights, ...)` | Normal | Dispatch tokens to expert ranks. Returns received tokens, topk info, and a handle for combine. |
| `combine(x, handle, ...)` | Normal | Combine (reduce) tokens from dispatch. Must use the handle returned by `dispatch`. |
| `low_latency_dispatch(x, topk_idx, num_max_dispatch_tokens_per_rank, num_experts, ...)` | Low-Latency | Low-latency token dispatch for decode phase. |
| `low_latency_combine(x, topk_idx, topk_weights, handle, ...)` | Low-Latency | Low-latency token combine for decode phase. |
| `fused_deep_moe(x, topk_idx, topk_weights, ...)` | Fused | Fused dispatch + FFN + combine in a single call. |
| `get_dispatch_config(num_ranks)` | — | Get recommended Config for normal dispatch. |
| `get_combine_config(num_ranks)` | — | Get recommended Config for normal combine. |
| `clean_low_latency_buffer(...)` | — | Compatibility no-op in the current backend; kept for callers that invoke it before switching to low-latency mode. |

For detailed API documentation, see:
- [Normal Mode API (dispatch/combine)](doc/NORMAL_API.md)
- [Low-Latency Mode API](doc/LOW_LATENCY_API.md)
- [get_dispatch_layout API](doc/GET_DISPATCH_LAYOUT_API.md)
- [Fused Deep MoE API](doc/FUSED_DEEP_MOE.md)

### Communication Modes

#### Normal Mode (Prefill / Training)

High-throughput MoE dispatch and combine kernels for training and prefill phases:
- **A3**: Pure HCCS intranode communication, full-mesh HCCS internode communication. No hierarchical implementation needed.
- **A2 Intranode**: Pure HCCS communication, supports up to `bs=8000` for normal dispatch/combine.
- **A2 Internode**: Hierarchical (HCCS intranode + RDMA internode) or non-hierarchical (pure RDMA) implementation. Supports up to `bs=4096`.
- **A5**: Supports scalar FP8 per-token quantization, MXFP8 per-block quantization, and MXFP4 per-block quantization (A5 only).

#### Quantization Modes in Normal Dispatch

| Mode | `quant_mode` | Data Format | Scale Format | Granularity | Platform |
|------|-------------|-------------|--------------|-------------|----------|
| BF16 (no quant) | `"bf16"` (default) | `bfloat16` | — | — | All |
| INT8 dynamic | `"int8"` | `int8` | `float32` | per-token | All |
| MXFP8 per-block | `"mx_fp8_e4m3"` / `"mx_fp8_e5m2"` | `float8_e4m3fn` / `float8_e5m2` | `float8_e8m0fnu` | per 32 elements | A5 only |
| Scalar FP8 | `"pertoken_fp8_e4m3"` | `float8_e4m3fn` | `float32` | per-token | A5 only |
| MXFP4 | `"mx_fp4_e2m1"` | `float4_e2m1fn_x2` | `float8_e8m0fnu` | per 32 elements | A5 only |

Usage:
```python
# BF16 (no quantization)
buffer.dispatch(x=data, ...)

# INT8 per-token quantization
buffer.dispatch(x=data, quant_mode="int8", ...)

# Scalar FP8 per-token quantization (A5 only)
buffer.dispatch(x=data, quant_mode="pertoken_fp8_e4m3", ...)
# or: buffer.dispatch(x=data, use_fp8=True, ...)  # auto-detects A5 vs A2/A3

# MXFP8 per-block quantization (A5 only)
buffer.dispatch(x=data, quant_mode="mx_fp8_e4m3", ...)
# or: buffer.dispatch(x=data, use_mxfp8=True, ...)

# MXFP4 quantization (A5 only)
buffer.dispatch(x=data, quant_mode="mx_fp4_e2m1", ...)
# or: buffer.dispatch(x=data, use_mxfp4=True, ...)
```

> **Quantization selection priority:** `use_fp8`/`use_mxfp4`/`use_mxfp8` bool flags (architecture-aware) > `DEEP_NORMAL_MODE_USE_INT8_QUANT` env var (deprecated) > BF16. See [Normal Mode API — Quantization Selection Priority](doc/NORMAL_API.md#quantization-selection-priority) for details.

#### Low-Latency Mode (Decode)

Low-latency MoE dispatch and combine kernels for inference decode:
- **A3**: Supports `default`, `ops`, and `alltoall` strategies. `ops` strategy supports `comm_alg` options: `hierarchy`, `fullmesh_v1`, `fullmesh_v2`, `ccu`.
- **A5**: Supports `default` and `ops` strategies with scalar FP8 per-token quantization (`use_fp8=True`) and MXFP8 per-block quantization (`use_mxfp8=True`).
- **A2 Intranode**: Supports up to `bs=512` for low_latency dispatch/combine.
- **A2 Internode**: Hierarchical (HCCS + RDMA) or non-hierarchical (pure RDMA) implementation. Supports up to `bs=512`.

Quantization modes in `low_latency_dispatch`. For the `default` strategy, the effective mode is architecture-aware and selected with `use_fp8`, `use_mxfp4`, or `use_mxfp8`. The `ops` and `alltoall` strategies retain their legacy boolean behavior:
- **BF16**: all quantization booleans disabled — no quantization, bfloat16 communication.
- **INT8**: on A2/A3, `use_fp8=True` selects INT8. The deprecated environment-variable fallback also selects INT8.
- **Scalar FP8 per-token**: `use_fp8=True` on A5 — FP8 data with per-token `float32` scales. **A5 only**; `default` strategy only.
- **MXFP8 per-block**: `use_mxfp8=True`, or the legacy `use_fp8=True, use_ue8m0=True` combination — FP8 data with per-block E8M0 scales. **A5 only** for the architecture-aware path.
- **MXFP4 per-block**: `use_mxfp4=True` — packed FP4 data with per-block E8M0 scales. **A5 only**; selection on A2/A3 raises `NotImplementedError`.

> **Low-latency quantization selection priority:** `use_mxfp4` > `use_mxfp8` (including the legacy `use_fp8=True, use_ue8m0=True` alias) > `use_fp8` > deprecated `DEEP_NORMAL_MODE_USE_INT8_QUANT=1` fallback > BF16. Device architecture is detected when `Buffer` is initialized. Note that `use_fp8` defaults to `True`, so callers must pass `use_fp8=False` to reach the environment-variable or BF16 fallback.

### Fused MoE

Three fuse modes are available via the `FuseMode` enum:

- `FuseMode.FUSED_DEEP_MOE` (default): Full fusion of dispatch + FFN + combine via staged CamMoe communication with cross-core barriers.
- `FuseMode.DISPATCH_FFN_COMBINE`: Integrated routing + FFN + combine with embedded HCCL communication, no cross-core barriers.
- `FuseMode.MEGA_MOE`: A3 and A5 fusion via `cann_ops_transformer.ops.mega_moe` (requires CANN 9.2.0 on all platforms).

Backend highlights:

- On A5, `FuseMode.FUSED_DEEP_MOE` supports SwiGLU and SiTU; on Atlas A3, use `FuseMode.MEGA_MOE` for SiTU.
- `FuseMode.DISPATCH_FFN_COMBINE` supports SwiGLU only; selecting `activation="situ"` raises `NotImplementedError`.
- `FuseMode.MEGA_MOE` supports `"swiglu"` and `"situ"`; it maps SiTU to the MegaMoe `situglu` activation and forwards `beta` and `linear_beta`.
- The MegaMoe Python strategy does not query A3/A5. It maps the explicit quantization mode to CANN parameters; CANN checks hardware compatibility. Legacy BF16/INT modes keep padding/masking, while MXFP modes pass actual token lengths.
- A3 MegaMoe accepts `quant_mode=0` / `"bf16"` and `1` / `"int8"`, retaining capacity padding and an active mask.
- A5 MegaMoe requires `"mx_fp8_e4m3"`, `"mx_fp8_e5m2"`, `"mx_fp4_e2m1"`, or `"mx_fp8_e4m3_w4"` (A8W4-FP). It passes actual token lengths without padding or an active mask; every rank must configure the same `num_max_dispatch_tokens_per_rank` upper bound.
- A5 weights and scales must be consistent non-empty TensorLists: either per-expert or one stacked Tensor. All scales are ND `torch.float8_e8m0fnu`. Prepare the CANN weight layout/format before calling; the strategy does not convert weights from `FUSED_DEEP_MOE`.
- `l1_bias` / `l2_bias` are used for A3 MegaMoe A8W4-INT compensation and must be `None` on A5 MegaMoe. For A8W4-FP, both packed FP4 weights require FRACTAL_NZ_C0_32 format.

Tests for `FuseMode.MEGA_MOE` use `tests/python/deepep/test_mega_moe.py`. Existing A3 W4A8/W8A8 arguments keep their meaning. A5 acceptance covers SiTU with `mx_fp8_e4m3`, `mx_fp8_e5m2`, `mx_fp4_e2m1` and `mx_fp8_e4m3_w4`, one mode per invocation; top-k=16, 1024 experts and hidden=8192 boundary cases are not required.

For `FuseMode.MEGA_MOE`, the package `cann_ops_transformer` must be available. If it is
missing, only calls using that mode fail; the DeepEP modes still work.

Quantization modes (`quant_mode`):

- `0`: No quantization (BF16 weights)
- `1`: INT8 quantization (default)
- String modes are accepted only by `FuseMode.MEGA_MOE`; A5 MegaMoe does not accept the default integer `1`.

See [Fused Deep MoE API](doc/FUSED_DEEP_MOE.md) for details.

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DEEP_USE_MODE` | `default` | Normal mode strategy and Low-latency mode strategy: `default`, `ops`, or `alltoall`. |
| `DEEP_NORMAL_MODE_USE_INT8_QUANT` | `0` | **Deprecated.** Backward-compatible INT8 fallback for normal dispatch when no explicit mode is set and for default low-latency dispatch when no boolean selector takes effect. In low-latency dispatch, `use_fp8` must be set to `False` before this fallback is reachable. |
| `SGLANG_DEEPEP_BF16_DISPATCH` | `0` | Disable quantization in `low_latency_dispatch` (BF16 dispatch). Set to `1` to disable; only effective in decode phase. **Configured by SGLang framework**, not read by deep_ep directly. |
| `MOE_EXPERT_TOKEN_NUMS_TYPE` | `1` | Dispatch return type for `num_recv_tokens_per_expert_list`: `1` = per-expert token count, `0` = prefix sum. |
| `MOE_SHARED_EXPERT_RANK_NUM` | `0` | Number of shared expert ranks (used by ops strategy). |
| `MOE_ENABLE_TOPK_NEG_ONE` | `0` | Set to `1` to enable `-1` indices in `topk_idx` (token not dispatched to any expert). Used by low-latency dispatch. |
| `MOE_ENABLE_CCU` | `0` | Set to `1` to use `comm_alg="ccu"` in default low-latency strategy. |
| `HCCL_BUFFSIZE` | `200` (MB) | HCCL buffer size in MB. **Must be set** when using DeepEP on A2. Minimum required size (non-layered): `(bs × ep_world_size × min(num_local_experts, topk) × hidden × 2B + 2MB) × 2`. For layered (dual-node): `num_experts × bs × (hidden × 2B + 4 × topk × 4B) + 4MB + 800MB`. A5 subtracts 1MB state zone from the configured value. |
| `DEEPEP_HCCL_BUFFSIZE` | — | Reserved. Takes priority over `HCCL_BUFFSIZE` if set. DeepEP reads this for preliminary validation only; actual HCCL buffer must be configured by the framework (e.g., SGLang). |
| `DEEPEP_HYBRID_DEPLOYMENT` | `0` | Set to `1` when one process uses both Normal and Low-Latency APIs against the same EP group, enabling an isolated hybrid window layout for the two modes. `0` or an unset variable disables hybrid deployment. Set it before every rank process starts and keep it identical on all ranks in the EP group. |
| `DEEPEP_NORMAL_LONG_SEQ_ROUND` | `1` | "Ant moving home" feature: number of dispatch rounds per rank. Range [1, 256]. Must be set together with `DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS`. |
| `DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS` | `8192` | "Ant moving home" feature: tokens per round per rank. Range [32, 8192]. Product with `ROUND` must be ≤ 131072. |
| `DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ` | `0` | Set to `1` to enable "ant moving home" in the combine phase. |
| `HCCL_INTRA_PCIE_ENABLE` | `0` | Set to `1` for A2 dual-node hierarchical communication. |
| `HCCL_INTRA_ROCE_ENABLE` | `1` | Set to `0` for A2 dual-node hierarchical communication. |
| `HCCL_OP_EXPANSION_MODE` | — | **Must be disabled** on A2 when using DeepEP (remove or unset this variable). |

### Platform-Specific Notes

#### A2 Single Node

- Applicable when P/D node ranks = 8 (supports PD separation or mixed deployment).
- Not recommended when ranks < 8 (insufficient parallelism for EP benefits).
- **Performance limits**: normal up to `bs=8000`, low_latency up to `bs=512`.
- **Must set** `HCCL_BUFFSIZE` (e.g., `export HCCL_BUFFSIZE=1024`).
- **Must disable** `HCCL_OP_EXPANSION_MODE`.

For detailed A2 usage, see [A2_DEEPEP](doc/A2_DEEPEP.md).

#### A2 Dual Node

- Applicable when P/D node ranks > 8 (cross-node communication).
- **Normal mode does NOT support quantization** (use BF16 `quant_mode` for A2 internode).
- **Must set** `HCCL_INTRA_PCIE_ENABLE=1` and `HCCL_INTRA_ROCE_ENABLE=0` for hierarchical communication.
- **Performance limits**: normal up to `bs=4096`, low_latency up to `bs=512`.

#### A2 low-latency combine packing

For A2 `low_latency_combine` with the `default` strategy, `DEEP_EP_COMBINE_AIV_NUM` accepts only `20` or `40`. Leaving it unset or setting it to `40` selects the original 40-core layout. The 20-core layout requires hierarchical, unquantized BF16 communication on 2–8 nodes (8 EP ranks per node). To use its default packing split, set only the total.

```bash
export DEEP_EP_COMBINE_AIV_NUM=20
```

Each rank uses one AIV per destination node (including its own) to submit communication. With `S = ep_world_size / 8`, the other `20 - S` AIVs pack data. By default the kernel splits them evenly between local and remote packing, assigning any odd AIV to remote packing and reserving at least one per remote node. EP16 uses 9 local and 9 remote packing AIVs. EP32 uses 8 of each.

To customize the 20-core layout, set both packing counts to positive integers with `local + remote = 20 - S` and `remote >= S - 1`. The remote count covers all remote nodes combined. For example, EP16 can use 14 local packing AIVs, 4 remote packing AIVs and 2 submitters.

```bash
export DEEP_EP_COMBINE_AIV_NUM=20
export DEEP_EP_COMBINE_LOCAL_PACK_AIV_NUM=14
export DEEP_EP_COMBINE_REMOTE_PACK_AIV_NUM=4
```

Use the same settings on every rank before launch and restart the processes when changing configurations.

#### A3

- Pure HCCS communication for both intranode and internode. No hierarchical implementation needed.
- Supports `ops` strategy with multiple `comm_alg` options for low-latency mode.
- When the same process invokes both Normal and Low-Latency APIs for one EP group, enable the hybrid window layout before launching every rank:

```bash
export DEEPEP_HYBRID_DEPLOYMENT=1
```

  All ranks in the EP group must use the same setting. There is no need to set this variable for a process that uses only Normal APIs or only Low-Latency APIs.

#### A5

- Supports CANN 9.1.0 and 9.2.0; CI validates both.
- Build with: `bash build.sh -a deepep Ascend950`.
- Supports scalar FP8 per-token quantization (`quant_mode="pertoken_fp8_e4m3"`), MXFP8 per-block quantization, and MXFP4 per-block quantization in normal dispatch.

### Test

Execute DeepEP-related test scripts:

```bash
python3 tests/python/deepep/test_intranode.py
python3 tests/python/deepep/test_low_latency.py
python3 tests/python/deepep/test_fused_deep_moe.py

# A2 single-node tests
python3 tests/python/deepep/test_intranode.py --num-processes=8
python3 tests/python/deepep/test_low_latency.py --num-processes=8
python3 tests/python/deepep/test_normal_and_low_latency.py --num-processes=8

# Manual A2 dual-node test (CI disabled; see CI status below); set primary node IP first
bash tests/python/deepep/run_test_internode.sh
```

The FusedDeepMoe test detects the platform and defaults to INT8 on A3 and `fp8_e4m3` on A5. On A5, `--quant` accepts `fp8_e4m3`, `fp8_e5m2`, and `fp4_e2m1`.
Set `--num-processes` to the number of NPUs to use and run with `--help` to see the platform options.
Use `--num-token-jitter` for uneven input lengths and `--dst-ranks` to limit which ranks can receive tokens. On A5, `--single-source-rank` gives one rank a single input token and leaves the other ranks empty.

### DeepEP-Ascend Performance

#### Normal Kernels with Pure HCCS

We test normal kernels on A3 384 SuperPOD, following the DeepSeek-V3/R1 pretraining setting (4096 tokens per batch, 7168 hidden size, top-8 experts, INT8 dispatching and BF16 combining).

| Type      | Dispatch #EP | Bottleneck bandwidth | Combine #EP | Bottleneck bandwidth |
| --------- | ------------ | -------------------- | ----------- | -------------------- |
| Intranode | 8            | 146 GB/s (HCCS)      | 8           | 125 GB/s (HCCS)      |
| Intranode | 16           | 107 GB/s (HCCS)      | 16          | 103 GB/s (HCCS)      |
| Intranode | 32           | 102 GB/s (HCCS)      | 32          | 95 GB/s (HCCS)       |
| Intranode | 64           | 81 GB/s (HCCS)       | 64          | 91 GB/s (HCCS)       |
| Intranode | 128          | 57 GB/s (HCCS)       | 128         | 81 GB/s (HCCS)       |

#### Low-Latency Kernels with Pure HCCS

We test low-latency kernels on A3 384 SuperPOD, following a typical DeepSeek-V3/R1 production setting (128 tokens per batch, 7168 hidden size, top-8 experts, INT8 dispatching and BF16 combining).

| Dispatch #EP | Latency | Bandwidth      | Combine #EP | Latency | Bandwidth       |
| ------------ | ------- | -------------- | ----------- | ------- | --------------- |
| 8            | 132 us  | 58 GB/s (HCCS) | 8           | 126 us  | 116 GB/s (HCCS) |
| 16           | 139 us  | 55 GB/s (HCCS) | 16          | 135 us  | 109 GB/s (HCCS) |
| 32           | 153 us  | 49 GB/s (HCCS) | 32          | 151 us  | 97 GB/s (HCCS)  |

### CI coverage and A2 multi-node status

- The [PR workflow](../../.github/workflows/pr-test-deepep-npu.yml) validates A2/A3/A5 on CANN 9.1.0 and 9.2.0. The [daily workflow](../../.github/workflows/daily-build-test.yml) covers A2/A3 on 9.1.0 and 9.2.0.
- CANN 8.5.0 runners were retired and its test matrices removed in August 2026. Compatibility with 8.5.0 is no longer verified.
- **A2 multi-node CI has been disabled since September 2, 2026**. The node pool shrank from four to two nodes, leaving insufficient capacity for CI. The dedicated `a2-internode-test.yml` and daily `multi-node-internode` job were removed.
- `test_internode_a2.py`, `run_test_internode.sh`, the reusable `internode.yml`, and hierarchical/non-hierarchical communication and HCCL tuning instructions remain available for manual validation and future restoration. They do not imply active A2 multi-node CI coverage.
- **Recommended restoration conditions:** provide sufficient schedulable A2 multi-node resources (or optimize scheduling/resource usage to fit the available pool), validate connectivity and the selected CANN environment, pass the retained multi-node tests, then restore the dedicated and daily jobs. Until then, validate A2 multi-node changes manually in the target environment.

### FAQ

1. If installing the `.whl` file results in the inability to import `deep_ep` in the project, check whether it is correctly installed in the `site-packages` directory of the current Python environment:
```
pip show deep-ep
```

2. If after installing the `.whl`, you encounter an issue where `deep_ep_cpp` is not found, you need to create a symbolic link of the `deep_ep_cpp*.so` files from the `site-packages/deep_ep` directory to the `site-packages` directory. Execute the following command in the `site-packages` directory:
```
ln -s deep_ep/deep_ep_cpp*.so
```

3. If you get a `ValueError` about unsupported mode combination, check that `DEEP_USE_MODE` is set to a valid value (`default`, `ops`, `alltoall`). See the [Strategy Selection](#strategy-selection) table for valid combinations.

4. On A2, always set `HCCL_BUFFSIZE` before running DeepEP. Missing this will cause dispatch/combine operators to fail.

---

<a id="中文"></a>

## 中文

### 介绍

**DeepEP-Ascend** 是 [DeepEP](https://github.com/deepseek-ai/DeepEP) 的 Ascend NPU 实现，为 MoE（混合专家）模型提供高度优化的专家并行（EP）通信内核。它支持两种通信模式：

- **Normal 模式**：面向训练和 Prefill 阶段的高吞吐 MoE dispatch/combine 通信内核。
- **Low-Latency 模式**：面向推理 Decode 阶段的低时延 MoE dispatch/combine 通信内核。

DeepEP-Ascend 采用**策略式架构**，通过环境变量灵活选择通信实现方式，支持多种硬件拓扑（A2、A3、A5）和通信后端（HCCS、RDMA、AlltoAll）。

### 软硬件配套说明

硬件型号支持：Atlas A2、A3、A5。CI 在三个平台上均验证 CANN 9.1.0 和 9.2.0。不再支持 CANN 9.0.0 及其以前版本。

平台：aarch64/x86

配套软件：
- 驱动（按平台）：A2 HDK ≥ 25.3.RC1；A3 HDK > 25.5.1；A5 HDK > 25.6.RC3。CANN 社区版 9.1.0 或 9.2.0，并安装与所选版本配套的固件和依赖。
- Python >= 3.9，推荐 Python 3.11
- PyTorch >= 2.8.0, torch-npu >= 2.8.0

### 快速上手

DeepEP-Ascend 支持 A2、A3 和 A5，需要在各平台上分别生成包。

#### 编译构建

1、准备 CANN 的环境变量（根据安装路径修改）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

2、仅构建 DeepEP

`deepep` target 仅构建 DeepEP，跳过 attentions 等无关模块，并自动识别当前平台是 A2、A3、A5 还是 A6：

```bash
bash build.sh -a deepep
```

不使用自动识别时，仍可使用以下显式命令：

- **A6**：`bash build.sh -a deepep Ascend960`
- **A5**：`bash build.sh -a deepep Ascend950`
- **A3**：`bash build.sh -a deepep Ascend910_9382`
- **A2**：`bash build.sh -a deepep Ascend910B1`
- **A2 兼容命令**：`bash build.sh -a deepep2`

> **说明**：不带 `-a` 运行 `bash build.sh` 时，将执行面向 A3 的全量构建，包括 DeepEP、attention kernels、
> SGLang kernels 和 torch-memory-saver。
>
> **提示**：可加 `-d` 参数启用 DEBUG 日志（如 `bash build.sh -a deepep -d`）。

#### 安装

1、执行 pip 安装命令，将 `.whl` 安装到你的 Python 环境下
```bash
pip install output/deep_ep*.whl

# 设置 deep_ep_cpp*.so 的软链接
cd "$(pip show deep-ep | grep -E '^Location:' | awk '{print $2}')" && ln -s deep_ep/deep_ep_cpp*.so && cd -

# （可选）确认是否可以成功导入
python -c "import deep_ep; print(deep_ep.__path__)"
```

2、执行 CANN 的环境变量（根据安装路径修改）
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

3、在 Python 工程中导入 `deep_ep`
```python
import deep_ep
```

### 架构

DeepEP-Ascend 采用**策略式架构**，通信实现被抽象为可互换的策略，通过环境变量进行选择。

#### 核心组件

| 组件 | 文件 | 说明 |
|------|------|------|
| **Buffer** | `buffer.py` | 主入口。初始化通信缓冲区并委托给策略对象。 |
| **NormalStrategy** | `ep_strategy.py` / `strategies/normal_strategy.py` | Normal 模式 dispatch/combine 策略（default、alltoall）。 |
| **LowLatencyStrategy** | `ep_strategy.py` / `strategies/low_latency_strategy.py` | Low-latency 模式 dispatch/combine 策略（default、ops、alltoall）。 |
| **FusedStrategy** | `ep_strategy.py` / `strategies/fused_strategy.py` | 融合 MoE 模式策略（fused_deep_moe、dispatch_ffn_combine、mega_moe）。 |
| **EventOverlap** | `utils.py` | 异步操作的事件同步工具。 |
| **FuseMode** | `ep_strategy.py`（经 `buffer.py` 再导出） | 融合 MoE 计算模式的枚举。 |

#### 策略选择

策略在 Buffer 初始化时通过环境变量配置：

| 环境变量组合 | Normal 策略 | Low-Latency 策略 |
|-------------|------------|-----------------|
| `DEEP_USE_MODE=default` | `DefaultNormalCommStrategy`（deep_ep_cpp 自定义算子） | `DefaultLowLatencyCommStrategy`（deep_ep_cpp 自定义算子） |
| `DEEP_USE_MODE=alltoall` | `AlltoAllNormalCommStrategy`（torch.distributed alltoallv） | `AllToAllLowLatencyCommStrategy`（torch.distributed alltoall） |
| `DEEP_USE_MODE=ops` | `DefaultNormalCommStrategy`（deep_ep_cpp 自定义算子） | `OpsLowLatencyCommStrategy`（torch_npu 算子） |

> **注意**：无效配置（如 `DEEP_USE_MODE=error`）会抛出 `ValueError`。

### API 总览

`Buffer` 类是主要接口，核心 API 概览如下：

| API | 模式 | 说明 |
|-----|------|------|
| `Buffer(group, num_nvl_bytes, num_rdma_bytes, ...)` | — | 初始化通信缓冲区并选择策略。 |
| `get_dispatch_layout(topk_idx, num_experts, ...)` | Normal | 计算后续 dispatch 所需的布局信息。返回 `num_tokens_per_rank`、`num_tokens_per_rdma_rank`、`num_tokens_per_expert`、`is_token_in_rank`。 |
| `dispatch(x, topk_idx, topk_weights, ...)` | Normal | 将 token 分发到专家 rank。返回接收的 token、topk 信息及 combine 所需的 handle。 |
| `combine(x, handle, ...)` | Normal | 归约 dispatch 返回的 token。必须使用 `dispatch` 返回的 handle。 |
| `low_latency_dispatch(x, topk_idx, num_max_dispatch_tokens_per_rank, num_experts, ...)` | Low-Latency | 低时延 token 分发，用于 Decode 阶段。 |
| `low_latency_combine(x, topk_idx, topk_weights, handle, ...)` | Low-Latency | 低时延 token 归约，用于 Decode 阶段。 |
| `fused_deep_moe(x, topk_idx, topk_weights, ...)` | 融合 | 一次调用完成 dispatch + FFN + combine。 |
| `get_dispatch_config(num_ranks)` | — | 获取推荐 Normal dispatch 配置。 |
| `get_combine_config(num_ranks)` | — | 获取推荐 Normal combine 配置。 |
| `clean_low_latency_buffer(...)` | — | 当前后端实现为空操作，用于兼容从 Normal 模式切换到 Low-Latency 模式前调用该接口的代码。 |

详细 API 文档请参考：
- [Normal 模式 API（dispatch/combine）](doc/NORMAL_API.md)
- [Low-Latency 模式 API](doc/LOW_LATENCY_API.md)
- [get_dispatch_layout API](doc/GET_DISPATCH_LAYOUT_API.md)
- [融合 Deep MoE API](doc/FUSED_DEEP_MOE.md)

### 通信模式

#### Normal 模式（Prefill / 训练）

面向训练和 Prefill 阶段的高吞吐 MoE dispatch/combine 通信内核：
- **A3**：纯 HCCS 节点内通信，全互联 HCCS 节点间通信。无需分层实现。
- **A2 单机**：纯 HCCS 通信，normal dispatch/combine 最大支持 `bs=8000`。
- **A2 双机**：分层（节点内 HCCS + 节点间 RDMA）或不分层（纯 RDMA）实现。最大支持 `bs=4096`。
- **A5**：支持 scalar FP8 per-token 量化、MXFP8 per-block 量化和 MXFP4 per-block 量化（仅 A5）。

normal_dispatch 量化模式（通过 `quant_mode` 参数指定）：

| 模式 | `quant_mode` | 数据格式 | 缩放因子格式 | 粒度 | 平台 |
|------|-------------|----------|-------------|------|------|
| BF16（不量化） | `"bf16"`（默认） | `bfloat16` | — | — | 全平台 |
| INT8 动态 | `"int8"` | `int8` | `float32` | per-token | 全平台 |
| MXFP8 per-block | `"mx_fp8_e4m3"` / `"mx_fp8_e5m2"` | `float8_e4m3fn` / `float8_e5m2` | `float8_e8m0fnu` | 每 32 元素 | 仅 A5 |
| Scalar FP8 | `"pertoken_fp8_e4m3"` | `float8_e4m3fn` | `float32` | per-token | 仅 A5 |
| MXFP4 | `"mx_fp4_e2m1"` | `float4_e2m1fn_x2` | `float8_e8m0fnu` | 每 32 元素 | 仅 A5 |

> **量化选择优先级：** `use_fp8`/`use_mxfp4`/`use_mxfp8` 布尔标志（架构感知）> `DEEP_NORMAL_MODE_USE_INT8_QUANT` 环境变量（已弃用）> BF16。详见 [Normal 模式 API — 量化模式选择优先级](doc/NORMAL_API.md#量化模式选择优先级)（含各路径差异）。

#### Low-Latency 模式（Decode）

面向推理 Decode 阶段的低时延 MoE dispatch/combine 通信内核：
- **A3**：支持 `default`、`ops`、`alltoall` 策略。`ops` 策略支持 `comm_alg` 选项：`hierarchy`、`fullmesh_v1`、`fullmesh_v2`、`ccu`。
- **A5**：支持 `default` 和 `ops` 策略，支持 scalar FP8 per-token 量化（`use_fp8=True`）和 MXFP8 per-block 量化（`use_mxfp8=True`）。
- **A2 单机**：low_latency dispatch/combine 最大支持 `bs=512`。
- **A2 双机**：分层（HCCS + RDMA）或不分层（纯 RDMA）实现。最大支持 `bs=512`。

`low_latency_dispatch` 量化模式：`default` 策略会结合设备架构，通过 `use_fp8`、`use_mxfp4` 或 `use_mxfp8` 解析最终模式；`ops` 和 `alltoall` 策略保留原有布尔参数行为：
- **BF16**：关闭全部量化布尔参数——不量化，使用 bfloat16 通信。
- **INT8**：A2/A3 上的 `use_fp8=True` 选择 INT8；已弃用的环境变量回退也会选择 INT8。
- **Scalar FP8 per-token**：在 A5 上设置 `use_fp8=True`——FP8 数据配合 per-token `float32` 缩放因子。**仅 A5**；仅 `default` 策略支持。
- **MXFP8 per-block**：`use_mxfp8=True`，或旧式组合 `use_fp8=True, use_ue8m0=True`——FP8 数据配合 per-block E8M0 缩放因子。架构感知路径**仅 A5**支持。
- **MXFP4 per-block**：`use_mxfp4=True`——packed FP4 数据配合 per-block E8M0 缩放因子。**仅 A5**；A2/A3 上选择会抛出 `NotImplementedError`。

> **Low-latency 量化选择优先级：** `use_mxfp4` > `use_mxfp8`（包括兼容组合 `use_fp8=True, use_ue8m0=True`）> `use_fp8` > 已弃用的 `DEEP_NORMAL_MODE_USE_INT8_QUANT=1` 回退 > BF16。设备架构在 `Buffer` 初始化时检测。注意 `use_fp8` 默认值为 `True`，调用方必须显式传入 `use_fp8=False` 才能进入环境变量或 BF16 回退。

### 融合 MoE

`fused_deep_moe` API 将 dispatch + 专家 FFN 计算 + combine 融合为单次算子调用，显著降低通信开销和端到端延迟。

通过 `FuseMode` 枚举提供三种融合模式：

- `FuseMode.FUSED_DEEP_MOE`（默认）：dispatch + FFN + combine 完整融合，通信阶段（dispatch/combine）使用 CamMoe，与 GMM 阶段间通过跨核 barrier 串联。
- `FuseMode.DISPATCH_FFN_COMBINE`：集成路由 + FFN + combine，HCCL 通信内嵌于 GMM kernel 中，无跨核 barrier。
- `FuseMode.MEGA_MOE`：通过 `cann_ops_transformer.ops.mega_moe` 实现的 A3、A5 融合路径（各机型均要求 CANN 9.2.0）。

模式差异要点：

- 在 A5 上，`FuseMode.FUSED_DEEP_MOE` 支持 SwiGLU 和 SiTU；在 Atlas A3 上使用 SiTU 时，应选择 `FuseMode.MEGA_MOE`。
- `FuseMode.DISPATCH_FFN_COMBINE` 仅支持 SwiGLU；选择 `activation="situ"` 会抛出 `NotImplementedError`。
- `FuseMode.MEGA_MOE` 支持 `"swiglu"` 和 `"situ"`；SiTU 会映射为 MegaMoe 的 `situglu`，并透传 `beta` 与 `linear_beta`。
- MegaMoe Python 策略不再查询 A3/A5，只按显式量化模式构造 CANN 参数，设备兼容性由 CANN 检查。BF16/INT 模式保留 padding 和 mask，MXFP 模式按实际 token 数调用。
- A3 MegaMoe 接受 `quant_mode=0` / `"bf16"` 和 `1` / `"int8"`，保留 capacity padding 和 active mask。
- A5 MegaMoe 必须显式选择 `"mx_fp8_e4m3"`、`"mx_fp8_e5m2"`、`"mx_fp4_e2m1"` 或 `"mx_fp8_e4m3_w4"`（A8W4-FP），按实际 token 数调用，不 padding、不传 active mask。各 rank 的 `num_max_dispatch_tokens_per_rank` 容量上界必须一致。
- A5 权重与 scale 均为非空 TensorList，统一采用逐专家或单 Tensor 堆叠布局；scale 均为 ND `torch.float8_e8m0fnu`。调用方准备 CANN 所需的布局和存储格式，不能直接复用 `FUSED_DEEP_MOE` 的权重。
- `l1_bias` / `l2_bias` 用于 A3 MegaMoe 的 A8W4-INT 补偿。A8W4-FP 的两层 packed FP4 权重均须使用 FRACTAL_NZ_C0_32 格式。

MegaMoe 测试统一使用 `tests/python/deepep/test_mega_moe.py`：原有 A3 W4A8/W8A8 参数保持不变。A5 验收 SiTU 和 `mx_fp8_e4m3`、`mx_fp8_e5m2`、`mx_fp4_e2m1`、`mx_fp8_e4m3_w4`，四种模式分别启动，不要求 top-k=16、专家总数 1024、hidden=8192 的边界用例。

如果要使用 `FuseMode.MEGA_MOE`，需要安装或暴露 `cann_ops_transformer`。缺少该依赖时，
只有使用该模式的调用会报错，DeepEP 模式不受影响。

量化模式（`quant_mode`）：

- `0`：无量化（BF16 权重）
- `1`：INT8 量化（默认）
- 字符串模式仅用于 `FuseMode.MEGA_MOE`；A5 MegaMoe 不接受默认整数 `1`。

详见 [融合 Deep MoE API](doc/FUSED_DEEP_MOE.md)。

### 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `DEEP_USE_MODE` | `default` | Normal 模式策略 and Low-latency 模式策略：`default`、`ops` 或 `alltoall`。 |
| `DEEP_NORMAL_MODE_USE_INT8_QUANT` | `0` | **已弃用。** normal dispatch 未设置显式模式、default low-latency dispatch 未启用布尔选择参数时，提供向后兼容的 INT8 回退。low-latency dispatch 需先设置 `use_fp8=False` 才能进入该回退。 |
| `SGLANG_DEEPEP_BF16_DISPATCH` | `0` | 在 `low_latency_dispatch` 中关闭量化（BF16 dispatch）。设为 `1` 关闭量化；仅在 Decode 阶段生效。**由 SGLang 框架配置**，deep_ep 不直接读取。 |
| `MOE_EXPERT_TOKEN_NUMS_TYPE` | `1` | dispatch 返回的 `num_recv_tokens_per_expert_list` 类型：`1` = 各专家 token 数，`0` = 前缀和。 |
| `MOE_SHARED_EXPERT_RANK_NUM` | `0` | 共享专家 rank 数（ops 策略使用）。 |
| `MOE_ENABLE_TOPK_NEG_ONE` | `0` | 设为 `1` 启用 `topk_idx` 中 `-1` 值（token 不分发到任何专家）。low-latency dispatch 使用。 |
| `MOE_ENABLE_CCU` | `0` | 设为 `1` 时 default low-latency 策略使用 `comm_alg="ccu"`。 |
| `HCCL_BUFFSIZE` | `200`（MB） | HCCL 缓冲区大小（MB）。A2 使用 DeepEP 时**必须设置**。非分层最小需求：`(bs × ep_world_size × min(num_local_experts, topk) × hidden × 2B + 2MB) × 2`；分层（双机）：`num_experts × bs × (hidden × 2B + 4 × topk × 4B) + 4MB + 800MB`。A5 从配置值中扣除 1MB 状态区。 |
| `DEEPEP_HCCL_BUFFSIZE` | — | 预留字段，优先级高于 `HCCL_BUFFSIZE`。DeepEP 仅用于初步校验，实际 HCCL 缓冲需由框架（如 SGLang）配置。 |
| `DEEPEP_HYBRID_DEPLOYMENT` | `0` | 同一进程在同一 EP group 上同时使用 Normal 和 Low-Latency 接口时设置为 `1`，启用两种模式隔离的 hybrid window 布局。设置为 `0` 或未设置时不启用混部。必须在各 rank 进程启动前设置，且同一 EP group 的所有 rank 必须保持一致。 |
| `DEEPEP_NORMAL_LONG_SEQ_ROUND` | `1` | 蚂蚁搬家特性：每 rank 发送轮数。范围 [1, 256]。需与 `DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS` 同时设置。 |
| `DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS` | `8192` | 蚂蚁搬家特性：每轮每 rank 发送 token 数。范围 [32, 8192]。与 `ROUND` 的乘积需 ≤ 131072。 |
| `DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ` | `0` | 设为 `1` 在 combine 阶段启用蚂蚁搬家。 |
| `HCCL_INTRA_PCIE_ENABLE` | `0` | A2 双机分层通信时设为 `1`。 |
| `HCCL_INTRA_ROCE_ENABLE` | `1` | A2 双机分层通信时设为 `0`。 |
| `HCCL_OP_EXPANSION_MODE` | — | A2 使用 DeepEP 时**必须禁用**（移除或取消设置此变量）。 |

### 平台特定说明

#### A2 单机

- 适用条件：P/D 节点 ranks = 8（支持 PD 分离或混部）。
- ranks < 8时不推荐开启 DeepEP（并行度不足，EP优化收益有限）。
- **性能上限**：normal 最大 `bs=8000`，low_latency 最大 `bs=512`。
- **必须设置** `HCCL_BUFFSIZE`（如 `export HCCL_BUFFSIZE=1024`）。
- **必须禁用** `HCCL_OP_EXPANSION_MODE`。

详细 A2 使用说明请参考 [A2_DEEPEP](doc/A2_DEEPEP.md)。

#### A2 双机

- 适用条件：P/D 节点 ranks > 8（跨节点通信）。
- **Normal 模式不支持量化**（A2 双机使用 BF16 `quant_mode`）。
- **必须设置** `HCCL_INTRA_PCIE_ENABLE=1` 和 `HCCL_INTRA_ROCE_ENABLE=0` 启用分层通信。
- **性能上限**：normal 最大 `bs=4096`，low_latency 最大 `bs=512`。

#### A2 low-latency combine 打包核数

A2 的 `default` 策略执行 `low_latency_combine` 时，`DEEP_EP_COMBINE_AIV_NUM` 只接受 `20` 或 `40`。未设置或设为 `40` 时使用原有的 40 核布局。20 核布局适用于 2～8 个节点（每节点 8 个 EP rank）的分层、非量化 BF16 通信。只设置总数为 `20` 即可使用默认打包配比。

```bash
export DEEP_EP_COMBINE_AIV_NUM=20
```

每个 rank 为每个目的节点（含本机）分配一个通信提交核。设节点数 `S = ep_world_size / 8`，其余 `20 - S` 个核负责打包。默认在本机和远端之间均分打包核，奇数时远端多分一个，并保证每个远端节点至少分到一个核。EP16 默认本机 9 核、远端合计 9 核，EP32 默认各 8 核。

要自定义 20 核布局，需同时指定本机和远端的打包核数。两者都是正整数，满足 `local + remote = 20 - S` 和 `remote >= S - 1`。其中 `remote` 是所有远端节点合计的打包核数。下例在 EP16 上使用 14 个本机打包核、4 个远端打包核和 2 个提交核。

```bash
export DEEP_EP_COMBINE_AIV_NUM=20
export DEEP_EP_COMBINE_LOCAL_PACK_AIV_NUM=14
export DEEP_EP_COMBINE_REMOTE_PACK_AIV_NUM=4
```

启动前在所有 rank 上设置相同的配置，调整配置后重启进程。

#### A3

- 纯 HCCS 通信（节点内和节点间）。无需分层实现。
- Low-latency 模式支持 `ops` 策略及多种 `comm_alg` 选项。
- 同一进程在一个 EP group 上同时调用 Normal 和 Low-Latency 接口时，需在每个 rank 进程启动前启用 hybrid window 布局：

```bash
export DEEPEP_HYBRID_DEPLOYMENT=1
```

  同一 EP group 的所有 rank 必须使用相同配置。进程仅调用 Normal 接口或仅调用 Low-Latency 接口时，无需设置该变量。

#### A5

- 适配 CANN 9.1.0 和 9.2.0（CI 均验证）。
- 构建命令：`bash build.sh -a deepep Ascend950`。
- 支持 scalar FP8 per-token 量化（`quant_mode="pertoken_fp8_e4m3"`）、MXFP8 per-block 量化和 MXFP4 per-block 量化（normal dispatch）。

### 测试

执行 DeepEP 相关测试脚本：

```bash
python3 tests/python/deepep/test_intranode.py
python3 tests/python/deepep/test_low_latency.py
python3 tests/python/deepep/test_fused_deep_moe.py

# A2 单机测试
python3 tests/python/deepep/test_intranode.py --num-processes=8
python3 tests/python/deepep/test_low_latency.py --num-processes=8
python3 tests/python/deepep/test_normal_and_low_latency.py --num-processes=8

# A2 双机手动测试（CI 已停用，见 CI 状态说明；需先设置主节点 IP）
bash tests/python/deepep/run_test_internode.sh
```

FusedDeepMoe 测试自动识别平台，A3 默认使用 INT8，A5 默认使用 `fp8_e4m3`。A5 可通过 `--quant` 选择 `fp8_e4m3`、`fp8_e5m2` 或 `fp4_e2m1`。
`--num-processes` 指定使用的 NPU 数量，`--help` 查看当前平台的参数。
`--num-token-jitter` 用于测试各 rank 输入长度不一致的场景，`--dst-ranks` 限制可接收 token 的 rank。A5 的 `--single-source-rank` 让指定 rank 有一个输入 token，其余 rank 的输入为空。

### CI 覆盖范围与 A2 多机状态

- [PR 工作流](../../.github/workflows/pr-test-deepep-npu.yml) 在 A2/A3/A5 上验证 CANN 9.1.0、9.2.0；[每日工作流](../../.github/workflows/daily-build-test.yml) 覆盖 A2/A3 的 9.1.0、9.2.0。
- CANN 8.5.0 runner 已下线，测试矩阵于 2026 年 8 月移除，不再验证 8.5.0 的兼容性。
- **A2 多机 CI 自 2026-09-02 起停用**。节点池从 4 个缩减为 2 个，资源不足以支撑 CI，已删除独立的 `a2-internode-test.yml` 和每日流水线的 `multi-node-internode` job。
- 保留 `test_internode_a2.py`、`run_test_internode.sh`、可复用的 `internode.yml`，以及分层/不分层通信、HCCL 调优说明，供手动验证及后续恢复使用；这些资料不代表 A2 多机仍有 CI 覆盖。

### 常见问题

1、如果安装 `.whl` 后，在工程中 `import deep_ep` 出现找不到 `deep_ep` 库，则检查是否正确安装到当前 Python 环境的 `site-packages` 目录下；
查看安装路径：
```
pip show deep-ep
```

2、如果安装 `.whl` 后，出现找不到 `deep_ep_cpp`，则需要将 `site-packages/deep_ep` 目录下的 `deep_ep_cpp*.so` 文件软链接到 `site-packages` 目录下；
在 `site-packages` 目录下执行：
```
ln -s deep_ep/deep_ep_cpp*.so
```

3、如果遇到 `ValueError` 提示不支持的模式组合，请检查 `DEEP_USE_MODE` 是否为有效值（`default`、`ops`、`alltoall`）。参见[策略选择](#策略选择)表格。

4、在 A2 上运行 DeepEP 前，必须设置 `HCCL_BUFFSIZE`，否则 dispatch/combine 算子会报错。
