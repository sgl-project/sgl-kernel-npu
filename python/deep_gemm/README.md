# DeepGEMM-Ascend for EP8 shared-expert decode

[中文](#中文)

The [`fp8_fp4_mega_moe` operator](../../docs/api/en/operators/moe/fp8_fp4_mega_moe.md)
runs low-latency MoE layers on a single arch35 node with eight expert-parallel
ranks (EP8). It dispatches FP8 inputs to FP4 routed experts and combines their
weighted outputs with the output of one FP8 shared expert.

The [optional wheel](setup.py) includes the native extension and JIT headers.
The [registered operator](../sgl_kernel_npu/sgl_kernel_npu/operators/moe/fp8_fp4_mega_moe.py)
and direct callers of `deep_gemm.fp8_fp4_mega_moe` both use `deep_gemm.SymmBuffer`.
The existing `mega_moe` operator uses a different buffer format and keeps its
original backend selection.

## Build and check

Use an isolated environment on an eight-device Ascend 950DT host. The tested
stack was Linux AArch64, Python 3.12, CANN 9.2.0, PyTorch 2.13 and torch_npu 2.13.
Install Git, setuptools, wheel, ninja and the elfutils development headers
(`libdw-dev` on Ubuntu). The build uses CANN's HCC compiler unless you set
`CXX` to another C++20 compiler with `<format>` support.

Run from the sgl-kernel-npu root. The build fetches only the pinned
[DeepJIT headers](https://github.com/deepseek-ai/DeepJIT/tree/18fe520b0473fc45d32d2f0e86923da707de19ab).
For offline builds, set `DEEP_JIT_ROOT` to that checkout before running the commands.

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh -a deepgemm
provider="$(mktemp -d)"
python3 -m pip install --no-deps --target "$provider" output/sgl_deepgemm_ascend-*.whl
export PYTHONPATH="$provider:${PYTHONPATH:-}"
python3 -c 'import deep_gemm; print(deep_gemm.__file__, deep_gemm.__version__)'
```

Keep the HCC compiler's library path local to the build. Prepending it to the
worker's `LD_LIBRARY_PATH` can break the system clang used by Triton.
Check that the path starts with `$provider`. Other distributions also export
`deep_gemm`, so keep only one provider on the worker import path. On another
host with the same stack, copy the wheel and repeat the install and environment
steps. The source checkout is only needed for the test script.

Run this on an idle node in the same shell. Set `DG_EP8_NETWORK_LAYER_INDEX=0`
only if the EP8 UBMEM links use layer 0, as on the test node. The default is 1.

```bash
export DG_EP8_NETWORK_LAYER_INDEX=0
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_DETERMINISTIC=strict OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1 INF_NAN_MODE_FORCE_DISABLE=1
torchrun --standalone --nproc-per-node=8 tests/python/operators/moe/fp8_fp4_mega_moe_worker.py --provider-only --rows 288 224 512 2048
```

The command above checks the wheel in isolation. With this revision of
`sgl_kernel_npu` installed, omit `--provider-only` to exercise the registered
operator through both `impl="auto"` and `impl="deep_gemm"`.

All eight ranks compare the result with a CPU reference for every mask of six
routing slots. The test uses hidden size 5120, intermediate size 2304, 384 routed
experts and one shared expert. It checks exact BF16 agreement across core counts
at 224, 288, 512 and 2048 rows per rank. Rank 0 prints the median device time
in microseconds per call over eight samples of 60 calls, alternating launch order.

## SGLang integration

[Ascend/sglang #1603](https://github.com/Ascend/sglang/pull/1603) uses the direct
Python API. In a compatible DeepSeek-V4.1 Flash MXFP4 launch, keep the provider
on the worker import path, set `SGLANG_NPU_DSV41_DEEPGEMM_MOE=1` and use
`--ep-size 8 --moe-a2a-backend ascend_ops` with both `prefill` and `decode`
set to `fused_op` in `--moe-ascend-ops-config`. Restart the workers to repack
the weights. Installing the wheel alone does not enable the SGLang path.

For new callers, see the [API and weight layouts](../../docs/api/en/operators/moe/fp8_fp4_mega_moe.md)
and the [eight-rank example](../../tests/python/operators/moe/fp8_fp4_mega_moe_worker.py).
The registered operator sets `low_latency=True`. Direct callers can pass it explicitly.
Post-scaling requires shared weights and excludes fused RMSNorm.
On a 28-core device, EP8 low-latency MTE uses 20 cores with post-scaling
and 28 without it. This default depends on the group configuration, so every
rank launches with the same core count even when local batch sizes differ.
POD, URMA and shifted `mega_mhc` require 32 cores.

## 中文

[`fp8_fp4_mega_moe`](../../docs/api/zh/operators/moe/fp8_fp4_mega_moe.md) 用于 arch35 单机 EP8 低延迟推理。
算子将 FP8 输入分发给 FP4 路由专家，再将路由专家的加权结果与一个 FP8 共享专家的输出相加。

可选的独立 wheel 提供原生扩展和 JIT 头文件。注册算子和直接调用
`deep_gemm.fp8_fp4_mega_moe` 的程序都使用 `deep_gemm.SymmBuffer`。
原有 `mega_moe` 使用另一种缓冲区格式，默认后端保持不变。

1. **构建与安装**　从仓库根目录执行[构建和验证命令](#build-and-check)。离线构建时将
   `DEEP_JIT_ROOT` 指向指定版本的 DeepJIT 源码目录。确认导入路径指向新安装目录。
   相同环境的其他机器可直接安装生成的 wheel。HCC 库路径只在构建时使用，避免影响 Triton 调用系统 clang。
2. **八卡验证**　先用 `--provider-only` 验证独立 wheel。安装本版本的 `sgl_kernel_npu` 后，
   去掉该参数验证公开接口。仅当单机 EP8 的 UBMEM 使用第 0 层时设置
   `DG_EP8_NETWORK_LAYER_INDEX=0`，默认使用第 1 层。
3. **接入 SGLang**　包含 [#1603](https://github.com/Ascend/sglang/pull/1603) 的
   DeepSeek-V4.1 Flash MXFP4 服务保留 EP8 和 `ascend_ops`，将 prefill 和 decode 均设为
   `fused_op`，设置 `SGLANG_NPU_DSV41_DEEPGEMM_MOE=1`，重启进程以重新打包权重。
   28 核设备的 EP8 低延迟 MTE 路径在开启后缩放时默认使用 20 核，关闭时使用 28 核。
   各 rank 的本地批量可以不同，启动核数必须一致。POD、URMA 和配套的 `mega_mhc` 仍要求 32 核。

## Source

The [arch35 kernels](../../csrc/moe/mega_moe_arch35) come from
[baimangmang3/DeepGEMM-Ascend-public at 501ed15](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/501ed15b12bf1fcaf4adbf1fccb9d38f9fc9293e),
a fork of [deepseek-ai/DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend).
The component retains the [upstream MIT license](LICENSE).

| Adapted from | Behavior in this wheel |
| --- | --- |
| [SGLang decode work in #37](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/37) · [284590c](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/284590c8007904bb56a5797452b4fc05d3a07c39) and [625c352](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/625c3524ef581862e0da5768a2abf05a34c3c377) | With post-scaling enabled, Combine sums valid routes in slot order, rounds to BF16, scales in FP32 and adds the shared expert output. |
| [DeepGEMM-Ascend #55](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/55) by zyz111222 | `num_ai_cores` controls the MTE launch size. On 28-core devices, EP8 low-latency decode with post-scaling defaults to 20 cores. |
| [DeepGEMM-Ascend-public #46](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/46) by dragondream-chen | Target and draft views use the same two Combine banks. The root allocation fixes their offsets and reset stride so a smaller draft resets the readiness markers across the full target buffer. |
