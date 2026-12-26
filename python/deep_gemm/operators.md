# DeepGEMM-Ascend operators on arch35

[中文](#中文)

The optional `sgl-deepgemm-ascend` wheel builds the [kernels in this repository](../../csrc/deep_gemm/arch35)
and ships their JIT headers. Use the public functions in `sgl_kernel_npu.operators` for
[MegaGate](../../docs/api/en/operators/moe/bf16_mega_gate.md),
[dense and grouped GEMM](../../docs/api/en/operators/matmul/gemm_nt.md),
[per-head projection](../../docs/api/en/operators/matmul/einsum_bhr_hdr.md),
[contiguous and sparse MQA](../../docs/api/en/operators/indexer/mqa_logits.md)
and [paged MQA](../../docs/api/en/operators/indexer/paged_mqa_logits.md).

## Build and test

Install `sgl_kernel_npu` and the [DeepGEMM wheel](README.md#build) from the
same checkout. Check that the version includes `ops`. Run these checks from
the repository root.

```bash
python3 -m pytest -v --enable-perf=false --skip-acc-check=false \
  tests/python/operators/matmul/test_gemm_nt.py \
  tests/python/operators/indexer/test_mqa_logits.py \
  tests/python/operators/moe/test_bf16_mega_gate.py
```

## Updating the kernels

Track [DeepSeek's main branch](https://github.com/deepseek-ai/DeepGEMM-Ascend).
[UPSTREAM.json](../../csrc/deep_gemm/arch35/UPSTREAM.json) maps upstream paths
to the files we ship and records SHA-256 hashes with LF line endings. Review
the upstream diff from the recorded commit and keep the bindings limited to
these operators. Update the manifest and header revisions together. Rebuild
from a clean tree and compare accuracy and device task times on the same stack.

## 中文

从同一份源码安装 `sgl_kernel_npu` 和 [DeepGEMM wheel](README.md#build)。
确认版本尾缀包含 `ops`，再执行[精度测试](#build-and-test)。通过
`sgl_kernel_npu.operators` 调用这五个接口。首次调用时，后端会加载
`deep_gemm._C.ops`，使用随包安装的头文件编译设备内核。

升级时以 DeepSeek 官方 main 为准，按 [来源清单](../../csrc/deep_gemm/arch35/UPSTREAM.json)
核对上游差异、提交号和文件校验值。同步更新依赖版本后，从干净目录重新构建，
在相同环境下核对精度和设备任务耗时。
