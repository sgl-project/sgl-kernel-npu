# Standalone `attentions` wheel

Use this package for applications that call Laser Attention through `torch.ops.attentions.la`. The wheel bundles the Torch plugin and CANN operator files. The [component build script](../../csrc/attentions/build/build_ops.sh) selects `laser_attention`, `ada_block_sparse_attention` and `sparse_block_estimate` for the CANN targets `ascend910`, `ascend910b` and `ascend910_93`. The [Torch registrations](../../csrc/attentions/csrc/plugin/register_ops.cpp) define the plugin interfaces.

## Build and install

Use Linux with Python 3.10 or later, Python development headers, matching PyTorch and `torch_npu`, setuptools, wheel, CMake and a C++17 compiler. The installed CANN development toolkit must include `msopgen` and `bisheng`. From the repository root, load your toolkit environment (adjust the installation path if needed), build the wheel, and install it in the same Python environment.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh -a attentions
python3 -m pip install --force-reinstall --no-deps output/attentions-*.whl
```

On a machine with an available NPU, check that the installed plugin registers the Laser Attention entry in PyTorch. This check loads the plugin without running an attention computation.

```bash
python3 -c 'import torch, attentions; print(torch.ops.attentions.la)'
```

For applications using the main `sgl_kernel_npu.operators` API, see its [Laser Attention reference](../../docs/api/en/operators/attention/laser_attention.md) and [build guide](../../docs/build.md).
