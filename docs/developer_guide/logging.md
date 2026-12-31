# sgl_kernel_npu 日志模块使用说明

## 背景

此前 kernel 仓的异常主要靠 `torch_check` 打印，缺少普通日志打屏、写文件和日志轮转能力，问题定位困难。本模块补齐统一日志能力，并对已有算子提供无侵入适配。

## 快速使用

```python
from sgl_kernel_npu.utils.logging import get_logger, log_call

logger = get_logger("activation.swiglu")

@log_call()
def swiglu_oai(...):
    logger.info("shape=%s", hidden_states.shape)
    ...
```

批量给已加载的全部算子挂关键日志（入口、耗时、异常）：

```python
import sgl_kernel_npu
from sgl_kernel_npu.utils.logging import install_operator_hooks

install_operator_hooks()
```

`install_operator_hooks()` 是幂等的，重复调用不会重复包装；运行时新增模块可再次调用补齐。

## 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `SGL_KERNEL_NPU_LOG_LEVEL` | `INFO` | DEBUG/INFO/WARNING/ERROR/CRITICAL |
| `SGL_KERNEL_NPU_LOG_STDOUT` | `1` | 是否打屏（stdout） |
| `SGL_KERNEL_NPU_LOG_TO_FILE` | `0` | 是否写文件 |
| `SGL_KERNEL_NPU_LOG_DIR` | `~/.sgl_kernel_npu/log` | 日志目录 |
| `SGL_KERNEL_NPU_LOG_FILE` | `sgl_kernel_npu.log` | 日志文件名（仅接受文件名，防路径穿越） |
| `SGL_KERNEL_NPU_LOG_MAX_BYTES` | `10485760` | 单文件轮转阈值 |
| `SGL_KERNEL_NPU_LOG_BACKUP_COUNT` | `5` | 轮转备份数 |
| `SGL_KERNEL_NPU_LOG_VERBOSE` | `0` | 是否带 pid/tid/文件名行号 |
| `SGL_KERNEL_NPU_LOG_DISABLE` | `0` | 一键关闭 |
| `SGL_KERNEL_NPU_LOG_PROPAGATE` | `1` | 是否向宿主 root logger 传播 |

示例：

```bash
export SGL_KERNEL_NPU_LOG_LEVEL=DEBUG
export SGL_KERNEL_NPU_LOG_TO_FILE=1
export SGL_KERNEL_NPU_LOG_DIR=/tmp/sgl_kernel_npu_logs
```

## 兼容性与回退

- 日志模块只依赖 Python 标准库 `logging`，无新增第三方依赖；在 NPU 不可用的 CPU 环境下也可独立导入测试。
- 日志文件不可写时自动降级为仅打屏，不影响算子导入与执行。
- 通过 `SGL_KERNEL_NPU_LOG_DISABLE=1` 或 `SGL_KERNEL_NPU_LOG_STDOUT=0` + `SGL_KERNEL_NPU_LOG_TO_FILE=0` 可随时关闭，原有行为零变化。
- 与 `attentions` 子包自带的 `mindie-sd` logger 相互独立，互不干扰。

## 测试

```bash
python -m pytest -q tests/python/sgl_kernel_npu/test_logging.py
```
