# syntax=docker/dockerfile:1
#
# 在 buildkitd worker 上构建 sgl-kernel-npu 的 wheel 产物。
# .github/workflows/build_and_release.yml 用 docker/build-push-action@v7
# 把本文件交给 buildkitd 执行（job pod postStart 已配好 buildx remote builder）。
# 最后用 scratch 收尾 stage 只导出 wheel，避免 type=local 把整个 CANN rootfs
# 拉回 job 容器。
#
# 缓存：依赖安装层与源码隔离（先只拷 install 脚本、后拷全仓），配合 workflow
# 的 cache-from/to（type=registry），kernel 源码变更时 apt/pip/torch 层仍可命中。

ARG BASE_IMAGE
FROM ${BASE_IMAGE} AS build

ARG CANN_VERSION
ARG ARCH_VERSION
ARG BUILD_JOBS

WORKDIR /app

# 等价原 workflow 的 "Install dependency" 步骤（先拷脚本，隔离源码变更对缓存的影响）
COPY scripts/npu_ci_install_dependency.sh /app/scripts/
RUN bash scripts/npu_ci_install_dependency.sh --cann-version "$CANN_VERSION"

# 全量源码（含 third_party 子模块与 restore-third-party 恢复的缓存单元）
COPY . /app

# 等价原 workflow 的 "Build SGL-Kernel-NPU" 步骤。
# release_kernel.sh 以 login shell 载入 CANN 环境（与 job 容器行为一致）。
RUN bash .github/scripts/release_kernel.sh python3 setup.py \
      --arch-version "$ARCH_VERSION" --ops all --artifact wheel \
      --jobs "$BUILD_JOBS"

# 等价原 workflow 的 "Build Torch-Memory-Saver" 步骤
RUN bash --login -c \
  'export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/runtime/lib64/stub:${LD_LIBRARY_PATH}" && \
   ./build.sh -a memory-saver'

# 等价原 workflow 的 "Build DeepEP for a3 / 950" 步骤（仅 CANN 9.2.0 触发；
# 950 → arch-version 3510，a3 → 2201）
RUN bash --login -c '
  export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/runtime/lib64/stub:${LD_LIBRARY_PATH}"
  if [ "$CANN_VERSION" = "9.2.0" ]; then
    if [ "$ARCH_VERSION" = "3510" ]; then
      ./build.sh -a deepep Ascend950
    else
      ./build.sh -a deepep
    fi
  fi'

# 导出构建时 torch/python 版本，供 job 侧 Pack 步骤命名 zip（job 容器不装 torch）
RUN TORCH_VERSION="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c \
      'import torch; print(torch.__version__.split("+")[0])')" && \
    PYTHON_VERSION="$(python3 -c 'import platform; print(platform.python_version())' | \
      awk -F. '{print $1$2}')" && \
    printf 'TORCH_VERSION=%s\nPYTHON_VERSION=%s\n' "$TORCH_VERSION" "$PYTHON_VERSION" \
      > /app/output/build_info.txt

# 只导出产物目录（含 whl 与 build_info.txt）
FROM scratch AS artifacts
COPY --from=build /app/output/ /output/
