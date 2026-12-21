# syntax=docker/dockerfile:1
# Build from the repository root with an immutable CANN BASE_IMAGE and the
# same CANN_VERSION and NPU_HARDWARE as the intended cache job.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG CANN_VERSION
ARG NPU_HARDWARE
# Release only installs the publishing job dependencies, without PR test packages.
ARG CACHE_PROFILE=pr

RUN --mount=type=bind,source=scripts,target=/tmp/sgl-ci/scripts \
    --mount=type=bind,source=.github/scripts,target=/tmp/sgl-ci/.github/scripts \
    --mount=type=bind,source=python/sgl_kernel_npu/build_tools,target=/tmp/sgl-ci/python/sgl_kernel_npu/build_tools \
    bash -euc '[[ "$BASE_IMAGE" =~ @sha256:[a-f0-9]{64}$ ]] || { echo "Supply a digest-pinned BASE_IMAGE" >&2; exit 1; }; \
      case "$NPU_HARDWARE" in a3|950) ;; *) echo "Supply NPU_HARDWARE=a3 or 950" >&2; exit 1 ;; esac; \
      cd /tmp/sgl-ci; \
      pip install uv; \
      bash scripts/npu_ci_install_dependency.sh --cann-version "$CANN_VERSION"; \
      if [[ "$CACHE_PROFILE" == pr ]]; then \
        config="$(mktemp)"; \
        GIT_CONFIG_GLOBAL="$config" GITHUB_WORKSPACE="$PWD" bash scripts/prepare_kernel_tests.sh --dependencies-only; \
        rm -f -- "$config"; \
      fi; \
      EXPECTED_HOST="$(uname -m)" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        python3 .github/scripts/third_party_cache_workflow.py record-preparation'
