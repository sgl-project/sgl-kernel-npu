# Run both the portable cache CLI and setup.py in the Release login environment.
set -e
libs="$ASCEND_HOME_PATH/runtime/lib64/stub:$LD_LIBRARY_PATH:$ASCEND_HOME_PATH/$(arch)-linux/devlib"
# Login scripts can print a banner. Keep stdout reserved for CLI JSON.
# env -i 会清空全部环境变量；在 buildkitd --proxy-network 沙箱里出网只能走 pod 内
# MITM 代理（netns 无直连路由/DNS），必须把代理 env 透传进 login shell，否则
# git clone gitcode.com 直连时 DNS 解析失败（Could not resolve host）。普通
# runner 节点同样依赖透传的 squid 代理。
exec env -i PATH="$PATH" \
  HTTP_PROXY="$HTTP_PROXY" HTTPS_PROXY="$HTTPS_PROXY" \
  http_proxy="$http_proxy" https_proxy="$https_proxy" \
  ALL_PROXY="$ALL_PROXY" all_proxy="$all_proxy" \
  NO_PROXY="$NO_PROXY" no_proxy="$no_proxy" \
  bash --login -c 'export LD_LIBRARY_PATH="$1"; shift; exec "$@" >&3 3>&-' \
  bash "$libs" "$@" 3>&1 1>&2
