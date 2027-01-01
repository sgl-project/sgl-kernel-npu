# 三方算子构建缓存维护说明

本文面向维护 kernel CI 和 Release 流水线的人员。内容按外部 fork 读取 main 已验证产物的方案（PR #1296）合入 main 后的行为编写。

## 缓存解决什么问题

三方算子编译耗时较长。CI 使用两类可复用数据。

| 数据 | 内容 | 主要使用者 |
| --- | --- | --- |
| per-unit GitHub Actions Cache | 每个三方构建单元一个经过校验的归档 | Refresh 和 Release 任务 |
| 已验证 artifact | 一次 Refresh 验证后生成的小 manifest 和 bundles artifact | 外部 fork PR，以及 artifact 迁移 |

manifest 记录每个单元的 CANN 版本、目标架构、构建环境、配方身份和内容摘要。使用者必须先校验 manifest 和 bundle 内容，`setup.py` 才能复用产物。

bundles artifact 不是 Release 使用的缓存。Release 恢复 per-unit Actions Cache。Refresh 验证 wheel 成功后，会发布新的 manifest/bundles artifact pair，供后续外部 fork PR 下载。

## 仓库变量

### `KERNEL_THIRD_PARTY_CACHE_ENABLED`

变量不存在或不等于 `true` 时，默认关闭共享缓存。

设为 `true` 后，以下可信路径可以使用共享三方缓存。

- `main` 上的 Refresh 可以恢复和更新 per-unit Cache。
- Release 可以恢复 per-unit Cache。
- 同仓 PR 可以使用仓库配置的共享缓存路径。
- 外部 fork PR 可能无法读取 base 仓库变量，但可以只读 main 生成的已验证 artifact。artifact 不存在或校验失败时，PR 会回退到源码冷编译。

将变量设为 `false` 可以关闭同仓 PR、Refresh 和 Release 的共享缓存使用。但它不能完全作为外部 fork artifact 读取的紧急开关，因为 fork 事件可能拿不到 base 仓库变量。需要立即停止外部 fork 读取时，应删除对应的已验证 artifact，或者修改 main 上的 workflow 门控。

### `KERNEL_RELEASE_SERIAL`

当 Release runner 资源紧张时，将该变量设为 `true`。Release 和 Refresh target 会使用串行 `-j16`，而不是通常的高并行配置。

这个变量只改变编译并行度，不会删除或使已有缓存失效。

## 正常 Refresh 流程

Refresh 负责维护 per-unit Actions Cache，同时发布经过验证的 artifact。

```text
main push 或手动运行 workflow
        ↓
选择受影响或缺失的目标
        ↓
恢复 per-unit Actions Cache
        ↓
只编译缺失或变化的单元
        ↓
保存 per-unit Cache
        ↓
组装、安装并加载 kernel wheel
        ↓
发布 manifest + bundles artifact
```

Refresh build 不使用旧 bundles artifact 代替缺失的 per-unit Cache。只要某个 per-unit 条目缺失，就重新编译并保存。这样可以避免把“当前工作区有恢复出来的文件”误认为“远程 Cache 已经重新发布”。

## 手动运行 Refresh

首次启用变量、缓存出现问题，或者可信构建流程发生变化后，可以按以下步骤运行。

1. 打开仓库的 **Actions** 页面。
2. 选择 **Refresh third-party caches**。
3. 点击 **Run workflow**。
4. 分支选择 `main`。
5. 启动 workflow。

手动运行没有上一条 commit 范围，因此 planner 会检查所有启用的目标。任务会按照 workflow 矩阵和 runner 限制使用多个 runner。

每个目标都需要确认以下结果。

- Build job 成功。
- Verify job 成功。
- per-unit Cache 保存步骤成功。
- 发布了 `sgl-ci-tp-manifest-v3-<target>`。
- 发布了 `sgl-ci-tp-bundles-v3-<target>`。
- 两个 artifact 来自同一次经过验证的 Refresh run。

如果失败原因是临时 runner 或网络问题，可以重新运行 workflow。如果是源码、环境或 wheel 加载的确定性错误，单纯重跑不会解决根因。

## 外部 fork PR 的行为

外部 fork PR 不能获得 base 仓库的写权限。PR 仍然使用普通的 `pull_request` workflow。

locator 首先查找一次经过验证的 main Refresh 生成的完整 pair。随后 NPU job 直接从 base 仓库下载 manifest 和 bundles 并进行校验。fork job 不能发布或替换已验证 artifact。

成功复用时，日志应能看到以下信号。

```text
找到完整的 manifest 和 bundles pair
manifest 下载成功
bundles 下载成功
bundle 校验成功
三方 restore 成功
Third-party cache hit: <unit>
```

locator、下载、校验或 restore 任一步失败时，PR 会继续走现有的源码冷编译路径。

## Release 的行为

Release 只恢复 per-unit Actions Cache，不下载大体积 bundles artifact。per-unit 条目缺失或无效时，本次 Release 会从源码编译对应单元。Release 本身不负责发布缓存。需要在 `main` 上运行 Refresh 来修复并重新填充缺失条目。

## 回退和维护边界

- runner 资源受限时，设置 `KERNEL_RELEASE_SERIAL=true`，降低 Release 和 Refresh 的编译并行度。
- 将 `KERNEL_THIRD_PARTY_CACHE_ENABLED` 设为非 `true`，停止同仓 PR、Refresh 和 Release 使用共享缓存。
- 必须立即停止外部 fork 读取时，删除对应的已验证 artifact。
- 不要手工编辑 manifest 或 bundle 归档。应通过可信的 Refresh 和 Verify run 修复。
- 缓存保留期和定时刷新是独立的维护事项。本文不改变 artifact 保留期，也不新增 nightly schedule。
