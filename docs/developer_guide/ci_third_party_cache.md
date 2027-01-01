# Third-Party Kernel Cache Maintenance

This guide is for maintainers of the kernel CI and Release workflows. It documents the behavior after the external-fork artifact-read changes in PR #1296 are available on `main`.

## What the cache is for

Third-party kernels can take a long time to compile. The CI design keeps two different kinds of reusable data.

| Data | What it contains | Main consumers |
| --- | --- | --- |
| Per-unit GitHub Actions Cache | One verified archive for each third-party build unit | Refresh and Release jobs |
| Verified artifacts | A small manifest plus a bundles artifact from one verified Refresh run | External fork PRs and artifact migration |

The manifest records the exact CANN version, target architecture, build environment, recipe identity and content digest for every unit. A consumer must validate the manifest and bundle contents before `setup.py` can reuse them.

The bundles artifact is not the Release cache. Release restores the per-unit Actions Cache. A successful Refresh verifies a wheel and publishes a new manifest/bundles artifact pair for later external-fork PRs.

## Repository variables

### `KERNEL_THIRD_PARTY_CACHE_ENABLED`

This variable defaults to disabled when it is absent or not equal to `true`.

When enabled, it allows the trusted paths to use the shared third-party cache.

- `main` Refresh can restore and update per-unit cache entries.
- Release can restore per-unit entries.
- A same-repository PR can use the repository's configured shared-cache path.
- An external fork PR may read verified artifacts produced by `main` even when the base repository variable is unavailable in the fork event context. The fork path is read-only and falls back to a source build when the artifact is absent or fails validation.

Setting the variable to `false` disables the trusted same-repository, Refresh and Release paths. It is not a complete emergency stop for external-fork artifact reads because fork workflows may not receive the base repository variable. To stop an external-fork read immediately, remove the relevant verified artifacts or change the workflow gate on `main`.

### `KERNEL_RELEASE_SERIAL`

Set this variable to `true` when Release runner resources are under pressure. The Release and Refresh target workflows then use the serial `-j16` configuration instead of the normal high-parallel configuration.

This variable changes compiler parallelism. It does not delete or invalidate existing cache entries.

## Normal Refresh flow

A Refresh is the operation that keeps per-unit Actions Cache current and publishes the verified artifacts.

```text
main push or manual workflow dispatch
        ↓
select affected or missing targets
        ↓
restore per-unit Actions Cache
        ↓
compile only missing or changed units
        ↓
save per-unit cache entries
        ↓
assemble, install and load the kernel wheel
        ↓
publish manifest + bundles artifacts
```

The Refresh build does not use an old bundles artifact as a substitute for a missing per-unit cache. If a per-unit entry is missing, the unit is rebuilt and saved again. This avoids confusing a locally restored file with a remote cache entry that was never republished.

## Manual Refresh

Use this procedure after enabling the variable for the first time, after a cache incident, or after a trusted workflow change.

1. Open the repository's **Actions** page.
2. Select **Refresh third-party caches**.
3. Choose **Run workflow**.
4. Select the `main` branch.
5. Start the workflow.

A manual dispatch has no previous commit range, so the planner checks all enabled targets. It can use several runners at once according to the workflow matrix and runner limits.

For each target, confirm all of the following.

- The build job finishes successfully.
- The Verify job finishes successfully.
- The per-unit cache save steps succeed.
- `sgl-ci-tp-manifest-v3-<target>` is published.
- `sgl-ci-tp-bundles-v3-<target>` is published.
- Both artifacts come from the same verified Refresh run.

If a job fails because of a temporary runner or network problem, rerun the workflow. If compilation or wheel loading fails for a deterministic source or environment reason, rerunning alone does not fix that cause.

## External fork PR behavior

An external fork PR cannot be trusted with write access to the base repository. The PR remains a normal `pull_request` workflow.

The locator first finds a trusted pair from a verified `main` Refresh. The NPU job then downloads the manifest and bundles directly from the base repository and validates them. The fork job cannot publish or replace verified artifacts.

A successful reuse should show these signals in the job log.

```text
complete manifest and bundles pair located
manifest download succeeded
bundles download succeeded
bundle validation succeeded
third-party restore succeeded
Third-party cache hit: <unit>
```

If any locator, download, validation or restore step fails, the PR continues with the existing cold-build path.

## Release behavior

Release restores only per-unit Actions Cache. It does not download the large bundles artifact. A missing or invalid per-unit entry causes that unit to compile from source for the current Release. Release itself is not the cache publisher. Run Refresh on `main` to repair and repopulate missing entries.

## Rollback and maintenance boundaries

- Set `KERNEL_RELEASE_SERIAL=true` to reduce Release and Refresh compiler parallelism when runner resources are constrained.
- Set `KERNEL_THIRD_PARTY_CACHE_ENABLED` away from `true` to stop trusted same-repository, Refresh and Release use.
- Remove the affected verified artifacts when an external-fork read must be stopped immediately.
- Do not edit manifests or bundle archives by hand. Repair them through a trusted Refresh and Verify run.
- Cache retention and scheduled refresh are separate maintenance work. This document does not change artifact retention or add a nightly schedule.
