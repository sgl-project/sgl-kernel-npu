# Operating the third-party build cache

Each target needs a prepared image and an approved manifest (**lock**) to
reuse third-party builds. The lock links each unit's inputs to its content
digest. GitHub Actions stores vendor files, licenses and optional binding
wheels per unit. Each consuming build still compiles native operators and assembles a new kernel wheel.

| Consumer | When it can read the shared cache |
| --- | --- |
| PR kernel tests | The wheel job runs for an approved target on the PR allowlist. A PR cannot publish a shared seed through this workflow. |
| Published Release | The Release matrix entry has its own approved image and lock. The PR allowlist does not apply. |
| Release workflow running on a PR | Exercises the build with the stock image. Skips shared Release cache selection and Release uploads. |
| Local `setup.py` | Uses local files under `build/third_party/`. It does not contact GitHub Actions. |

The transfer plan follows the selected units. Each eligible digest generates
one restore step. A seed uploads every bundle, while a refresh uploads only
new or repaired bundles before publishing the complete lock. Adding a unit to
an existing builder does not require a new workflow step. A new builder still
needs a build adapter and checks for its packaged files.

Changing only the transport code does not exercise shared reads in the
Release PR matrix. After a transport change, run a manual seed and a separate
consume on a trusted test target before enabling ordinary consumers. Check the
per-unit transfer steps as well as the final hit count. If the runner and
job container use different accounts, check that the runner can read the
generated `.third-party-ci/*-bundles/action.yml` in its checkout.

### Release scheduling and diagnostics

The default schedule applies to the Release checks on PRs, published Releases
and manual Release consumption. Both CANN versions use the same policy.

| Host and target | Build jobs | Third-party units at once | Native build starts |
| --- | ---: | ---: | --- |
| aarch64, arch 3510 | 16 | 1 | After all third-party units |
| aarch64, arch 2201 | 32 | 2 | Alongside third-party units |
| x86_64, either target | 32 | 2 | Alongside third-party units |

On aarch64, arch 3510 retains the earlier serial schedule after repeated
exit 137 on cold builds. Apply the same job count before restoring the
cache and during compilation. A partial hit can still require a large
third-party build. A full hit skips every third-party compiler. Each
active build has its own job count. Seeds and refresh jobs build units
sequentially. PR kernel tests use 16 jobs for both targets.

Read the kernel step's `System view` and `cgroup` lines together. Compare the
current cgroup (depth 0) with its visible ancestors. A CPU quota divided by
its period gives cores of CPU time. `peak_1s_cores` measures the highest
observed one-second average. `sampled_B` is the highest sampled cgroup
memory usage in bytes. The kernel memory peak includes earlier work in
that cgroup. Neither metric isolates the compiler from its child processes.

For exit 137, compare the starting and last `oom_kill` counts in
`memory.events` (v2) or `memory.oom_control` (v1). The separate system
view can include unrelated workloads. A low `system_min_available_kib`
points to machine-wide pressure. Check platform OOM and shutdown events
at the same time before attributing the exit. The step reports every
30 seconds, so a killed container may lose the last sample. Missing metrics
do not change the build's exit code.

## 1. Prepare one target

Use the exact strings below in repository variables and workflow inputs.
`a3` selects arch 2201 and `950` selects arch 3510.

| Target key | `cann_version` | `npu_hardware` | `release_arch` input | Image profile and host |
| --- | --- | --- | --- | --- |
| `9.2.0-a3` | `9.2.0` | `a3` | `pr` | `pr`, aarch64 |
| `9.2.0-950` | `9.2.0` | `950` | `pr` | `pr`, x86_64 |
| `<version>-<hardware>-<host>` | `9.2.0` or `9.3.0` | `a3` or `950` | `x86_64` or `aarch64` | `release`, matching host |

Build from the repository root on a trusted builder for the target host.
Set `BASE_IMAGE` to the matching CANN image from the wheel or Release workflow
pinned by registry digest. Set `PREPARED_TAG` to a writable registry tag.
The following command publishes an image for `9.2.0-950-x86_64`. For aarch64 use `linux/arm64`.

```bash
docker buildx build --platform linux/amd64 --push \
  -f .github/third-party-ci.Dockerfile \
  --build-arg BASE_IMAGE="${BASE_IMAGE:?set a base image ending in @sha256:...}" \
  --build-arg CACHE_PROFILE=release \
  --build-arg CANN_VERSION=9.2.0 \
  --build-arg NPU_HARDWARE=950 \
  -t "${PREPARED_TAG:?set a registry image tag}" .
docker buildx imagetools inspect "$PREPARED_TAG"
```

Record the **prepared image's** registry path and digest. Verify that runners
can pull it. The Dockerfile installs the dependencies and records the host,
CANN, install scripts, packages and tools in
`/opt/sgl-kernel-ci/prepared-dependencies.json`. The PR profile also installs
test dependencies. Build each profile separately, even on the same CPU.

## 2. Seed, review and test

Open **Settings → Secrets and variables → Actions → Variables**. Preserve
other targets in each repository variable. Keep credentials out of variables.

1. For initial setup set `KERNEL_THIRD_PARTY_CACHE_DISABLED=true`. This pauses
   normal reads and refreshes for **all targets**. Manual checks remain available.
   Leave `KERNEL_THIRD_PARTY_CI_PR_TARGETS` empty.
2. Add the target to `KERNEL_THIRD_PARTY_CI` with the image only. Replace the
   placeholder with 64 lowercase hexadecimal digits.

   ```json
   {
     "9.2.0-950-x86_64": {
       "image": "registry.example.org/kernel/ci@sha256:<image-digest>",
       "auto_refresh": false
     }
   }
   ```

3. A maintainer with workflow dispatch access runs **Actions → Third-party build
   cache pilot → Run workflow** on the default branch. Select `seed` and the
   three inputs from the same row above. This builds a candidate and uploads
   its bundles and lock without changing any approval.
4. Review the run revision, upstream commits in `third_party/profiles/`, image
   digest and unit list. Download `candidate-lock-*`. Compare the SHA-256 of
   the extracted `artifacts.json` with the candidate digest in the run summary.
5. After review add `"lock": "sha256:<manifest-digest>"` to this target's
   object in `KERNEL_THIRD_PARTY_CI`. This is the manual approval. Keep normal
   reads paused and run `consume` with the same inputs on a fresh job.
   Require `Confirmed N cache hits in setup.py` for all planned units. A
   successful cold build alone cannot pass this check.
6. For PRs, add only reviewed PR keys to `KERNEL_THIRD_PARTY_CI_PR_TARGETS`,
   for example `9.2.0-a3,9.2.0-950` without spaces. Release keys become eligible
   with their own approved lock. Set `KERNEL_THIRD_PARTY_CACHE_DISABLED=false`
   when ready. Start a new run to check the result.

## 3. Enable incremental refresh on main (optional)

Initialize `KERNEL_THIRD_PARTY_ACTIVE_LOCKS` to `{}` only if absent. Create the
`third-party-cache-promotion` environment, restrict deployments to `main` and
store `KERNEL_THIRD_PARTY_PROMOTION_TOKEN` **only as an environment secret**.
Grant the token repository Variables read and write access for this repository.
Keep it out of repository and organization secrets. Set `"auto_refresh": true`
only on targets with a tested seed.

With `main` as the default branch, matching pushes select affected targets.
Running **Refresh affected third-party caches** manually on `main` checks all
enabled targets. The build reuses valid units, compiles misses and publishes
the replacements. A separate read-only job restores the full candidate,
requires every unit to hit, assembles and installs the wheel and loads the
host libraries and bindings. Device execution needs separate tests.

Before updating `KERNEL_THIRD_PARTY_ACTIVE_LOCKS`, promotion rechecks the
revision, settings and stop switch. Check `source`, `previous` and `lock` after
promotion. An active lock applies only while automatic refresh is enabled
and its image and manual seed still match.

## 4. Diagnose and recover

- **Check the build log.** Compare `Kernel build` and `Release image` for
  Release jobs. Compare `Eligible third-party units`, `Verified third-party units`
  and each `Third-party cache hit` or `miss`. A matching GitHub key alone
  does not prove that the compiler used the cached files.
- **One missing or corrupt bundle.** Ordinary builds recompile that unit.
  For a corrupt entry, delete only its exact `sgl-ci-tp-bundle-v2-…` key under
  **Actions → Caches**. Several locks can share the bundle. Retain the valid
  manifest, then run refresh for enabled targets or repeat the manual seed
  and review steps. Fix or revert a bad source revision before rebuilding.
- **Missing lock or changed build environment.** Ordinary builds can compile
  from source. Refresh requires a valid baseline. Rebuild the prepared image
  if its receipt no longer matches, then seed and approve a new lock.
- **Withdraw a bad approval.** Set `auto_refresh` to `false` for the target
  to return to the manual seed. Remove that target's active entry before
  re-enabling refresh. Replace or remove a suspect manual lock as well.
  Deleting cache files alone leaves the approval in place. If a promotion
  reports a read-back failure, inspect the live variable before retrying.
- **Stop all shared reads and refreshes.** Set
  `KERNEL_THIRD_PARTY_CACHE_DISABLED=true`. Manual seed and consume remain
  available. To disable just the PR pilot for one target, remove its key
  from the PR allowlist. An absent or failed pilot falls back to the
  standard wheel job unless cancelled.
- **Reduce Release concurrency.** Set `KERNEL_RELEASE_SERIAL=true` to run
  third-party units one at a time, then native compilation, with 16 jobs.
  This switch is independent of cache reads. Use both switches to restore
  the stock image and serial schedule. An image pull failure, incompatible
  host or out-of-memory error can still fail a Release. Start a new build
  after correcting the settings. Release does not retry automatically.
