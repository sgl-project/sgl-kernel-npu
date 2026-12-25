"""Bridge per-unit CLI results and GitHub Actions cache steps."""

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

WORKSPACE = Path(os.environ.get("GITHUB_WORKSPACE", "."))
TRANSFER = WORKSPACE / ".third-party-ci"
LOCK = TRANSFER / "artifacts.json"


def output(name, value):
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        print(f"{name}={value}", file=stream)


def hash_file(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    """Run under the same login shell and Python as the real build."""
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import torch

    def compiler(command, flag):
        return subprocess.check_output([command, flag], text=True).strip()

    # Recipe, SDK metadata, CPU, Python SOABI, libc and flags are already
    # checked by the portable reader. Do not fingerprint unrelated packages.
    cc, cxx = os.getenv("CC", "cc"), os.getenv("CXX", "c++")
    stdlib = Path(compiler(cxx, "-print-file-name=libstdc++.so.6"))
    if not stdlib.is_absolute():
        raise ValueError("Cannot identify the C++ runtime")
    print(
        json.dumps(
            {
                "host": platform.machine(),
                "torch": torch.__version__,
                "torch_npu": version("torch-npu"),
                "torch_cxx11_abi": torch.compiled_with_cxx11_abi(),
                "cc": compiler(cc, "--version"),
                "cxx": compiler(cxx, "--version"),
                "libstdc++": hash_file(stdlib),
            },
            sort_keys=True,
        )
    )


def environment():
    lines = subprocess.check_output(
        [*build_python(), str(Path(__file__).resolve()), "identity"], text=True
    ).splitlines()
    info = json.loads(lines[-1])
    if info["host"] != os.environ["EXPECTED_HOST"]:
        raise ValueError("Unexpected host for third-party cache")
    fingerprint = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    print(f"Third-party build environment: {fingerprint}")
    output("id", "sha256:" + fingerprint)


def build_python():
    # Cache fingerprints and compilation must use the same login environment.
    if os.environ.get("CACHE_PROFILE") == "release":
        return ["bash", ".github/scripts/release_kernel.sh", "python3"]
    return [sys.executable]


def cli(operation, lock_id=None, store=None, *, transfer=TRANSFER, names=()):
    args = [
        *build_python(),
        "scripts/third_party_ci_cache.py",
        operation,
        "--arch-version",
        os.environ["ARCH_VERSION"],
        "--cann-version",
        os.environ["CANN_VERSION"],
        "--jobs",
        os.environ.get("BUILD_JOBS", "16"),
        "--environment-id",
        os.environ["BUILD_ENV_ID"],
        "--artifact-lock",
        str(transfer / "artifacts.json"),
    ]
    for name in names:
        args += ["--unit", name]
    if operation != "lock":
        args += [
            "--dependency-lock-id",
            lock_id,
            "--store",
            str(store or transfer / "objects"),
        ]
    response = subprocess.check_output(args, text=True)
    return json.loads(response)["units"]


def bundle_action(keys, *, publish):
    """Expand the validated unit list into a local action for this job."""
    if not keys:
        return
    if len(set(keys)) != len(keys) or not all(
        re.fullmatch(r"[a-f0-9]{64}", key) for key in keys
    ):
        raise ValueError("Invalid or duplicate portable cache key")

    # The runner loads local actions when their step starts. Only hex digests
    # enter the template. Never take action names or commands from the cache.
    mode = "publish" if publish else "restore"
    steps = []
    for key in keys:
        step = {
            "name": f"{mode} bundle {key[:12]}",
            "with": {
                "key": f"sgl-ci-tp-bundle-v3-{key}",
                "path": f".third-party-ci/bundles/{key}.zip",
            },
        }
        if publish:
            step["uses"] = "./.github/actions/publish-cache-entry"
        else:
            step["uses"] = (
                "actions/cache/restore@0057852bfaa89a56745cba8c7296529d2fc39830"
            )
            step["continue-on-error"] = True
            step["env"] = {"TAR_OPTIONS": "--no-same-owner"}
        steps.append(step)

    action = {
        "name": f"{mode} third-party bundles",
        "description": "Transfer one immutable archive per selected unit.",
        "runs": {"using": "composite", "steps": steps},
    }
    # Use a new directory, never an existing action from a previous transfer.
    directory = TRANSFER / f"{mode}-bundles"
    directory.mkdir()
    (directory / "action.yml").write_text(json.dumps(action, indent=2) + "\n")
    output("transfer", "true")


def plan():
    if not LOCK.is_file() or LOCK.is_symlink():
        print("No verified manifest available. Building missing units from source.")
        return
    # The previous manifest is an artifact of a verified main job. During
    # verification the build job supplies the digest independently of Cache.
    expected = hash_file(LOCK)
    candidate = os.environ.get("CANDIDATE_LOCK")
    if candidate and expected != candidate:
        raise ValueError("Downloaded manifest differs from the build job output")
    units = cli("keys", expected)
    for unit in units:
        print(unit["name"], unit["status"], unit.get("reason", ""))
    keys = [unit["key"] for unit in units if unit["status"] == "key"]
    print(f"Eligible third-party units: {len(keys)}/{len(units)}")
    bundle_action(keys, publish=False)
    output("lock", expected)


def download():
    """Expand a verified manifest into the cache restore steps.

    This mode is used by a host-side preparation job. It only needs the
    manifest artifact, so it does not import CANN or recompute the build
    environment. The container build job performs those checks before it
    activates any restored unit.
    """
    if not LOCK.is_file() or LOCK.is_symlink():
        raise ValueError("No verified manifest downloaded")
    keys = read_bundle_keys()
    bundle_action(keys, publish=False)
    output("lock", hash_file(LOCK))


def read_bundle_keys():
    """Read and validate the bundle list from the verified manifest."""
    if not LOCK.is_file() or LOCK.is_symlink():
        raise ValueError("No verified manifest downloaded")
    manifest = json.loads(LOCK.read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("Verified manifest is not an object")
    keys = manifest.get("bundle_keys")
    if not isinstance(keys, list) or not keys:
        raise ValueError("Verified manifest has no bundle keys")
    if not all(
        isinstance(key, str) and re.fullmatch(r"[a-f0-9]{64}", key) for key in keys
    ):
        raise ValueError("Verified manifest has invalid bundle keys")
    if len(set(keys)) != len(keys):
        raise ValueError("Verified manifest has duplicate bundle keys")
    return keys


def has_complete_bundles(transfer=None):
    """Return whether a manifest and every named bundle are already present.

    Refresh may receive a complete verified artifact from an earlier run.  In
    that case a no-op refresh should not republish the same manifest and copy
    the same large bundles again.  A manifest-only artifact deliberately
    returns false so the normal migration path can materialize its bundles
    from the durable per-unit cache.
    """
    transfer = TRANSFER if transfer is None else Path(transfer)
    manifest_path = transfer / "artifacts.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return False
    try:
        manifest = json.loads(manifest_path.read_bytes())
        keys = manifest.get("bundle_keys") if isinstance(manifest, dict) else None
    except (OSError, ValueError):
        return False
    if not isinstance(keys, list) or not keys:
        return False
    for key in keys:
        try:
            path = bundle_path(key, transfer=Path(transfer))
        except ValueError:
            return False
        if not path.is_file() or path.is_symlink():
            return False
    return True


def check_bundles():
    """Require a verified manifest artifact to carry every bundle it names."""
    keys = read_bundle_keys()
    missing = [
        key
        for key in keys
        if not bundle_path(key).is_file() or bundle_path(key).is_symlink()
    ]
    if missing:
        raise ValueError(
            "Verified artifact is missing bundle files: " + ", ".join(missing)
        )
    output("lock", hash_file(LOCK))


def bundle(action, source, destination):
    tool = Path(__file__).with_name("third_party_cache_bundle.py")
    return subprocess.run(
        [sys.executable, str(tool), action, str(source), str(destination)]
    )


def bundle_path(key, transfer=TRANSFER):
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid portable cache key")
    return transfer / "bundles" / (key + ".zip")


def restore():
    lock_id = os.environ["APPROVED_LOCK"]
    # Each restore starts with a new object store, even if a previous attempt was interrupted.
    with tempfile.TemporaryDirectory(dir=TRANSFER, prefix="unpacked-") as scratch:
        objects = Path(scratch)
        for unit in cli("keys", lock_id):
            if unit["status"] != "key":
                continue
            key = unit["key"]
            path = bundle_path(key)
            if path.is_file() and bundle("unpack", path, objects / key).returncode:
                print(f"Skipping corrupt bundle for {unit['name']}")
        units = cli("restore", lock_id, store=objects)
        for unit in units:
            print(unit["name"], unit["status"], unit.get("reason", ""))
        hits = sum(
            u["status"] in ("restored", "local-preserved", "local-hit") for u in units
        )
        print(f"Verified third-party units: {hits}/{len(units)}")


def check_hits(log):
    """Validation must not mistake a successful cold fallback for a hit."""
    units = cli("keys", os.environ["APPROVED_LOCK"])
    expected = sorted((unit["name"], "hit") for unit in units)
    seen = []
    with log.open(errors="replace") as stream:
        for line in stream:
            match = re.fullmatch(
                r"Third-party cache (hit|miss): ([a-z0-9_]+)", line.strip()
            )
            if match:
                seen.append((match[2], match[1]))
    if (
        not expected
        or sorted(seen) != expected
        or any(u["status"] != "key" for u in units)
    ):
        raise ValueError(f"Expected full third-party hits {expected}, got {seen}")
    print(f"Confirmed {len(seen)} cache hits in setup.py")


def verify_wheel():
    """Never activate a candidate based on a wheel rebuilt from source."""
    python = build_python()
    lock_id = os.environ["APPROVED_LOCK"]
    arch = os.environ["ARCH_VERSION"]
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "build.log"
        command = [
            *python,
            "setup.py",
            "--arch-version",
            arch,
            "--ops",
            "all",
            "--artifact",
            "wheel",
            "--jobs",
            os.environ["BUILD_JOBS"],
        ]
        # Stream diagnostics to Actions while keeping the hit list for check_hits.
        with log.open("wb") as stream, subprocess.Popen(
            command, stdout=subprocess.PIPE
        ) as process:
            for line in process.stdout:
                sys.stdout.buffer.write(line)
                stream.write(line)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        check_hits(log)
        wheels = list((WORKSPACE / "output").glob("sgl_kernel_npu-*.whl"))
        if len(wheels) != 1 or wheels[0].is_symlink() or not wheels[0].is_file():
            raise ValueError("Expected exactly one freshly built kernel wheel")
        wheel = str(wheels[0])
        site = str(Path(tmp) / "site")
        subprocess.run(
            [
                *python,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--no-compile",
                "--target",
                site,
                wheel,
            ],
            check=True,
        )
        subprocess.run(
            [
                *python,
                "-I",
                "-B",
                ".github/scripts/third_party_wheel_smoke.py",
                "--wheel",
                wheel,
                "--site",
                site,
                "--arch-version",
                arch,
                "--cann-version",
                os.environ["CANN_VERSION"],
                "--artifact-lock",
                str(LOCK),
                "--dependency-lock-id",
                lock_id,
            ],
            check=True,
        )
    output("verified", lock_id)


def pack_candidate(transfer, reused, *, baseline=None):
    # Always lock the full plan, including units reused from the previous lock.
    locked_units = cli("lock", transfer=transfer)
    expected = [unit["name"] for unit in locked_units]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("Expected a nonempty plan with unique unit names")
    identity = hash_file(transfer / "artifacts.json")
    planned = cli("keys", identity, transfer=transfer)
    if [row["name"] for row in planned] != expected or any(
        row["status"] != "key" or not row.get("key") for row in planned
    ):
        raise ValueError("Incomplete candidate key plan")
    if baseline and any(row["build_environment_sha256"] != baseline for row in planned):
        raise ValueError("Build environment changed during refresh.")
    keys = {row["name"]: row["key"] for row in planned}
    if any(keys.get(name) != key for name, key in reused.items()):
        raise ValueError("A verified unit changed during the build")
    pending = [name for name in expected if name not in reused]
    if not pending:
        return identity, []
    units = cli("export", identity, transfer=transfer, names=pending)
    if [unit["name"] for unit in units] != pending:
        raise ValueError("The candidate and export cover different units")
    for unit in units:
        if unit["status"] not in ("exported", "existing") or keys[
            unit["name"]
        ] != unit.get("key"):
            reason = unit.get("reason", unit["status"])
            raise ValueError(f"Unit {unit['name']} unavailable for seed: {reason}")
    for unit in units:
        key = unit["key"]
        path = bundle_path(key, transfer)
        bundle("pack", transfer / "objects" / key, path).check_returncode()
    return identity, [unit["key"] for unit in units]


def verified_units(*, allow_missing=False):
    """Revalidate the local v1 records without fetching or compiling anything."""
    approved = os.environ["APPROVED_LOCK"]
    if not approved or not LOCK.is_file() or hash_file(LOCK) != approved:
        raise ValueError("Missing or invalid approved lock.")
    previous = json.loads(LOCK.read_bytes())
    baseline = previous.get("build_environment_sha256")
    if not previous["units"] or not baseline:
        raise ValueError("Missing build environment in approved lock.")

    # An empty store lets restore check the actual local files, origin key and
    # content against the lock. It quarantines stale entries before any rebuild.
    with tempfile.TemporaryDirectory(dir=TRANSFER) as empty:
        units = cli("restore", approved, store=empty)
    if not units:
        raise ValueError("Empty refresh plan")
    reused, missing = {}, []
    for row in units:
        name = row["name"]
        if row["build_environment_sha256"] != baseline:
            if allow_missing and all(u["status"] == "miss" for u in units):
                print("Build dependencies changed. Rebuilding this target.")
                return {}, [u["name"] for u in units], None
            raise ValueError("Build environment changed.")
        if row["status"] == "local-hit" and bundle_path(row["key"]).is_file():
            reused[name] = row["key"]
        elif allow_missing and row["status"] == "miss":
            missing.append(name)
        else:
            raise ValueError(f"No verified restored entry for {name}: {row['status']}")
    if not allow_missing and [u["name"] for u in previous["units"]] != list(reused):
        raise ValueError("Restored units do not cover the exact candidate lock")
    print(f"Verified restored units: {len(reused)}/{len(units)}", flush=True)
    return reused, missing, baseline


def build_missing(version, arch, jobs, *names):
    """Run inside the same Python and CANN environment as the cache CLI."""
    sys.path[:0] = [str(Path.cwd() / "python/sgl_kernel_npu"), str(Path.cwd())]
    from build_tools import third_party as tp

    if tp.detect_cann_version() != version or int(jobs) < 1:
        raise ValueError("Invalid refresh build environment")
    plan = tp.resolve_plan(version, arch, int(jobs))
    selected = [item for item in plan if item["name"] in names] if names else plan
    if not selected or (names and tuple(item["name"] for item in selected) != names):
        raise ValueError("Unexpected missing units")
    # Never promote a residual local hit as an output of this refresh.
    for item in selected:
        fp, _ = tp.build_fingerprint(item)
        if os.path.lexists(
            tp.PROJECT_ROOT / "build/third_party/cache" / (fp + ".json")
        ):
            raise ValueError(f"Unexpected local record for {item['name']}")
    tp.build_dependencies(selected)


def refresh():
    approved = os.environ.get("APPROVED_LOCK")
    reused, missing, baseline = {}, [], None
    if approved:
        reused, missing, baseline = verified_units(allow_missing=True)
    if not approved or missing:
        print("Building third-party units:", ", ".join(missing) or "all", flush=True)
        subprocess.run(
            [
                *build_python(),
                str(Path(__file__).resolve()),
                "build-missing",
                os.environ["CANN_VERSION"],
                os.environ["ARCH_VERSION"],
                os.environ.get("BUILD_JOBS", "16"),
                *missing,
            ],
            check=True,
        )
    # lock and pack refuse to overwrite files. Keep downloads separate and
    # publish at the original paths so Actions uses the same cache version.
    with tempfile.TemporaryDirectory(dir=TRANSFER.parent) as scratch:
        stage = Path(scratch) / "candidate"
        (stage / "bundles").mkdir(parents=True)
        identity, keys = pack_candidate(stage, reused, baseline=baseline)
        migration_required = os.environ.get("LEGACY_ARTIFACT") == "true"
        if (
            approved
            and not migration_required
            and not keys
            and identity == approved
            and has_complete_bundles()
        ):
            print("All units verified. Existing complete cache is current.")
            return
        downloaded = TRANSFER.rename(Path(scratch) / "download")
        for key in reused.values():
            source = bundle_path(key, transfer=downloaded)
            target = bundle_path(key, transfer=stage)
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"Missing reused bundle {key}")
            shutil.copy2(source, target)
        try:
            stage.rename(TRANSFER)
        except OSError:
            downloaded.rename(TRANSFER)
            raise
    bundle_action(keys, publish=True)
    output("lock", identity)
    print(f"Prepared {len(keys)} replacement bundles and a complete candidate lock.")


if __name__ == "__main__":
    command = sys.argv[1]
    {
        "identity": identity,
        "environment": environment,
        "plan": plan,
        "download": download,
        "check-bundles": check_bundles,
        "restore": restore,
        "refresh": refresh,
        "verify-restored": verified_units,
        "verify-wheel": verify_wheel,
        "build-missing": lambda: build_missing(*sys.argv[2:]),
    }[command]()
