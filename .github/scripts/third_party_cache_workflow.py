"""Bridge per-unit CLI results and GitHub Actions cache steps."""

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from importlib.metadata import distributions
from pathlib import Path

DIGEST = r"sha256:[a-f0-9]{64}"
WORKSPACE = Path(os.environ.get("GITHUB_WORKSPACE", "."))
TRANSFER = WORKSPACE / ".third-party-ci"
LOCK = TRANSFER / "artifacts.json"
HARDWARE = {"a3": ("2201", "aarch64"), "950": ("3510", "x86_64")}
PREPARED_RECEIPT = Path("/opt/sgl-kernel-ci/prepared-dependencies.json")
INSTALL_SCRIPTS = (
    "scripts/npu_ci_install_dependency.sh",
    "scripts/prepare_kernel_tests.sh",
)


def output(name, value):
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        print(f"{name}={value}", file=stream)


def target_config(config, *, seed=False):
    if not isinstance(config, dict):
        raise ValueError("missing target configuration")
    image = config.get("image")
    if not isinstance(image, str) or not re.fullmatch(
        r"[a-z0-9][a-z0-9./:_-]*@" + DIGEST, image
    ):
        raise ValueError("an immutable registry image digest is required")
    lock = config.get("lock", "")
    if not isinstance(lock, str) or (lock and not re.fullmatch(DIGEST, lock)):
        raise ValueError("the approved lock must be a SHA-256 digest")
    if not seed and not lock:
        raise ValueError("no approved lock for this target")
    return {"image": image, "lock": lock}


def site_config():
    targets = json.loads(os.environ.get("SITE_CONFIG") or "{}")
    if not isinstance(targets, dict):
        raise ValueError("expected a target map")
    if os.environ.get("ACTIVE_LOCKS"):
        from third_party_activation import active_targets

        return active_targets(targets, os.environ["ACTIVE_LOCKS"])
    return targets


def release_targets():
    """Only approved Release targets can override the stock matrix image."""
    approved = {}
    try:
        targets = site_config()
    except ValueError:
        print("::warning::Invalid third-party configuration. Using stock images.")
        targets = {}
    for name, config in targets.items():
        if not re.fullmatch(r"9\.[23]\.0-(a3|950)-(aarch64|x86_64)", name):
            continue
        try:
            approved[name] = target_config(config)
        except ValueError as exc:
            print(f"::notice::{name}: {exc}. Using the stock image.")
    output("targets", json.dumps(approved, separators=(",", ":")))


def configure():
    sdk, hardware = os.environ["CANN_VERSION"], os.environ["NPU_HARDWARE"]
    host = os.environ.get("RELEASE_ARCH") or "pr"
    operation = os.environ.get("REQUESTED_OPERATION")
    try:
        if hardware not in HARDWARE or host not in ("pr", "x86_64", "aarch64"):
            raise ValueError("unsupported host or target")
        if sdk != "9.2.0" and not (host != "pr" and sdk == "9.3.0"):
            raise ValueError("unsupported CANN version for this workflow")
        name = f"{sdk}-{hardware}"
        if host != "pr":
            name += "-" + host
        config = target_config(site_config().get(name), seed=operation == "seed")
    except ValueError as error:
        if operation:
            raise SystemExit(f"Cannot run this target: {error}") from None
        print(f"::notice::Skipping the cache pilot: {error}")
        return
    arch, pr_host = HARDWARE[hardware]
    if host == "pr":
        runner = "linux-amd64-a5-1" if hardware == "950" else "linux-aarch64-a3-800t-2"
    else:
        runner = ["self-hosted", "Linux", "X64" if host == "x86_64" else "ARM64", "cpu"]
    output("runner", json.dumps(runner))
    output("image", config["image"])
    output("lock", config["lock"])
    output("arch", arch)
    output("host", pr_host if host == "pr" else host)
    output("profile", "pr" if host == "pr" else "release")


def hash_file(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def verify_target():
    if platform.machine() != os.environ["EXPECTED_HOST"]:
        raise RuntimeError("Runner host CPU does not match the configured target")
    sys.path.insert(0, str(Path.cwd() / "python/sgl_kernel_npu"))
    from build_tools.third_party import detect_cann_version

    if detect_cann_version() != os.environ["CANN_VERSION"]:
        raise RuntimeError("Active CANN SDK does not match the selected CI target")


def installed_environment():
    import torch

    dpkg = subprocess.check_output(
        [
            "dpkg-query",
            "-W",
            "-f=${binary:Package}\t${Architecture}\t${Version}\t${db:Status-Abbrev}\n",
        ]
    )
    packages = sorted((dist.metadata["Name"], dist.version) for dist in distributions())
    return {
        "dpkg": sorted(dpkg.decode().splitlines()),
        "python_packages": packages,
        "torch_cxx11_abi": torch.compiled_with_cxx11_abi(),
    }


def json_digest(data):
    return (
        "sha256:"
        + hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    )


def environment():
    identity = {"image": os.environ["PINNED_IMAGE"], **installed_environment()}
    for field, value in identity.items():
        print(f"Build environment {field}: {json_digest(value)}")
    output("id", json_digest(identity))


def preparation_receipt():
    import torch

    verify_target()
    hardware = os.environ["NPU_HARDWARE"]
    profile = os.environ.get("CACHE_PROFILE", "pr")
    if profile not in ("pr", "release") or hardware not in HARDWARE:
        raise ValueError("Unknown cache profile or hardware target")
    if profile == "pr" and platform.machine() != HARDWARE[hardware][1]:
        raise ValueError("Host CPU does not match the requested hardware target")
    installed = installed_environment()
    names = {name.lower().replace("_", "-") for name, _ in installed["python_packages"]}
    required = {
        "torch",
        "torch-npu",
        "setuptools",
        "wheel",
        "build",
        "pybind11",
    }
    scripts = INSTALL_SCRIPTS[:1]
    overrides = ["TORCH_CACHE_URL", "PYPI_CACHE_URL"]
    if profile == "pr":
        scripts = INSTALL_SCRIPTS
        overrides += ["TRITON_ASCEND_WHL", "TILELANG_ASCEND_WHL"]
        required.add("triton-ascend")
    if required - names:
        raise ValueError(f"Missing build packages: {sorted(required - names)}")
    versions = {}
    for tool in ("c++", "cmake", "git", "make", "ninja", "ccache", "uv"):
        versions[tool] = subprocess.check_output(
            [tool, "--version"], text=True, env={**os.environ, "LC_ALL": "C"}
        ).strip()
    sdk = Path(os.environ["ASCEND_HOME_PATH"])
    return {
        "schema": 2,
        "profile": profile,
        "cann": os.environ["CANN_VERSION"],
        "hardware": hardware,
        "host": platform.machine(),
        "python": sys.version,
        "torch": str(torch.__version__),
        "sdk_metadata": {
            name: hash_file(sdk / name)
            for name in ("version.cfg", "compiler/version.info")
            if (sdk / name).is_file()
        },
        "scripts": {name: hash_file(Path(name)) for name in scripts},
        "install_overrides": json_digest({k: os.environ.get(k) for k in overrides}),
        "tools": versions,
        **{key: json_digest(value) for key, value in installed.items()},
    }


def record_preparation():
    receipt = preparation_receipt()
    PREPARED_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    PREPARED_RECEIPT.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")


def prepared():
    try:
        if not PREPARED_RECEIPT.is_file():
            print("No prepared image receipt. Rebuild the pinned CI image.")
            return False
        expected = json.loads(PREPARED_RECEIPT.read_text())
        actual = preparation_receipt()
        if not isinstance(expected, dict):
            raise ValueError("invalid receipt")
        changed = sorted(
            k
            for k in expected.keys() | actual.keys()
            if k not in expected or k not in actual or expected[k] != actual[k]
        )
        if changed:
            raise ValueError("changed fields: " + ", ".join(changed))
    except (
        AttributeError,
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as exc:
        print(
            f"Prepared dependencies unavailable ({exc}). Rebuild the pinned CI image."
        )
        return False
    print(
        "Prepared image matches this checkout, target, and installed build environment."
    )
    return True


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
                "key": f"sgl-ci-tp-bundle-v2-{key}",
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
    expected = os.environ.get("APPROVED_LOCK", "")
    if not LOCK.is_file() or hash_file(LOCK) != expected:
        print("Approved lock not restored. Running the ordinary cold build.")
        return
    units = cli("keys", expected)
    for unit in units:
        print(unit["name"], unit["status"], unit.get("reason", ""))
    keys = [unit["key"] for unit in units if unit["status"] == "key"]
    print(f"Eligible third-party units: {len(keys)}/{len(units)}")
    bundle_action(keys, publish=False)
    output("ready", "true")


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
        raise ValueError("Build environment changed during refresh. Run a manual seed.")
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


def seed():
    identity, keys = pack_candidate(TRANSFER, {})
    bundle_action(keys, publish=True)
    output("lock", identity)
    print(f"Exported or verified all {len(keys)} units. Checking remote availability.")


def verified_units(*, allow_missing=False):
    """Revalidate the local v1 records without fetching or compiling anything."""
    approved = os.environ["APPROVED_LOCK"]
    if not approved or not LOCK.is_file() or hash_file(LOCK) != approved:
        raise ValueError("Missing or invalid approved lock. Run a manual seed.")
    previous = json.loads(LOCK.read_bytes())
    baseline = previous.get("build_environment_sha256")
    if not previous["units"] or not baseline:
        raise ValueError(
            "Missing build environment in approved lock. Run a manual seed."
        )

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
            raise ValueError("Build environment changed. Run a manual seed.")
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
    selected = [item for item in plan if item["name"] in names]
    if not names or tuple(item["name"] for item in selected) != names:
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
    reused, missing, baseline = verified_units(allow_missing=True)
    if missing:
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
        if not keys and identity == os.environ["APPROVED_LOCK"]:
            print("All units verified. No cache update needed.")
            return
        downloaded = TRANSFER.rename(Path(scratch) / "download")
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
    if command == "prepared":
        sys.exit(0 if prepared() else 1)
    {
        "configure": configure,
        "release-targets": release_targets,
        "verify-target": verify_target,
        "environment": environment,
        "record-preparation": record_preparation,
        "plan": plan,
        "check-hits": lambda: check_hits(Path(sys.argv[2])),
        "restore": restore,
        "seed": seed,
        "refresh": refresh,
        "verify-restored": verified_units,
        "verify-wheel": verify_wheel,
        "build-missing": lambda: build_missing(*sys.argv[2:]),
    }[command]()
