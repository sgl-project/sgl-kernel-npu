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
TRANSPORT_SLOTS = 4
PREPARED_RECEIPT = Path("/opt/sgl-kernel-ci/prepared-dependencies.json")
INSTALL_SCRIPTS = (
    "scripts/npu_ci_install_dependency.sh",
    "scripts/prepare_kernel_tests.sh",
)


def output(name, value):
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        print(f"{name}={value}", file=stream)


def configure():
    sdk, hardware = os.environ["CANN_VERSION"], os.environ["NPU_HARDWARE"]
    try:
        if sdk not in ("9.1.0", "9.2.0") or hardware not in HARDWARE:
            raise ValueError("unsupported CANN or target")
        targets = json.loads(os.environ.get("SITE_CONFIG") or "{}")
        config = targets.get(f"{sdk}-{hardware}") if isinstance(targets, dict) else None
        if not isinstance(config, dict):
            raise ValueError(f"no configuration object for {sdk}-{hardware}")
        image = config.get("image")
        if not isinstance(image, str) or not re.fullmatch(
            r"[a-z0-9][a-z0-9./:_-]*@" + DIGEST, image
        ):
            raise ValueError("an immutable registry image digest is required")
        lock = config.get("lock", "")
        if not isinstance(lock, str) or (lock and not re.fullmatch(DIGEST, lock)):
            raise ValueError("the approved lock must be a SHA-256 digest")
    except ValueError as error:
        if os.environ.get("REQUESTED_OPERATION") == "seed":
            raise SystemExit(f"Cannot seed this target: {error}") from None
        print(f"::notice::Skipping the cache pilot: {error}")
        return
    output("image", image)
    if lock:
        output("lock", lock)
    output("arch", HARDWARE[hardware][0])
    output("host", HARDWARE[hardware][1])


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
    output("id", json_digest(identity))


def preparation_receipt():
    import torch

    verify_target()
    hardware = os.environ["NPU_HARDWARE"]
    if platform.machine() != HARDWARE[hardware][1]:
        raise ValueError("Host CPU does not match the requested hardware target")
    installed = installed_environment()
    names = {name.lower().replace("_", "-") for name, _ in installed["python_packages"]}
    required = {
        "torch",
        "torch-npu",
        "triton-ascend",
        "setuptools",
        "wheel",
        "build",
        "pybind11",
    }
    if required - names:
        raise ValueError(f"Missing build packages: {sorted(required - names)}")
    versions = {}
    for tool in ("c++", "cmake", "git", "make", "ninja", "ccache", "uv"):
        versions[tool] = subprocess.check_output(
            [tool, "--version"], text=True, env={**os.environ, "LC_ALL": "C"}
        ).strip()
    sdk = Path(os.environ["ASCEND_HOME_PATH"])
    return {
        "schema": 1,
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
        "scripts": {name: hash_file(Path(name)) for name in INSTALL_SCRIPTS},
        "install_overrides": json_digest(
            {
                k: os.environ.get(k)
                for k in ("TRITON_ASCEND_WHL", "TORCH_CACHE_URL", "PYPI_CACHE_URL")
            }
        ),
        "tools": versions,
        "installed_environment": json_digest(installed),
    }


def record_preparation():
    receipt = preparation_receipt()
    PREPARED_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    PREPARED_RECEIPT.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")


def prepared():
    try:
        if not PREPARED_RECEIPT.is_file():
            print("No prepared image receipt. Installing dependencies in this job.")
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
            f"Prepared dependencies unavailable ({exc}). Installing dependencies in this job."
        )
        return False
    print(
        "Prepared image matches this checkout, target, and installed build environment."
    )
    return True


def cli(operation, lock_id=None, store=None):
    args = [
        sys.executable,
        "scripts/third_party_ci_cache.py",
        operation,
        "--arch-version",
        os.environ["ARCH_VERSION"],
        "--cann-version",
        os.environ["CANN_VERSION"],
        "--jobs",
        "16",
        "--environment-id",
        os.environ["BUILD_ENV_ID"],
        "--artifact-lock",
        str(LOCK),
    ]
    if operation != "lock":
        args += [
            "--dependency-lock-id",
            lock_id,
            "--store",
            str(store or TRANSFER / "objects"),
        ]
    response = subprocess.check_output(args, text=True)
    return json.loads(response)["units"]


def slots(keys):
    if len(set(keys)) != len(keys) or not all(
        re.fullmatch(r"[a-f0-9]{64}", key) for key in keys
    ):
        raise ValueError("Invalid or duplicate portable cache key")
    if len(keys) > TRANSPORT_SLOTS:
        raise ValueError("Selected units exceed the workflow's cache transport slots")
    for i, key in enumerate(keys, start=1):
        output(f"key{i}", key)


def plan():
    expected = os.environ.get("APPROVED_LOCK", "")
    if not LOCK.is_file() or hash_file(LOCK) != expected:
        print("Approved lock not restored. Running the ordinary cold build.")
        return
    units = cli("keys", expected)
    for unit in units:
        print(unit["name"], unit["status"], unit.get("reason", ""))
    slots([unit["key"] for unit in units if unit["status"] == "key"])
    output("ready", "true")


def bundle(action, source, destination):
    tool = Path(__file__).with_name("third_party_cache_bundle.py")
    return subprocess.run(
        [sys.executable, str(tool), action, str(source), str(destination)]
    )


def bundle_path(key):
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid portable cache key")
    return TRANSFER / "bundles" / (key + ".zip")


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
        for unit in cli("restore", lock_id, store=objects):
            print(unit["name"], unit["status"], unit.get("reason", ""))


def seed():
    # The lock command covers every unit in the resolved plan or exits on failure.
    locked_units = cli("lock")
    expected = [unit["name"] for unit in locked_units]
    if (
        not expected
        or len(expected) != len(set(expected))
        or len(expected) > TRANSPORT_SLOTS
    ):
        raise ValueError("The complete build plan must fit the available cache slots")
    identity = hash_file(LOCK)
    planned = cli("keys", identity)
    units = cli("export", identity)
    if any([row["name"] for row in result] != expected for result in (planned, units)):
        raise ValueError(
            "The candidate lock, key plan and export cover different units"
        )
    for chosen, unit in zip(planned, units):
        if (
            chosen["status"] != "key"
            or unit["status"] not in ("exported", "existing")
            or not chosen.get("key")
            or chosen["key"] != unit.get("key")
        ):
            reason = unit.get("reason", unit["status"])
            raise ValueError(f"Unit {unit['name']} unavailable for seed: {reason}")
    keys = [unit["key"] for unit in units]
    for key in keys:
        path = bundle_path(key)
        bundle("pack", TRANSFER / "objects" / key, path).check_returncode()
    slots(keys)
    output("lock", identity)
    print(f"Exported or verified all {len(units)} units. Checking remote availability.")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "prepared":
        sys.exit(0 if prepared() else 1)
    {
        "configure": configure,
        "verify-target": verify_target,
        "environment": environment,
        "record-preparation": record_preparation,
        "plan": plan,
        "restore": restore,
        "seed": seed,
    }[command]()
