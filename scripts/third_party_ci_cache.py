#!/usr/bin/env python3
"""Transfer verified third-party units between CI jobs.

The publisher must attest the build's actual environment and dependency snapshot.
An ID supplied after the fact does not measure or lock dependencies. Only trusted
publishers may write the store. Local v1 records remain readable by setup.py.
"""
import argparse
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
import sysconfig
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python/sgl_kernel_npu"), str(REPO)]
from build_tools import third_party as tp
from build_tools.cann import _remove_tree

SCHEMA = 1
ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(doc):
    # Preserve the exact local v1 fingerprint serialization.
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def identity(value):
    text = value.removeprefix("sha256:")
    if not re.fullmatch(r"[a-f0-9]{64}", text):
        raise argparse.ArgumentTypeError("expected SHA-256 of the trusted build input")
    return "sha256:" + text


def portable_recipe(config, *, producer=False):
    """Normalize only known scheduling and interpreter arguments."""
    commands = list(config["commands"])
    require(
        all(
            isinstance(cmd, list) and all(isinstance(arg, str) for arg in cmd)
            for cmd in commands
        ),
        "invalid recipe command",
    )
    if config["builder"] == "ops_transformer" and commands:
        package = commands[0]
        if (
            package[:3] == ["bash", "build.sh", "--pkg"]
            and re.fullmatch(r"-j[1-9][0-9]*", package[-1])
            and all(
                arg == "--experimental"
                or arg.startswith(("--soc=", "--vendor_name=", "--ops="))
                for arg in package[3:-1]
            )
        ):
            commands[0] = [*package[:-1], None]
            return dict(config, commands=commands)
    if config["builder"] == "cann_recipes_infer" and len(commands) >= 2:
        # Recipes uses the same count for MAX_JOBS and cmake --parallel.
        jobs = config["jobs"]
        build = [
            "cmake",
            "--build",
            "ops/ascendc/build",
            "--target",
            "package",
            "--parallel",
        ]
        if type(jobs) is int and jobs > 0 and commands[1] == [*build, str(jobs)]:
            commands[1] = [*build, None]
            # Recipes expands sys.executable in two places. Only the producer
            # record can have a different Python path from the current runner.
            if len(commands) == 3 and commands[2]:
                python = commands[2][0]
                if (
                    (producer or python == sys.executable)
                    and PurePosixPath(python).is_absolute()
                    and commands[0][:1] == ["cmake"]
                    and commands[0][-1] == "-DPython3_EXECUTABLE=" + python
                    and commands[2][1:3]
                    == ["ops/ascendc/torch_ops_extension/sgl_setup.py", "bdist_wheel"]
                ):
                    commands[0] = [*commands[0][:-1], "-DPython3_EXECUTABLE={python}"]
                    commands[2] = ["{python}", *commands[2][1:]]
            return dict(config, commands=commands, jobs=None)
    return config


def portable_inputs(details, builder, *, producer=False):
    """Keep local v1 inputs intact while matching shared recipes across checkouts."""
    names = (
        "python/sgl_kernel_npu/build_tools/third_party.py",
        "python/sgl_kernel_npu/build_tools/cann.py",
        "third_party/" + builder + "/build.py",
    )
    scripts = details["scripts"]
    require(len(scripts) == len(names), "unexpected set of v1 scripts")
    normalized, roots = {}, set()
    for name in names:
        matches = [p for p in scripts if p.endswith("/" + name)]
        require(len(matches) == 1, "unexpected v1 script " + name)
        path = matches[0]
        require(
            PurePosixPath(path).is_absolute() and ".." not in PurePosixPath(path).parts,
            "invalid producer script path",
        )
        roots.add(path[: -len(name)])
        normalized[name] = scripts[path]
    require(len(roots) == 1, "producer scripts span multiple checkouts")
    # Keep the SDK's build metadata, selected tool versions and compiler flags.
    # CI supplies the actual toolchain and runtime libraries. selection() adds
    # Python SOABI and libc. Local v1 records still use exact input values.
    env = details["environment"]
    sdk = PurePosixPath(env["ASCEND_HOME_PATH"])
    return dict(
        schema=details["schema"],
        config=portable_recipe(details["config"], producer=producer),
        scripts=normalized,
        machine=details["machine"],
        sdk={
            str(PurePosixPath(k).relative_to(sdk)): v for k, v in details["sdk"].items()
        },
        packages={k: details["packages"][k] for k in ("torch", "torch_npu")},
        tools={
            "cmake": details["tools"]["cmake"],
            "cxx": details["tools"][env["CXX"] or "c++"],
        },
        flags={k: env[k] for k in ("CFLAGS", "CXXFLAGS", "LDFLAGS")},
    )


def file_mode(path):
    return path.lstat().st_mode


def relpath(name):
    p = PurePosixPath(name)
    require(
        p.parts and not p.is_absolute() and ".." not in p.parts and str(p) == name,
        "unsafe cache member: " + str(name),
    )
    return Path(name)


def directories(root, parts=(), create=False):
    """Reject symlink components, including an existing root's parents."""
    here = Path(root.anchor)
    for part in (*root.parts[1:], *parts):
        here = here / part
        if create:
            here.mkdir(exist_ok=True)
        require(stat.S_ISDIR(file_mode(here)), "not a real directory: " + str(here))
    return here


def read_record(path):
    require(stat.S_ISREG(file_mode(path)), "not a regular record: " + str(path))
    return tp.read_json(path)


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True)
        stream.write("\n")


@contextmanager
def exclusive(path, directory=False):
    flags = (os.O_DIRECTORY | os.O_RDONLY) if directory else (os.O_CREAT | os.O_RDWR)
    fd = os.open(path, flags | os.O_NOFOLLOW, 0o600)
    try:
        if not directory:
            require(stat.S_ISREG(os.fstat(fd).st_mode), "invalid local cache lock")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def layout(record, item):
    """Limit the export surface to a single upstream unit's runtime artifacts."""
    files = {k: relpath(v) for k, v in record["artifacts"].items()}
    keys = {"vendor", "license"}
    if item.get("python_bindings", True):
        keys.add("wheel")
    require(files.keys() == keys, "missing or unexpected artifact role")
    vendor = files["vendor"].parts
    require(
        len(vendor) == 4
        and vendor[0].startswith(item["name"] + "-")
        and vendor[1:3] == ("installed", "vendors"),
        "invalid v1 vendor layout",
    )
    require(
        files["license"] == Path(vendor[0], "source", relpath(item["license"])),
        "invalid v1 license layout",
    )
    if "wheel" in files:
        wheel = files["wheel"]
        require(
            wheel.parts[:2] == (vendor[0], "source") and wheel.suffix == ".whl",
            "invalid v1 binding wheel layout",
        )
    return files


def inspect_tree(root, files):
    for role, relative in files.items():
        path = directories(root, relative.parts[:-1]) / relative.name
        if role != "vendor":
            require(stat.S_ISREG(file_mode(path)), "invalid artifact: " + str(path))
            continue
        require(stat.S_ISDIR(file_mode(path)), "vendor must be a real directory")
        for entry in path.rglob("*"):
            mode = file_mode(entry)
            if stat.S_ISLNK(mode):
                require(
                    not os.path.isabs(os.readlink(entry))
                    and entry.resolve(strict=True).is_relative_to(path)
                    and entry.is_file(),
                    "invalid vendor symlink: " + str(entry),
                )
            else:
                require(
                    stat.S_ISREG(mode) or stat.S_ISDIR(mode),
                    "unexpected vendor file type: " + str(entry),
                )


def copy_payload(source, src_files, dest, dst_files):
    inspect_tree(source, src_files)
    for role, relative in src_files.items():
        path = dest / dst_files[role]
        path.parent.mkdir(parents=True, exist_ok=True)
        if role == "vendor":
            shutil.copytree(source / relative, path, symlinks=True)
        else:
            shutil.copy2(source / relative, path, follow_symlinks=False)


def check_record(record, item, key_inputs):
    require(
        isinstance(record, dict) and digest(record["inputs"]) == record["fingerprint"],
        "invalid producer v1 fingerprint",
    )
    producer = portable_inputs(record["inputs"], item["builder"], producer=True)
    require(producer == key_inputs, "producer inputs differ from this build")
    return layout(record, item)


def verify(record_path, record, payload, item):
    result = tp._load_cached(record_path, payload, item, record["fingerprint"])
    require(result is not None, "cached artifact hash or vendor inspection failed")


def selection(unit, normalized, environment_id, abi):
    return dict(
        cann_version=unit["cann_version"],
        arch_version=unit["arch_version"],
        machine=normalized["machine"],
        name=unit["name"],
        environment_id=environment_id,
        portable_inputs_sha256=digest(dict(inputs=normalized, abi=abi)),
        recipe_sha256=digest(
            dict(config=normalized["config"], scripts=normalized["scripts"])
        ),
    )


def build_environment(unit, normalized, environment_id, abi):
    """Detect environment drift even when the recipe also changed."""
    return digest(
        dict(
            cann_version=unit["cann_version"],
            arch_version=unit["arch_version"],
            environment_id=environment_id,
            abi=abi,
            inputs={
                k: v for k, v in normalized.items() if k not in ("config", "scripts")
            },
        )
    )


def content_id(root, record, files):
    """Call only alongside v1 file verification. Keep all file bytes, link text and modes."""
    members = {}
    for role, relative in files.items():
        path = root / relative
        # The runtime vendor and exact binding/license filenames affect packaging.
        members[role] = {"name": path.name, "entries": {}}
        entries = members[role]["entries"]
        for node in [path, *path.rglob("*")] if role == "vendor" else [path]:
            name = node.relative_to(path).as_posix()
            mode = file_mode(node)
            if stat.S_ISDIR(mode):
                entry = ["dir", stat.S_IMODE(mode)]
            else:
                value = record["hashes"][str(node.relative_to(root))]
                require(
                    isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
                    "invalid member digest",
                )
                if stat.S_ISLNK(mode):
                    entry = ["link", os.readlink(node), value]
                else:
                    entry = ["file", stat.S_IMODE(mode), value]
            entries[name] = entry
    return digest(members)


def validate_content(root, record, files, identity_fields):
    require(
        content_id(root, record, files)
        == identity_fields["locked_unit"]["content_sha256"],
        "artifact content does not match trusted lock",
    )


def envelope(path, identity_fields, unit, normalized):
    require(stat.S_ISDIR(file_mode(path)), "invalid store object")
    meta = read_record(path / "producer.json")
    require(
        set(p.name for p in path.iterdir()) == {"producer.json", "payload"},
        "unexpected store object members",
    )
    require(meta["identity"] == identity_fields, "shared cache identity mismatch")
    record = meta["record"]
    files = check_record(record, unit, normalized)
    payload = directories(path, ("payload",))
    # Reject extra transported files outside the expected artifact roots.
    ancestors = {p for f in files.values() for p in f.parents}

    def inspect_children(folder, rel):
        for entry in folder.iterdir():
            name = rel / entry.name
            if name in files.values():
                continue
            require(
                name in ancestors and stat.S_ISDIR(file_mode(entry)),
                "unexpected shared cache member: " + str(name),
            )
            inspect_children(entry, name)

    inspect_children(payload, Path())
    return record, files, payload


def read_local(local, fp, item, normalized):
    path = directories(local, ("cache",)) / (fp + ".json")
    record = read_record(path)
    require(record["fingerprint"] == fp, "wrong v1 record filename")
    files = check_record(record, item, normalized)
    inspect_tree(local, files)
    return record, files, path


def export_unit(store, local, item, fp, identity_fields, key, normalized, lock_id):
    target = store / key

    def existing():
        record, files, payload = envelope(target, identity_fields, item, normalized)
        inspect_tree(payload, files)
        # Use the upstream reader on the unwrapped record, outside the shared store.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            write_json(path, record)
            verify(path, record, payload, item)
        validate_content(payload, record, files, identity_fields)
        return "existing"

    directories(store, create=True)
    if os.path.lexists(target):
        return existing()
    local_record, local_files, source_path = read_local(local, fp, item, normalized)
    verify(source_path, local_record, local, item)
    validate_content(local, local_record, local_files, identity_fields)
    origin = local_record.get("ci_cache")
    if origin is not None:
        require(
            origin["key"] == key,
            "refusing to relabel a restored dependency or environment",
        )
        record = origin["producer"]
    else:
        record = local_record
    files = check_record(record, item, normalized)
    with tempfile.TemporaryDirectory(prefix=".publishing-", dir=store) as tmpdir:
        temporary = Path(tmpdir)
        obj = temporary / "object"
        payload = obj / "payload"
        payload.mkdir(parents=True)
        copy_payload(local, local_files, payload, files)
        path = temporary / "v1.json"
        write_json(path, record)
        verify(path, record, payload, item)
        validate_content(payload, record, files, identity_fields)
        write_json(
            obj / "producer.json",
            {
                "identity": identity_fields,
                "record": record,
                "producer_lock_id": lock_id,
            },
        )
        with exclusive(store, directory=True):
            if not os.path.lexists(target):
                obj.rename(target)
                return "exported"
    return existing()


def restore_unit(store, local, item, fp, details, identity_fields, key, normalized):
    index = directories(local, ("cache",), create=True)
    path = index / (fp + ".json")
    with exclusive(index / (fp + ".lock")):
        if os.path.lexists(path):
            try:
                require(key is not None, "not in trusted lock")
                local_record, local_files, _ = read_local(local, fp, item, normalized)
                verify(path, local_record, local, item)
                validate_content(local, local_record, local_files, identity_fields)
                origin = local_record.get("ci_cache")
                require(
                    origin is None or origin.get("key") == key,
                    "different shared identity",
                )
            except ERRORS:
                # Preserve every byte but keep setup.py from hitting stale content after a miss.
                quarantine = Path(tempfile.mkdtemp(prefix=".ci-quarantine-", dir=index))
                path.rename(quarantine / path.name)
            else:
                return "local-preserved" if origin is None else "local-hit"
        require(key is not None, "unit recipe absent from trusted artifact lock")
        directories(store)
        record, files, payload = envelope(
            store / key, identity_fields, item, normalized
        )
        temporary = Path(tempfile.mkdtemp(prefix=item["name"] + "-", dir=local))
        v1_tmp = None
        try:
            # The fresh unit directory is private until we publish the v1 record.
            dst_files = {role: Path(*part.parts[1:]) for role, part in files.items()}
            copy_payload(payload, files, temporary, dst_files)
            old_unit = files["vendor"].parts[0]
            hashes = {}
            for name, value in record["hashes"].items():
                parts = relpath(name).parts
                require(
                    parts[0] == old_unit and len(parts) > 1, "invalid hashed member"
                )
                hashes[str(Path(temporary.name, *parts[1:]))] = value
            rebuilt = dict(
                fingerprint=fp,
                inputs=details,
                hashes=hashes,
                artifacts={
                    k: str(temporary.relative_to(local) / v)
                    for k, v in dst_files.items()
                },
                ci_cache={"key": key, "producer": record},
            )
            # All readers can now verify this consumer-local v1 record before publication.
            with tempfile.NamedTemporaryFile(
                mode="w", dir=index, delete=False
            ) as stream:
                v1_tmp = Path(stream.name)
                json.dump(rebuilt, stream, sort_keys=True)
            verify(v1_tmp, rebuilt, local, item)
            validate_content(local, rebuilt, layout(rebuilt, item), identity_fields)
            v1_tmp.replace(path)
            return "restored"
        except BaseException:
            _remove_tree(temporary)
            raise
        finally:
            if v1_tmp is not None:
                v1_tmp.unlink(missing_ok=True)


def locked_entries(path, expected):
    # Read once so a concurrent file replacement cannot change what is parsed.
    require(stat.S_ISREG(file_mode(path)), "invalid artifact lock")
    data = path.read_bytes()
    require(
        "sha256:" + hashlib.sha256(data).hexdigest() == expected,
        "artifact lock SHA-256 mismatch",
    )
    lock = json.loads(data)
    require(
        lock.get("schema") == SCHEMA and isinstance(lock["units"], list),
        "invalid lock format",
    )
    index = {}
    for entry in lock["units"]:
        require(
            set(entry)
            == {
                "cann_version",
                "arch_version",
                "machine",
                "name",
                "recipe_sha256",
                "content_sha256",
                "environment_id",
                "portable_inputs_sha256",
            },
            "invalid artifact lock entry",
        )
        require(
            isinstance(entry["content_sha256"], str)
            and re.fullmatch("[0-9a-f]{64}", entry["content_sha256"]),
            "invalid locked content digest",
        )
        selector = {k: v for k, v in entry.items() if k != "content_sha256"}
        k = digest(selector)
        require(k not in index, "duplicate artifact lock selector")
        index[k] = entry
    return index, lock.get("build_environment_sha256")


def miss_reason(trusted, selector):
    """Explain an exact-key miss without relaxing the matching rules."""
    candidates = list(trusted.values())
    for fields, reason in (
        (("name",), "unit absent from approved lock"),
        (
            ("cann_version", "arch_version", "machine"),
            "CANN, target or host CPU changed",
        ),
        (("environment_id",), "toolchain, runtime libraries or Torch ABI changed"),
        (("recipe_sha256",), "recipe, build arguments or scripts changed"),
        (
            ("portable_inputs_sha256",),
            "SDK, toolchain, platform, ABI or environment changed",
        ),
    ):
        candidates = [
            entry
            for entry in candidates
            if all(entry[k] == selector[k] for k in fields)
        ]
        if not candidates:
            return reason
    return "no exact match in approved lock"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("keys", "export", "restore", "lock"))
    p.add_argument("--arch-version", choices=("2201", "3510"), required=True)
    p.add_argument("--cann-version", help="assert the version of the initialized SDK")
    p.add_argument("-j", "--jobs", type=int, default=16)
    p.add_argument("--unit", action="append", help="resolved unit name (repeatable)")
    p.add_argument("--environment-id", required=True, type=identity)
    p.add_argument(
        "--artifact-lock",
        required=True,
        type=Path,
        help="trusted lock, or new output for lock",
    )
    p.add_argument(
        "--dependency-lock-id",
        type=identity,
        help="trusted SHA-256 of exact artifact lock file",
    )
    p.add_argument("--store", type=Path, help="trusted immutable-object directory")
    p.add_argument("--local-root", type=Path, default=REPO / "build/third_party")
    a = p.parse_args()
    if a.jobs <= 0 or (a.action in ("export", "restore") and a.store is None):
        p.error("positive --jobs and (for transfer) --store are required")
    sdk = tp.detect_cann_version()
    require(
        not a.cann_version or a.cann_version == sdk,
        "active SDK version differs from --cann-version",
    )
    plan = tp.resolve_plan(sdk, a.arch_version, a.jobs)
    if a.unit:
        require(
            set(a.unit) <= {i["name"] for i in plan},
            "unknown unit for this SDK/architecture",
        )
        plan = [i for i in plan if i["name"] in a.unit]
    if a.action != "lock" and not a.dependency_lock_id:
        p.error("transfer and keys require --dependency-lock-id")
    local = Path(os.path.abspath(a.local_root))
    store = Path(os.path.abspath(a.store)) if a.store else None
    if store is not None:
        require(
            not (store.is_relative_to(local) or local.is_relative_to(store)),
            "shared and local cache trees must be separate",
        )
    trusted, approved_environment = (
        locked_entries(a.artifact_lock, a.dependency_lock_id)
        if a.action != "lock"
        else ({}, None)
    )
    require(plan, "no selected units for requested SDK/architecture")
    abi = dict(
        python_soabi=sysconfig.get_config_var("SOABI"), libc=list(platform.libc_ver())
    )
    rows, seeds, bundle_keys = [], [], []
    environment = None
    for item in plan:
        fp, details = tp.build_fingerprint(item)
        normalized = portable_inputs(details, item["builder"])
        selector = selection(item, normalized, a.environment_id, abi)
        current = build_environment(item, normalized, a.environment_id, abi)
        require(
            environment in (None, current), "build environment changed between units"
        )
        environment = current
        if a.action == "lock":
            record, files, source_path = read_local(local, fp, item, normalized)
            verify(source_path, record, local, item)
            entry = dict(selector, content_sha256=content_id(local, record, files))
        else:
            entry = (
                trusted.get(digest(selector))
                if environment == approved_environment
                else None
            )
        identity_fields = dict(
            format=SCHEMA, environment=a.environment_id, locked_unit=entry, **abi
        )
        key = (
            digest(dict(identity=identity_fields, inputs=normalized)) if entry else None
        )
        if a.action == "lock":
            if "ci_cache" in record:
                require(
                    record["ci_cache"]["key"] == key,
                    "refusing to relabel a restored dependency or environment",
                )
            seeds.append(entry)
            bundle_keys.append(key)
            continue
        row = dict(
            name=item["name"],
            local_fingerprint=fp,
            build_environment_sha256=environment,
        )
        if key is not None:
            row.update(key=key)
        try:
            if a.action == "restore":
                row["status"] = restore_unit(
                    store, local, item, fp, details, identity_fields, key, normalized
                )
            else:
                require(
                    entry is not None, "unit recipe absent from trusted artifact lock"
                )
                row["status"] = (
                    "key"
                    if a.action == "keys"
                    else export_unit(
                        store,
                        local,
                        item,
                        fp,
                        identity_fields,
                        key,
                        normalized,
                        a.dependency_lock_id,
                    )
                )
        except ERRORS as exc:
            reason = miss_reason(trusted, selector) if entry is None else str(exc)
            if approved_environment is None:
                reason = "legacy lock lacks build_environment_sha256"
            row.update(status="miss", reason=reason)
        rows.append(row)
    if a.action == "lock":
        # Link the finished regular file without replacing an operator's previous trust anchor.
        with tempfile.TemporaryDirectory(dir=a.artifact_lock.parent) as tmp:
            scratch = Path(tmp) / "seed.json"
            lock = dict(
                schema=SCHEMA,
                build_environment_sha256=environment,
                units=seeds,
                # A hosted planner can spot evictions without a CANN install.
                # The consumer always re-derives keys from its own build plan.
                bundle_keys=bundle_keys,
            )
            write_json(scratch, lock)
            lock_id = "sha256:" + hashlib.sha256(scratch.read_bytes()).hexdigest()
            os.link(scratch, a.artifact_lock)
        print(json.dumps(dict(lock, dependency_lock_id=lock_id), indent=2))
        return
    print(json.dumps(dict(schema=SCHEMA, units=rows), sort_keys=True, indent=2))


if __name__ == "__main__":
    try:
        main()
    except ERRORS as exc:
        sys.exit(str(exc))
