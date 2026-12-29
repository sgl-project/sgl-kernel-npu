"""Build pinned external operators in isolation and stage their runtime payload."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path, PurePosixPath

from build_tools.cann import PROJECT_ROOT, architecture, run
from build_tools.third_party_package import artifact_stem

# Explicit allowlist: configuration cannot import arbitrary Python code.
_ADAPTERS = {"ops_transformer", "cann_recipes_infer"}

# Third-party builds use a single SoC target for each architecture.
_SOC_BY_ARCH = {"2201": "ascend910_93", "3510": "ascend950"}
_ARCH_NAME_BY_VERSION = {"2201": "arch22", "3510": "arch35"}

# Profile filename reserved for runtime Python package dependency declarations.
_PYTHON_DEPS_FILENAME = "python_deps.json"
_PYTHON_PACKAGE_PATTERN = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_PYTHON_SPEC_CLAUSE_PATTERN = r"(?:==|!=|>=|<=|>|<|~=)\s*[0-9A-Za-z.*+!-]+"
_PYTHON_VALID_ARCHES = ("arch22", "arch35")
_PYTHON_BY_ARCH_FORBIDDEN_KEYS = {"arch", "by_arch"}
_PYTHON_INSTALL_MODES = {"required", "optional", "none"}
_PYTHON_EXTRA_PATTERN = r"[a-z][a-z0-9_-]*"
_PYTHON_URL_KEY_PATTERN = r"(?:any|aarch64|x86_64|cp\d+-(?:aarch64|x86_64))"
_PYTHON_URL_PLACEHOLDERS = {"pytag", "arch"}
_MANAGED_WHEEL_PACKAGES = {"torch", "torch_npu"}

# Prebuilt ops-transformer archives published for remote caching.
_BINARY_ROOT = "https://sglang.obs.cn-north-4.myhuaweicloud.com/sgl-kernel-npu/"

# Builders whose archives can be downloaded instead of compiled. Their Python
# wheels come from different source trees, but every archive stores the wheel
# directly under the archive root.
_BINARY_BUILDERS = {"ops_transformer", "cann_recipes_infer"}

# SDK metadata and --cann-version select profiles by the exact X.Y.Z release.
_CANN_VERSION_PATTERN = r"(\d+\.\d+\.\d+)(?:[-.][a-z][a-z0-9]*(?:[.-][a-z0-9]+)*)?"


@lru_cache(maxsize=None)
def get_adapter(name):
    if name not in _ADAPTERS:
        raise ValueError("Unsupported third-party builder: " + name)
    path = PROJECT_ROOT / "third_party" / name / "build.py"
    spec = importlib.util.spec_from_file_location("_sgl_builder_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(path.read_text())


def detect_cann_version():
    sdk = os.environ.get("ASCEND_HOME_PATH")
    if not sdk:
        raise RuntimeError("Initialize CANN: ASCEND_HOME_PATH is missing")
    for path in (Path(sdk) / "version.cfg", Path(sdk) / "compiler/version.info"):
        if path.is_file():
            match = re.search(
                r"(?im)^[ \t]*(?:version|version_dir)[ \t]*=[ \t]*"
                rf"{_CANN_VERSION_PATTERN}[ \t]*\r?$",
                path.read_text(),
            )
            if match:
                return match[1]
    raise RuntimeError("Cannot read an exact CANN release from SDK version metadata")


def resolve_soc_version(arch_version):
    """Return the third-party SoC target for the requested architecture."""
    try:
        return _SOC_BY_ARCH[str(arch_version)]
    except KeyError:
        raise ValueError(
            f"Unsupported third-party architecture {arch_version!r}. "
            "Expected 2201 or 3510."
        ) from None


def _normalize_cann_version(version):
    match = re.fullmatch(_CANN_VERSION_PATTERN, version, re.IGNORECASE)
    if not match:
        raise ValueError("Expected a CANN version, e.g. 9.3.0 or 9.3.0-beta.2")
    return match[1]


def _resolve_arch_name(arch):
    try:
        return _ARCH_NAME_BY_VERSION[str(arch)]
    except KeyError:
        raise ValueError(
            f"Unsupported third-party architecture {arch!r}. Expected 2201 or 3510."
        ) from None


def _validate_python_spec(spec):
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Python dependency spec must be a non-empty string")
    clauses = [clause.strip() for clause in spec.split(",") if clause.strip()]
    if not clauses or any(
        not re.fullmatch(_PYTHON_SPEC_CLAUSE_PATTERN, clause) for clause in clauses
    ):
        raise ValueError("Invalid Python dependency version specifier: " + spec)
    try:
        from packaging.specifiers import InvalidSpecifier, SpecifierSet
    except ImportError:
        return
    try:
        SpecifierSet(spec)
    except InvalidSpecifier as error:
        raise ValueError(
            "Invalid Python dependency version specifier: " + spec
        ) from error


def _validate_and_build_python_dep_entry(package, rule):
    _validate_python_spec(rule.get("spec"))
    check_on_import = rule.get("check_on_import", True)
    warn_if_missing = rule.get("warn_if_missing", True)
    if not isinstance(check_on_import, bool) or not isinstance(warn_if_missing, bool):
        raise ValueError(
            "check_on_import and warn_if_missing must be booleans: " + package
        )
    install_mode = rule.get("install", "none")
    if not isinstance(install_mode, str) or install_mode not in _PYTHON_INSTALL_MODES:
        raise ValueError(
            "install must be one of 'required', 'optional', or 'none': " + package
        )
    extra = rule.get("extra")
    if install_mode == "optional":
        if (
            not isinstance(extra, str)
            or not re.fullmatch(_PYTHON_EXTRA_PATTERN, extra)
            or extra == "all"
        ):
            raise ValueError(
                "optional install dependency requires a valid non-'all' "
                "extra name: " + package
            )
    elif extra is not None:
        raise ValueError(
            "extra is only allowed when install is 'optional': " + package
        )
    if (
        install_mode != "none"
        and package.replace("-", "_").lower() in _MANAGED_WHEEL_PACKAGES
    ):
        raise ValueError(
            "torch and torch_npu wheel requirements are pinned automatically: "
            + package
        )
    import_name = rule.get("import_name")
    if import_name is not None and (
        not isinstance(import_name, str) or not import_name.strip()
    ):
        raise ValueError("import_name must be a non-empty string: " + package)
    description = rule.get("description")
    if description is not None and not isinstance(description, str):
        raise ValueError("description must be a string: " + package)
    urls = rule.get("urls")
    if urls is not None:
        if not isinstance(urls, dict) or not urls:
            raise ValueError("urls must be a non-empty string mapping: " + package)
        for key, value in urls.items():
            if not isinstance(key, str) or not re.fullmatch(
                _PYTHON_URL_KEY_PATTERN, key
            ):
                raise ValueError(
                    "Invalid python_deps urls key {!r} for {}".format(key, package)
                )
            if (
                not isinstance(value, str)
                or not value.startswith(("https://", "http://"))
                or any(ch.isspace() for ch in value)
            ):
                raise ValueError(
                    "Invalid python_deps URL for {} ({}): {!r}".format(
                        package, key, value
                    )
                )
            placeholders = set(re.findall(r"\{([^{}]+)\}", value))
            unknown = placeholders - _PYTHON_URL_PLACEHOLDERS
            if unknown:
                raise ValueError(
                    "Unsupported URL placeholder(s) {} for {}".format(
                        ", ".join(sorted(unknown)), package
                    )
                )

    entry = {
        "spec": rule["spec"].strip(),
        "install": install_mode,
        "check_on_import": check_on_import,
        "warn_if_missing": warn_if_missing,
    }
    if extra is not None:
        entry["extra"] = extra
    if import_name is not None:
        entry["import_name"] = import_name.strip()
    if description:
        entry["description"] = description
    if urls is not None:
        entry["urls"] = dict(sorted(urls.items()))
    return entry


def resolve_python_dependencies(version, arch, source_root=PROJECT_ROOT):
    """Resolve pinned runtime Python dependencies for a CANN release and arch."""
    version = _normalize_cann_version(version)
    arch_name = _resolve_arch_name(arch)
    root = Path(source_root) / "third_party"
    config_path = root / "profiles" / ("cann-" + version) / _PYTHON_DEPS_FILENAME
    if not config_path.is_file():
        return {}
    if root.resolve() not in config_path.resolve().parents:
        raise ValueError("Python dependency configuration escapes third_party")
    config = read_json(config_path)
    if not isinstance(config, dict):
        raise ValueError("Python dependency profile must be a JSON object")
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported python_deps schema_version")
    dependencies = config.get("dependencies")
    if not isinstance(dependencies, dict):
        raise ValueError("python_deps dependencies must be a mapping")

    resolved = {}
    for package, raw_rule in sorted(dependencies.items()):
        if not isinstance(package, str) or not re.fullmatch(
            _PYTHON_PACKAGE_PATTERN, package
        ):
            raise ValueError("Invalid Python dependency package name: " + str(package))
        if not isinstance(raw_rule, dict):
            raise ValueError(
                "Python dependency entry must be a JSON object: " + package
            )
        arches = raw_rule.get("arch")
        if arches is not None:
            if (
                not isinstance(arches, list)
                or not arches
                or any(
                    not isinstance(item, str) or item not in _PYTHON_VALID_ARCHES
                    for item in arches
                )
            ):
                raise ValueError(
                    "Python dependency arch must be a non-empty list of arch22/arch35: "
                    + package
                )
            target_arches = list(dict.fromkeys(arches))
        else:
            target_arches = list(_PYTHON_VALID_ARCHES)

        by_arch = raw_rule.get("by_arch")
        if by_arch is not None:
            if not isinstance(by_arch, dict) or not by_arch:
                raise ValueError(
                    "by_arch must be a non-empty mapping of arch22/arch35 overrides: "
                    + package
                )
            for override_arch, override_rule in by_arch.items():
                if (
                    not isinstance(override_arch, str)
                    or override_arch not in _PYTHON_VALID_ARCHES
                ):
                    raise ValueError(
                        "Invalid by_arch key {!r} for {}".format(override_arch, package)
                    )
                if arches is not None and override_arch not in target_arches:
                    raise ValueError(
                        "by_arch key {!r} is not listed in arch for {}".format(
                            override_arch, package
                        )
                    )
                if not isinstance(override_rule, dict):
                    raise ValueError(
                        "by_arch override for {} ({}) must be a JSON object".format(
                            package, override_arch
                        )
                    )
                if _PYTHON_BY_ARCH_FORBIDDEN_KEYS & set(override_rule):
                    raise ValueError(
                        "by_arch override cannot contain 'arch' or 'by_arch': "
                        + package
                    )

        base_rule = {
            key: value
            for key, value in raw_rule.items()
            if key not in _PYTHON_BY_ARCH_FORBIDDEN_KEYS
        }
        for target_arch in target_arches:
            merged_rule = dict(base_rule)
            if by_arch is not None and target_arch in by_arch:
                merged_rule.update(by_arch[target_arch])
            entry = _validate_and_build_python_dep_entry(package, merged_rule)
            if target_arch == arch_name:
                resolved[package] = entry
    return resolved


def resolve_plan(
    version, arch, jobs=None, source_root=PROJECT_ROOT, *, third_party=None
):
    version = _normalize_cann_version(version)
    arch_name = _resolve_arch_name(arch)
    root = Path(source_root) / "third_party"
    profile = root / "profiles" / ("cann-" + version)
    configs = [
        path
        for path in sorted(profile.glob("*.json"))
        if path.name != _PYTHON_DEPS_FILENAME
    ]
    if third_party is not None:
        available = {path.stem for path in configs}
        missing = set(third_party) - available
        if missing:
            raise ValueError(
                "Third-party profiles not found for CANN {}, {}: {} (searched {})".format(
                    version, arch_name, ", ".join(sorted(missing)), profile
                )
            )
        configs = [path for path in configs if path.stem in third_party]
    if not configs:
        print(
            "[INFO] No third-party profiles for CANN {}, {}; "
            "skipping third-party builds (searched {}).".format(
                version, arch_name, profile
            ),
            file=sys.stderr,
            flush=True,
        )
        return []
    builds = []
    for config_path in configs:
        if root.resolve() not in config_path.resolve().parents:
            raise ValueError("Dependency configuration escapes third_party")
        config = read_json(config_path)
        # Profile documentation is not part of the build configuration or cache key.
        config.pop("_comment", None)
        # One upstream profile can require separate regular/experimental vendors.
        additional = config.pop("additional_builds", [])
        builds.append((config_path, config))
        builds.extend((config_path, dict(config, **build)) for build in additional)
    plan = []
    for config_path, config in builds:
        if not isinstance(config.get("has_aicpu", False), bool):
            raise ValueError("has_aicpu must be a boolean")
        if not re.fullmatch(r"[0-9a-f]{40}", config["commit"]):
            raise ValueError("Dependency commit must be a full SHA")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", config["name"]):
            raise ValueError("Invalid dependency identifier: name")
        ops_by_arch = config["ops"]
        if not isinstance(ops_by_arch, dict) or set(ops_by_arch) - {"arch22", "arch35"}:
            raise ValueError("Profile ops must be keyed by arch22 or arch35")
        if any(not isinstance(ops, (list, dict)) for ops in ops_by_arch.values()):
            raise ValueError("Each architecture's ops must be a list or mapping")
        config["ops"] = ops_by_arch.get(arch_name, [])
        if not config["ops"]:
            print(
                "[INFO] No operators for third-party {}, CANN {}, {}; "
                "skipping this library.".format(config_path.stem, version, arch_name),
                file=sys.stderr,
                flush=True,
            )
            continue
        builder = config.get("builder", config_path.stem)
        config["arch_version"] = str(arch)
        config = get_adapter(builder).configure(config, jobs)
        plan.append(
            dict(config, builder=builder, cann_version=version, arch_version=str(arch))
        )
    names = [item["name"] for item in plan]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate dependency names")
    return plan


def extract_python(wheel, original, destination):
    """Extract only the selected import package, never wheel installation hooks."""
    count = 0
    with zipfile.ZipFile(wheel) as archive:
        for item in archive.infolist():
            path = PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe wheel member: " + item.filename)
            if not path.parts or path.parts[0] != original or item.is_dir():
                continue
            target = destination.joinpath(*path.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(item))
            count += 1
    if not count:
        raise RuntimeError("Python package missing from upstream wheel: " + original)


def build_fingerprint(item):
    """Include the resolved recipe, builder code and relevant build environment."""
    sdk = Path(os.environ.get("ASCEND_HOME_PATH", "/nonexistent"))
    versions = {}
    for name in ("torch", "torch_npu", "setuptools", "wheel"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    commands = {}
    for command in ("cmake", os.environ.get("CXX", "c++")):
        try:
            commands[command] = subprocess.check_output(
                [command, "--version"], text=True, stderr=subprocess.STDOUT
            )
        except (OSError, subprocess.CalledProcessError):
            commands[command] = None
    scripts = [
        Path(__file__),
        Path(get_adapter(item["builder"]).__file__),
        Path(__file__).with_name("cann.py"),
    ]
    details = {
        "schema": 1,
        "config": item,
        "python": sys.version,
        "machine": platform.machine(),
        "system": platform.platform(),
        "packages": versions,
        "tools": commands,
        "environment": {
            key: os.environ.get(key)
            for key in (
                "ASCEND_HOME_PATH",
                "PATH",
                "LD_LIBRARY_PATH",
                "CC",
                "CXX",
                "CFLAGS",
                "CXXFLAGS",
                "LDFLAGS",
                "CMAKE_PREFIX_PATH",
            )
        },
        "sdk": {
            str(path): path.read_text()
            for path in (sdk / "version.cfg", sdk / "compiler/version.info")
            if path.is_file()
        },
        "scripts": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in scripts
        },
    }
    digest = hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest()
    return digest, details


def _artifact_hashes(result, root):
    """Check all delivered files, including missing/added files and symlink targets."""
    hashes = {}
    for key in ("vendor", "wheel", "license"):
        if key == "wheel" and not result["config"].get("python_bindings", True):
            continue
        path = result[key]
        if not path.exists():
            raise ValueError("Missing cached artifact: " + str(path))
        paths = list(path.rglob("*")) if path.is_dir() else [path]
        for entry in paths:
            if root.resolve() not in entry.resolve().parents:
                raise ValueError("Cached artifact escapes build directory")
            if entry.is_file():
                with entry.open("rb") as stream:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                hashes[entry.relative_to(root).as_posix()] = digest.hexdigest()
            elif entry.is_symlink():
                raise ValueError("Invalid cached symlink")
    if not hashes:
        raise ValueError("Empty cached artifacts")
    return hashes


def _load_cached(path, root, item, fingerprint):
    try:
        record = read_json(path)
        if record["fingerprint"] != fingerprint:
            return None
        result = dict(config=item)
        for key in ("vendor", "license") + (
            ("wheel",) if item.get("python_bindings", True) else ()
        ):
            relative = PurePosixPath(record["artifacts"][key])
            if relative.is_absolute() or ".." in relative.parts:
                return None
            result[key] = root / relative
        if _artifact_hashes(result, root) != record["hashes"]:
            return None
        get_adapter(item["builder"]).inspect_vendor(result["vendor"], item)
        return result
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None


def build_dependencies(plan, source_root=PROJECT_ROOT, bin_deps=()):
    """Reuse verified builds; publish a cache record only after full success.

    bin_deps names the third-party modules allowed to use published binaries:
    an iterable of profile names, or True for every supported module. Other
    modules always build from source.
    """
    if plan and platform.system() != "Linux":
        raise RuntimeError("Third-party CANN compilation requires Linux")
    if not plan:
        return []
    import fcntl

    binary_modules = None if bin_deps is True else set(bin_deps or ())
    results = []
    root = Path(source_root) / "build/third_party"
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    for item in plan:
        fingerprint, details = build_fingerprint(item)
        record_path = cache / (fingerprint + ".json")
        # Serialize builders of the same recipe across setup processes.
        with (cache / (fingerprint + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = None
            fingerprint_gen_flag = False

            # bin deps mode, for local building
            if item["builder"] in _BINARY_BUILDERS and (
                binary_modules is None or item["name"] in binary_modules
            ):
                print(
                    "Third-party binary built ahead used: " + item["name"], flush=True
                )
                result = _load_remote(item, root, source_root)

            if result is None:
                result = _load_cached(record_path, root, item, fingerprint)
                if result is not None:
                    print("Third-party cache hit: " + item["name"], flush=True)
                else:
                    print("Third-party cache miss: " + item["name"], flush=True)
                    result = _build_dependency(item, root)
                    fingerprint_gen_flag = True

            if fingerprint_gen_flag:
                record = {
                    "fingerprint": fingerprint,
                    "inputs": details,
                    "artifacts": {
                        key: result[key].relative_to(root).as_posix()
                        for key in ("vendor", "wheel", "license")
                        if key != "wheel" or item.get("python_bindings", True)
                    },
                    "hashes": _artifact_hashes(result, root),
                }
                temporary = record_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(record, indent=2) + "\n")
                temporary.replace(record_path)
            results.append(result)
    return results


def _build_dependency(item, root):
    directory = Path(tempfile.mkdtemp(prefix=item["name"] + "-", dir=root))
    source = directory / "source"
    run(
        ["git", "clone", "--no-checkout", item["repository"], source],
        directory / "clone.log",
    )
    run(
        ["git", "checkout", "--detach", item["commit"]],
        directory / "checkout.log",
        cwd=source,
    )
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    ).strip()
    if head != item["commit"]:
        raise RuntimeError("Checked out unexpected dependency commit")
    run(
        ["git", "submodule", "update", "--init", "--recursive"],
        directory / "submodules.log",
        cwd=source,
    )
    return get_adapter(item["builder"]).build(item, source, directory)


def _extract_binary(archive, destination, stem):
    """Safely unpack a binary archive under <stem>/ directly into destination."""
    resolved_root = destination.resolve()
    for info in archive.infolist():
        member = PurePosixPath(info.filename)
        if (
            member.is_absolute()
            or ".." in member.parts
            or not member.parts
            or member.parts[0] != stem
        ):
            raise ValueError("Unexpected binary archive member: " + info.filename)
        # Drop the archive's top-level <stem>/ directory from the layout.
        parts = member.parts[1:]
        if not parts:
            if info.is_dir():
                continue
            raise ValueError("Unexpected binary archive member: " + info.filename)
        target = destination.joinpath(*parts)
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        data = archive.read(info)
        if stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK:
            link = data.decode("utf-8")
            link_target = (target.parent / link).resolve()
            if (
                resolved_root != link_target
                and resolved_root not in link_target.parents
            ):
                raise ValueError("External binary archive symlink: " + info.filename)
            if target.is_symlink() or target.exists():
                target.unlink()
            os.symlink(link, target)
        else:
            target.write_bytes(data)


def _load_remote(item, root, source_root=PROJECT_ROOT):
    """Try a local or published binary archive; return None for source builds."""
    directory = Path(root) / (item["name"] + "-bin_deps")
    if directory.is_symlink() or directory.is_file():
        directory.unlink()
    elif directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    try:
        hardware = architecture(item["arch_version"], source_root)["provider"]
        stem = artifact_stem(item, hardware)
        # A same-named archive already staged in build/third_party needs no download.
        local_archive = Path(root) / (stem + ".zip")
        downloaded = None
        if local_archive.is_file() and local_archive.stat().st_size:
            print("Third-party binary local archive: " + str(local_archive), flush=True)
            archive_path = local_archive
        else:
            url = _BINARY_ROOT + stem + ".zip"
            downloaded = directory / (stem + ".zip")
            print("Third-party binary download: " + url, flush=True)
            request = urllib.request.Request(
                url, headers={"User-Agent": "sgl-kernel-npu"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                with downloaded.open("wb") as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
            archive_path = downloaded
        with zipfile.ZipFile(archive_path) as archive:
            _extract_binary(archive, directory, stem)
        base = directory
        vendors = base / "vendors"
        if not vendors.is_dir():
            raise RuntimeError("Binary archive is missing vendors/")
        # The installed directory name is assigned by CANN, not by vendor_name.
        installed = [path for path in vendors.iterdir() if path.is_dir()]
        if len(installed) != 1 or installed[0].is_symlink():
            raise RuntimeError(
                "Binary archive must contain exactly one vendor directory"
            )
        vendor = installed[0]
        license_path = base / "LICENSE"
        if not license_path.is_file() or not license_path.stat().st_size:
            raise RuntimeError("Binary archive is missing LICENSE")
        wheel = None
        if item.get("python_bindings", True):
            # Archives store the wheel flat; tolerate nested source-like layouts.
            wheels = sorted(base.glob("*.whl"))
            if not wheels:
                wheels = sorted(path for path in base.rglob("*.whl") if path.is_file())
            if len(wheels) != 1:
                raise RuntimeError(
                    "Binary archive must contain exactly one Python wheel"
                )
            wheel = wheels[0]
        get_adapter(item["builder"]).inspect_vendor(vendor, item)
        if downloaded is not None:
            # Publish the verified download as this build's local archive.
            os.replace(downloaded, local_archive)
        print("Third-party binary ready: " + item["name"], flush=True)
        return dict(
            config=item,
            vendor=vendor,
            wheel=wheel,
            license=license_path,
            binary=True,
        )
    except Exception as error:
        shutil.rmtree(directory, ignore_errors=True)
        print(
            "Third-party binary unavailable ({}): {}; falling back to source build".format(
                item["name"], error
            ),
            flush=True,
        )
        return None


def stage_dependencies(results, package):
    manifests = []
    for result in results:
        adapter = get_adapter(result["config"]["builder"])
        manifests.append(adapter.stage(result, package))
    if manifests:
        (package / "_third_party/__init__.py").write_text(
            '"""Bundled third-party Python bindings."""\n'
        )
    return manifests
