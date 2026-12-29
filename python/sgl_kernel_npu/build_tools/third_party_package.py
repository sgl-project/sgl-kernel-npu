"""Package third-party operator artifacts for remote artifact caches.

The archive name is deterministic so a remote cache can address it directly:

    <module>-<commit>_cann-<X.Y.Z>_<provider>_<machine>.zip

Inside the archive every member lives under the same stem directory, matching
the payload a cache consumer needs to stage:

    <stem>/vendors/...   (copied from <build>/installed/vendors)
    <stem>/LICENSE
    <stem>/*.whl         (the builder's wheel, stored flat regardless of its
                          source dist directory: ops_transformer uses
                          <source>/torch_extension/dist while cann_recipes_infer
                          uses <source>/ops/ascendc/torch_ops_extension/dist)
"""

import os
import platform
import tempfile
import zipfile
from pathlib import Path

_MACHINE_ALIASES = {"amd64": "x86_64", "arm64": "aarch64"}


def artifact_stem(item, hardware, machine=None):
    """Return the canonical archive stem for one built dependency."""
    machine = (machine or platform.machine()).lower()
    arch = _MACHINE_ALIASES.get(machine, machine)
    return "{}-{}_{}_{}_{}".format(
        item["name"],
        item["commit"],
        "cann-" + item["cann_version"],
        hardware,
        arch,
    )


def _add_tree(archive, directory, arcroot):
    """Add a directory tree, storing valid internal symlinks as regular files."""
    resolved_root = directory.resolve()
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            target = path.resolve(strict=True)
            if resolved_root not in target.parents or target.is_dir():
                raise RuntimeError("Unsupported artifact symlink: " + str(path))
            arcname = arcroot + "/" + path.relative_to(directory).as_posix()
            archive.write(target, arcname)
        elif path.is_file():
            arcname = arcroot + "/" + path.relative_to(directory).as_posix()
            archive.write(path, arcname)


def package_dependency(result, hardware, output_dir):
    """Create the canonical archive for one completed dependency build."""
    item = result["config"]
    stem = artifact_stem(item, hardware)
    vendor = Path(result["vendor"])
    vendors = vendor.parent
    if vendors.name != "vendors" or not vendors.is_dir():
        raise RuntimeError("Unexpected third-party vendor layout: " + str(vendor))
    license_path = Path(result["license"])
    if not license_path.is_file():
        raise RuntimeError("Missing third-party license: " + str(license_path))
    wheels = []
    if result.get("wheel") is not None:
        wheels = sorted(Path(result["wheel"]).parent.glob("*.whl"))
        if not wheels:
            raise RuntimeError("Missing third-party Python wheel")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / (stem + ".zip")
    descriptor, temporary = tempfile.mkstemp(
        prefix=stem + ".", suffix=".tmp.zip", dir=output_dir
    )
    os.close(descriptor)
    try:
        with zipfile.ZipFile(
            temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            _add_tree(archive, vendors, stem + "/vendors")
            archive.write(license_path, stem + "/" + license_path.name)
            for wheel in wheels:
                archive.write(wheel, stem + "/" + wheel.name)
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return destination


def package_dependencies(results, hardware, output_dir):
    """Package every third-party build result; return the created archives."""
    archives = []
    for result in results:
        archive = package_dependency(result, hardware, output_dir)
        print("Third-party package: " + str(archive), flush=True)
        archives.append(archive)
    return archives
