"""Build selected third-party units from source and package them for publication.

The archive name and layout come from ``build_tools.third_party_package``, the
same module ``setup.py`` uses after a source build, so a published archive is
byte-for-byte the kind of archive a build consumes as a prebuilt dependency:

    <name>-<commit>_cann-<X.Y.Z>_<provider>_<machine>.zip

Run it inside the CANN build environment, for example:

    python3 scripts/third_party_publish.py --cann-version 9.2.0 \
        --arch-version 2201 --jobs 32 --unit sgl_ops_transformer

Archives are written to ``build/third_party`` by default, where later local
builds reuse them as prebuilt dependencies without downloading.
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Only the command line adjusts sys.path. Importing this module must not put
# the in-tree sgl_kernel_npu package ahead of the installed wheel, which a
# pytest session loads through the NPU conftest.
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "python/sgl_kernel_npu"))

from build_tools import third_party as tp  # noqa: E402
from build_tools.cann import architecture  # noqa: E402
from build_tools.third_party_package import (  # noqa: E402
    artifact_stem,
    package_dependencies,
)


def verify(archive, item):
    """Check the layout a prebuilt-dependency consumer requires before upload."""
    stem = artifact_stem(item, architecture(item["arch_version"])["provider"])
    if archive.name != stem + ".zip":
        raise RuntimeError(f"Unexpected archive name: {archive.name}")
    with zipfile.ZipFile(archive) as contents:
        damaged = contents.testzip()
        if damaged:
            raise RuntimeError(f"Corrupt archive member: {damaged}")
        names = [info.filename for info in contents.infolist()]
    if not names or not all(name.startswith(stem + "/") for name in names):
        raise RuntimeError(f"Archive members must live under {stem}/")
    vendors = {
        name.split("/")[2]
        for name in names
        if name.startswith(stem + "/vendors/") and len(name.split("/")) > 3
    }
    if len(vendors) != 1:
        raise RuntimeError("Archive must contain exactly one vendor directory")
    if stem + "/LICENSE" not in names:
        raise RuntimeError("Archive is missing LICENSE")
    wheels = [name for name in names if name.endswith(".whl")]
    expected = 1 if item.get("python_bindings", True) else 0
    if len(wheels) != expected:
        raise RuntimeError(f"Archive must contain {expected} Python wheel(s)")
    print(f"Verified third-party archive: {archive.name}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cann-version", required=True)
    parser.add_argument("--arch-version", required=True)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--unit", action="append", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "build/third_party",
        help="directory receiving the packaged archives",
    )
    args = parser.parse_args(argv)

    installed = tp.detect_cann_version()
    if installed != args.cann_version:
        raise SystemExit(
            f"CANN {args.cann_version} requested but {installed} installed"
        )
    plan = tp.resolve_plan(installed, args.arch_version, args.jobs)
    names = list(dict.fromkeys(args.unit))
    selected = [item for item in plan if item["name"] in names]
    missing = sorted(set(names) - {item["name"] for item in selected})
    if missing:
        raise SystemExit("Units not in this build plan: " + ", ".join(missing))

    # Never publish a download: OBS --bin_deps is off, so each unit is compiled
    # here or reused from a verified record in build/third_party that the cache
    # steps restored or an earlier step of this job wrote.
    results = tp.build_dependencies(selected)
    hardware = architecture(args.arch_version)["provider"]
    archives = package_dependencies(results, hardware, args.output)
    for result, archive in zip(results, archives):
        verify(archive, result["config"])
    print(json.dumps({"archives": [str(path) for path in archives]}))


if __name__ == "__main__":
    main()
