"""Choose Release targets from a push, without importing either revision's builders."""

import io
import json
import os
import re
import subprocess
import sys
from functools import cache
from itertools import product
from zipfile import ZipFile

from third_party_activation import api, latest_artifacts
from third_party_cache_workflow import output

SHARED = {
    "python/sgl_kernel_npu/build_tools/cann.py",
    "python/sgl_kernel_npu/build_tools/third_party.py",
    "scripts/third_party_ci_cache.py",
    ".github/scripts/third_party_cache_workflow.py",
    ".github/workflows/build_and_release.yml",
    ".github/workflows/third-party-refresh-target.yml",
    "scripts/npu_ci_install_dependency.sh",
    ".github/scripts/release_kernel.sh",
}
# Archive names carry only the unit commit, so a change to the code that
# decides their content has to republish every archive under the same name.
# Only files that reach the archive belong here: the CI cache plumbing and the
# Release matrix in SHARED do not, and must not trigger a full republication.
PUBLISH_SHARED = {
    "python/sgl_kernel_npu/build_tools/cann.py",
    "python/sgl_kernel_npu/build_tools/third_party.py",
    "python/sgl_kernel_npu/build_tools/third_party_package.py",
    "scripts/third_party_publish.py",
    "scripts/npu_ci_install_dependency.sh",
    ".github/scripts/release_kernel.sh",
    ".github/workflows/third-party-refresh-target.yml",
}


def git(*args):
    return subprocess.check_output(["git", *args])


def changed_paths(before, after):
    return set(
        map(
            os.fsdecode,
            git(
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--name-only",
                "-z",
                before,
                after,
                "--",
            ).split(b"\0"),
        )
    )


def profiles(ref):
    # Compare effective per-architecture inputs, including deleted units and
    # additional_builds. Only the actual container can decide exact cache hits.
    inputs = {}
    paths = git("ls-tree", "-rz", "--name-only", ref, "--", "third_party/profiles")
    for raw in paths.split(b"\0"):
        path = os.fsdecode(raw)
        match = re.fullmatch(
            r"third_party/profiles/cann-(\d+\.\d+\.\d+)/([^/]+)\.json", path
        )
        if not match:
            continue
        sdk, stem = match.groups()
        if stem == "python_deps":
            continue
        base = json.loads(git("cat-file", "blob", f"{ref}:{path}"))
        base.pop("_comment", None)
        overrides = base.pop("additional_builds", [])
        for extra in [{}, *overrides]:
            unit = {**base, **extra}
            unit.pop("_comment", None)
            for board, arch in (("a3", "arch22"), ("950", "arch35")):
                ops = unit["ops"].get(arch)
                if ops:
                    # Recipes uses insertion order to build its kernel list.
                    entry = (
                        unit.get("builder", stem),
                        json.dumps({**unit, "ops": ops}),
                    )
                    inputs.setdefault((sdk, board), []).append(entry)
    return inputs


def affected(names, before, after):
    if not names or not before or before == "0" * 40:
        return names
    if not all(re.fullmatch("[0-9a-f]{40}", ref) for ref in (before, after)):
        raise ValueError("Expected two Git commit IDs")
    try:
        git("cat-file", "-e", before + "^{commit}")
    except subprocess.CalledProcessError:
        print("::warning::Previous revision unavailable. Checking all enabled targets.")
        return names
    changed = changed_paths(before, after)
    if SHARED & changed:
        return names
    selected = set()
    if any(path.startswith("third_party/") for path in changed):
        old, new = profiles(before), profiles(after)
        for name in names:
            target = tuple(name.split("-")[:2])
            units = new.get(target, [])
            if old.get(target, []) != units or any(
                f"third_party/{builder}/build.py" in changed for builder, _ in units
            ):
                selected.add(name)
    return sorted(selected)


def targets(matrix):
    versions = {
        entry["cann_version"]: entry["image_version"]
        for entry in matrix["include"]
        if "image_version" in entry
    }
    return {
        f"{sdk}-{board}-{host}": dict(
            target=f"{sdk}-{board}-{host}",
            cann=sdk,
            device=board,
            host=host,
            image_version=versions[sdk],
        )
        for sdk, board, host in product(
            matrix["cann_version"], matrix["npu_hardware"], matrix["arch"]
        )
    }


@cache
def available_bundles():
    """List only this cache family on main, once per planning job."""
    prefix = "sgl-ci-tp-bundle-v3-"
    keys = set()
    page = 1
    while True:
        entries = api(
            f"actions/caches?ref=refs/heads/main&key={prefix}&per_page=100&page={page}"
        )["actions_caches"]
        keys.update(entry["key"].removeprefix(prefix) for entry in entries)
        if len(entries) < 100:
            return keys
        page += 1


def needs_repair(name):
    previous = latest_artifacts(name)
    if not previous:
        return True
    # The old combined artifact is deliberately not downloaded here. It may
    # contain gigabytes of bundles, while planning only needs to know that a
    # split manifest/bundles pair must be published once.
    _, artifact_id, bundles_artifact_id, legacy = previous
    if legacy or not bundles_artifact_id:
        return True
    # Read only the new small manifest artifact. The bundles artifact is
    # checked by its presence here and downloaded only by a consumer that
    # actually needs the binaries.
    archive = api(f"actions/artifacts/{artifact_id}/zip", binary=True)
    with ZipFile(io.BytesIO(archive)) as zf:
        keys = json.loads(zf.read("artifacts.json")).get("bundle_keys")
    return not keys or not available_bundles().issuperset(keys)


def full_republish_reason(before, after):
    """Why every unit has to be republished, or None for an ordinary change.

    Only these cases may disable affected-unit filtering: a missing history
    cannot be diffed, and changed packaging or build toolchain code invalidates
    archives that keep their name. An ordinary profile change keeps the
    filtering even when it happens to select every target."""
    if not before or before == "0" * 40:
        return "the previous revision is unknown"
    try:
        changed = changed_paths(before, after)
    except subprocess.CalledProcessError:
        return "the previous revision is unavailable"
    hit = PUBLISH_SHARED & changed
    if hit:
        return "the build or packaging toolchain changed: " + ", ".join(sorted(hit))
    return None


def publication(before, after, available, selected, wanted="", reason=None):
    """Units to publish per target: the units that `profiles()` shows as added
    or changed since `before`, plus every unit of a builder whose `build.py`
    changed. A `reason` from full_republish_reason publishes every unit of
    every target instead. `wanted` keeps only the named builders or units,
    comma-separated: a builder name (the profile file name unless the profile
    sets `builder`) selects every unit it builds, and a unit name selects
    that unit alone."""
    new = profiles(after)
    old, changed = {}, ()
    if not reason:
        old, changed = profiles(before), changed_paths(before, after)
    wanted = {name.strip() for name in wanted.split(",") if name.strip()}
    known = set()
    for entries in new.values():
        for builder, unit in entries:
            known.add(builder)
            known.add(json.loads(unit)["name"])
    unknown = wanted - known
    if unknown:
        raise ValueError(
            "Unknown builders or units: "
            + ", ".join(sorted(unknown))
            + "; available: "
            + ", ".join(sorted(known))
        )
    plan = {}
    for name in available if reason else selected:
        sdk, board, _ = name.split("-")
        previous = old.get((sdk, board), ())
        names = []
        for builder, unit in new.get((sdk, board), ()):
            unit_name = json.loads(unit)["name"]
            if (not wanted or builder in wanted or unit_name in wanted) and (
                (builder, unit) not in previous
                or f"third_party/{builder}/build.py" in changed
            ):
                names.append(unit_name)
        if names:
            plan[name] = ",".join(sorted(names))
    return plan


def main():
    available = targets(json.load(sys.stdin))
    names = sorted(available)
    before, after = os.getenv("EVENT_BEFORE"), os.getenv("EVENT_AFTER", "")
    cache = os.getenv("CACHE_ENABLED") == "true"
    selected = affected(names, before, after)
    reason = full_republish_reason(before, after)
    if reason:
        print(f"::notice::Republishing every third-party unit because {reason}.")
    publish = publication(
        before,
        after,
        available,
        selected,
        os.getenv("PUBLISH_PROFILES", ""),
        reason,
    )
    rows = []
    for name in names:
        # Bootstrap on the first main push after opting in, even if the change
        # is unrelated, and repair evicted bundles. Healthy targets stay idle.
        refresh = cache and (name in selected or needs_repair(name))
        units = publish.get(name, "")
        if refresh or units:
            rows.append({**available[name], "refresh": refresh, "publish_units": units})
    output("matrix", json.dumps({"include": rows}))
    output("has_targets", "true" if rows else "false")
    output(
        "has_publish", "true" if any(row["publish_units"] for row in rows) else "false"
    )


if __name__ == "__main__":
    main()
