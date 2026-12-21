"""Choose configured targets from a push, without importing either revision's builders."""

import json
import os
import re
import subprocess

from third_party_cache_workflow import output, site_config, target_config

SHARED = {
    "python/sgl_kernel_npu/build_tools/cann.py",
    "python/sgl_kernel_npu/build_tools/third_party.py",
    "scripts/third_party_ci_cache.py",
    ".github/scripts/third_party_cache_workflow.py",
}
RELEASE_SHELL = ".github/scripts/release_kernel.sh"


def git(*args):
    return subprocess.check_output(["git", *args])


def profiles(ref):
    # Compare effective per-architecture inputs, including deleted units and
    # additional_builds. Only the actual container can decide exact cache hits.
    inputs = {}
    paths = git("ls-tree", "-rz", "--name-only", ref, "--", "third_party/profiles")
    for raw in paths.split(b"\0"):
        path = os.fsdecode(raw)
        match = re.fullmatch(
            r"third_party/profiles/cann-(9\.[23]\.0)/([^/]+)\.json", path
        )
        if not match:
            continue
        sdk, stem = match.groups()
        base = json.loads(git("cat-file", "blob", f"{ref}:{path}"))
        base.pop("_comment", None)
        overrides = base.pop("additional_builds", [])
        for extra in [{}, *overrides]:
            unit = {**base, **extra}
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
    raw = git(
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--name-only",
        "-z",
        before,
        after,
        "--",
    )
    changed = set(map(os.fsdecode, raw.split(b"\0")))
    if SHARED & changed:
        return names
    selected = {n for n in names if RELEASE_SHELL in changed and n.count("-") == 2}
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


def main():
    names = []
    for name, config in site_config().items():
        if not isinstance(config, dict) or config.get("auto_refresh") is not True:
            continue
        if not re.fullmatch(
            r"9\.2\.0-(a3|950)|9\.[23]\.0-(a3|950)-(x86_64|aarch64)", name
        ):
            continue
        try:
            target_config(config)
        except ValueError as exc:
            print(f"::warning::Skipping {name}: {exc}")
            continue
        names.append(name)
    selected = affected(
        sorted(names), os.getenv("EVENT_BEFORE"), os.getenv("EVENT_AFTER", "")
    )
    if selected and not isinstance(
        json.loads(os.getenv("ACTIVE_LOCKS") or "null"), dict
    ):
        raise ValueError(
            "Initialize KERNEL_THIRD_PARTY_ACTIVE_LOCKS to {} before enabling refresh"
        )
    output("matrix", json.dumps({"include": [{"target": n} for n in selected]}))
    output("has_targets", "true" if selected else "false")


if __name__ == "__main__":
    main()
