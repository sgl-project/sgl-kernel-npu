#!/usr/bin/env python3
"""Rewrite a profile entry's `ops` field with its `ops_pr` selection.

The CANN release is detected from the active SDK (or supplied with
--cann-version), which locks the script to
third_party/profiles/cann-<VERSION>. Targets are addressed by the `name` field
of the JSON profiles in that directory. A JSON file's top-level entry and each
entry under `additional_builds` are independent targets with the same shape:

    python3 scripts/apply_ops_pr.py sgl_ops_transformer sgl_ops_transformer_dsv4

Each matched entry that defines its own `ops_pr` mapping keyed like `ops` (for
example arch22/arch35) has its `ops` mapping replaced in place; `ops_pr` itself
is kept so the script can be rerun safely. Matched entries without `ops_pr` are
left unchanged and reported as skipped, so callers can pass every profile name
that should be optimized.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python/sgl_kernel_npu"))

from build_tools.third_party import _normalize_cann_version, detect_cann_version


def entry_name(entry):
    name = entry.get("name") if isinstance(entry, dict) else None
    return name if isinstance(name, str) and name.strip() else None


def collect_targets(profile_dir):
    """Index every top-level and additional_builds name to (path, build index)."""
    profiles = {}
    index = {}
    for path in sorted(profile_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        profiles[path] = data
        entries = [(entry_name(data), path, None)]
        additional = data.get("additional_builds")
        if isinstance(additional, list):
            for position, build in enumerate(additional):
                entries.append((entry_name(build), path, position))
        for name, target_path, position in entries:
            if name is not None:
                index.setdefault(name, []).append((target_path, position))
    return profiles, index


def target_entry(profiles, target):
    path, position = target
    data = profiles[path]
    if position is None:
        return data
    return data["additional_builds"][position]


def validate_ops_pr(entry, where):
    ops_pr = entry.get("ops_pr")
    if not isinstance(ops_pr, dict) or not ops_pr:
        raise ValueError(
            "{}: `ops_pr` must be a non-empty mapping keyed like `ops`".format(where)
        )
    for arch, ops in ops_pr.items():
        if not isinstance(ops, list) or any(not isinstance(op, str) for op in ops):
            raise ValueError(
                "{}: `ops_pr.{}` must be a list of operator names".format(where, arch)
            )
    return ops_pr


def describe_target(path, position):
    if position is None:
        return path.name
    return "{} additional_builds[{}]".format(path.name, position)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Detect the active CANN version, lock third_party/profiles/cann-<VERSION>, "
            "and replace each selected profile entry's `ops` with its own `ops_pr` "
            "contents. Targets are JSON `name` values, including additional_builds names."
        )
    )
    parser.add_argument(
        "--cann-version",
        help="override SDK detection and select profiles/cann-<VERSION>",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the would-be change without writing the profiles",
    )
    parser.add_argument(
        "profiles",
        nargs="+",
        metavar="NAME",
        help=(
            "profile entry name (top-level `name` or an additional_builds `name`, "
            "e.g. sgl_ops_transformer)"
        ),
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        version = (
            _normalize_cann_version(args.cann_version)
            if args.cann_version is not None
            else detect_cann_version()
        )
    except (RuntimeError, ValueError) as error:
        print("FAIL: " + str(error), file=sys.stderr)
        return 1

    profile_dir = REPO / "third_party" / "profiles" / ("cann-" + version)
    if not profile_dir.is_dir():
        available = ", ".join(
            sorted(
                path.name for path in (REPO / "third_party" / "profiles").glob("cann-*")
            )
        )
        print(
            "FAIL: CANN {} has no profile directory {} (available: {})".format(
                version, profile_dir, available or "none"
            ),
            file=sys.stderr,
        )
        return 1

    try:
        # Resolve and validate every target before touching any file.
        profiles, index = collect_targets(profile_dir)
        updates = []
        skipped = []
        selected = []
        seen = set()
        for name in args.profiles:
            candidates = index.get(name, [])
            if not candidates:
                available = ", ".join(sorted(index))
                raise ValueError(
                    "Profile name not found in {}: {} (available: {})".format(
                        profile_dir, name, available or "none"
                    )
                )
            if len(candidates) > 1:
                locations = ", ".join(
                    describe_target(path, position) for path, position in candidates
                )
                raise ValueError(
                    "Profile name is ambiguous in {}: {} ({})".format(
                        profile_dir, name, locations
                    )
                )
            target = candidates[0]
            if target in seen:
                continue
            seen.add(target)
            path, position = target
            entry = target_entry(profiles, target)
            selected.append((name, entry))
            where = "{}: profile '{}'".format(describe_target(path, position), name)
            if entry.get("ops_pr") is None:
                skipped.append((name, path, position))
                continue
            ops_pr = validate_ops_pr(entry, where)
            updates.append(
                (
                    name,
                    path,
                    position,
                    entry,
                    copy.deepcopy(entry.get("ops", {})),
                    copy.deepcopy(ops_pr),
                )
            )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print("FAIL: " + str(error), file=sys.stderr)
        return 1

    print("CANN version: {} -> {}".format(version, profile_dir), flush=True)
    for name, path, position in skipped:
        print(
            "Skipped {} in {}: no ops_pr configured".format(
                name, describe_target(path, position)
            )
        )
    touched = []
    for name, path, position, entry, previous, ops_pr in updates:
        entry["ops"] = ops_pr
        if path not in touched:
            touched.append(path)
        action = "Would update" if args.dry_run else "Updated"
        print(
            "{} {} in {}: ops {} -> {}".format(
                action,
                name,
                describe_target(path, position),
                json.dumps(previous, ensure_ascii=False, sort_keys=True),
                json.dumps(entry["ops"], ensure_ascii=False, sort_keys=True),
            )
        )
    if not args.dry_run:
        for path in touched:
            path.write_text(
                json.dumps(profiles[path], indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    for name, entry in selected:
        ops = entry.get("ops")
        if not isinstance(ops, dict):
            continue
        for arch, selected_ops in ops.items():
            print(
                "{}.ops.{} = {}".format(
                    name, arch, json.dumps(selected_ops, ensure_ascii=False)
                )
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
