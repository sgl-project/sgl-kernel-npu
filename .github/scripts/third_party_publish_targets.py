"""Choose the third-party units to rebuild and publish after a push to main.

A published archive is named after its unit, commit, CANN release, provider and
machine, so it only goes stale when the effective profile of that unit changes:
a new commit, different operators, commands or a new ``additional_builds`` entry.
Comments are ignored. Every Release target that builds the affected unit then
rebuilds it from source and uploads the archive under the same deterministic
name that prebuilt-dependency downloads are addressed by.

A ``pull_request`` run is a dry run: it builds what the pull request would
publish once merged, or every unit when it changes no profile, and the upload
job is skipped by the workflow.
"""

import json
import os
import re
import subprocess
import sys

from third_party_cache_workflow import output
from third_party_refresh_targets import git, targets

ARCH = {"a3": "arch22", "950": "arch35"}
PROFILE = r"third_party/profiles/cann-(\d+\.\d+\.\d+)/([^/]+)\.json"


def units(ref):
    """Map (CANN release, profile, unit name) to the effective unit configuration."""
    found = {}
    paths = git("ls-tree", "-rz", "--name-only", ref, "--", "third_party/profiles")
    for raw in paths.split(b"\0"):
        path = os.fsdecode(raw)
        match = re.fullmatch(PROFILE, path)
        if not match:
            continue
        sdk, profile = match.groups()
        base = json.loads(git("cat-file", "blob", f"{ref}:{path}"))
        base.pop("_comment", None)
        overrides = base.pop("additional_builds", [])
        for extra in [{}, *overrides]:
            unit = {**base, **extra}
            unit.pop("_comment", None)
            found[(sdk, profile, unit["name"])] = unit
    return found


def changed(before, after):
    """Return the units added or edited between two revisions."""
    old = units(before)
    return {key: unit for key, unit in units(after).items() if old.get(key) != unit}


def selected(before, after):
    """Decide which units a push must publish; a missing history publishes all."""
    if not before or before == "0" * 40:
        print("No previous revision. Publishing every unit.")
        return units(after)
    if not all(re.fullmatch("[0-9a-f]{40}", ref) for ref in (before, after)):
        raise ValueError("Expected two Git commit IDs")
    try:
        git("cat-file", "-e", before + "^{commit}")
    except subprocess.CalledProcessError:
        print("::warning::Previous revision unavailable. Publishing every unit.")
        return units(after)
    return changed(before, after)


def plan(available, chosen):
    """Expand the chosen units into the Release targets that build them."""
    rows = []
    for name, row in sorted(available.items()):
        pending = sorted(
            unit
            for (sdk, _, unit), config in chosen.items()
            if sdk == row["cann"] and config["ops"].get(ARCH[row["device"]])
        )
        if pending:
            rows.append(dict(row, units=",".join(pending)))
    return rows


def main():
    available = targets(json.load(sys.stdin))
    after = os.getenv("EVENT_AFTER", "")
    if os.getenv("EVENT_NAME") == "workflow_dispatch":
        wanted = {name.strip() for name in os.getenv("PUBLISH_PROFILES", "").split(",")}
        wanted.discard("")
        chosen = {
            key: unit
            for key, unit in units(after).items()
            if not wanted or key[1] in wanted
        }
        if wanted and not chosen:
            print("::warning::No profile matches " + ", ".join(sorted(wanted)))
    elif os.getenv("EVENT_NAME") == "pull_request":
        chosen = selected(os.getenv("EVENT_BEFORE"), after)
        if not chosen:
            print("No profile changed in this pull request. Building every unit.")
            chosen = units(after)
    else:
        chosen = selected(os.getenv("EVENT_BEFORE"), after)
    rows = plan(available, chosen)
    for row in rows:
        print(f"{row['target']}: {row['units']}")
    output("matrix", json.dumps({"include": rows}))
    output("has_targets", "true" if rows else "false")


if __name__ == "__main__":
    main()
