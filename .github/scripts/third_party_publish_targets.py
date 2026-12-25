"""Choose the third-party units to rebuild and publish after a push to main.

A published archive is named after its unit, commit, CANN release, provider and
machine. Whenever a profile file changes on main (a new commit, different
operators or commands, a new unit), every unit the file defines is rebuilt by
every Release target that builds it and uploaded under the same deterministic
name that prebuilt-dependency downloads are addressed by. Comment-only edits
are ignored.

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


def without_comments(value):
    """Drop every ``_comment`` entry so that comment edits do not count as changes."""
    if isinstance(value, dict):
        return {
            key: without_comments(item)
            for key, item in value.items()
            if key != "_comment"
        }
    if isinstance(value, list):
        return [without_comments(item) for item in value]
    return value


def profiles(ref):
    """Map every profile file of a revision to its content without comments."""
    found = {}
    paths = git("ls-tree", "-rz", "--name-only", ref, "--", "third_party/profiles")
    for raw in paths.split(b"\0"):
        path = os.fsdecode(raw)
        if re.fullmatch(PROFILE, path):
            content = json.loads(git("cat-file", "blob", f"{ref}:{path}"))
            found[path] = without_comments(content)
    return found


def expand(path, content):
    """Split one profile file into its units, keyed by (CANN release, profile, name)."""
    sdk, profile = re.fullmatch(PROFILE, path).groups()
    base = {key: value for key, value in content.items() if key != "additional_builds"}
    found = {}
    for extra in [{}, *content.get("additional_builds", [])]:
        unit = {**base, **extra}
        found[(sdk, profile, unit["name"])] = unit
    return found


def units(ref):
    """Map (CANN release, profile, unit name) to the effective unit configuration."""
    found = {}
    for path, content in profiles(ref).items():
        found.update(expand(path, content))
    return found


def changed(before, after):
    """Return every unit of each profile file that differs between two revisions.

    The comparison is per file on purpose: whatever changed in a profile, all
    of its units are republished, so no unit is left stale by an edit the
    planner does not interpret.
    """
    old = profiles(before)
    found = {}
    for path, content in profiles(after).items():
        if old.get(path) != content:
            found.update(expand(path, content))
    return found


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
