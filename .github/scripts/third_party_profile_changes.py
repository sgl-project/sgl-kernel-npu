"""Report third-party profile config names unchanged in a pull request.

The CANN release is detected from the active SDK (same metadata as setup.py),
which locks the comparison to third_party/profiles/cann-<VERSION>/.

A profile "config" is a named entry: the top-level object of a profile JSON
file and each entry under additional_builds, each identified by its own `name`.
Top-level and additional_builds entries are compared independently; modifying
any field other than `_comment` marks that entry's name as changed, so it is
excluded from the output. python_deps.json has no profile entry and is ignored.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python" / "sgl_kernel_npu"))

from build_tools.third_party import _normalize_cann_version, detect_cann_version

PYTHON_DEPS_FILENAME = "python_deps.json"
IGNORED_FIELDS = {"_comment"}


def git(*args):
    process = subprocess.run(
        ["git", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.returncode:
        detail = process.stderr.decode("utf-8", "replace").strip()
        raise ValueError(
            "git {} failed{}".format(" ".join(args), ": " + detail if detail else "")
        )
    return process.stdout


def resolve_commit(ref):
    try:
        output = git("rev-parse", "--verify", "--quiet", ref + "^{commit}")
    except ValueError:
        raise ValueError("Unknown revision: " + ref) from None
    return output.decode("utf-8").strip()


def merge_base(base, head):
    try:
        output = git("merge-base", base, head)
    except ValueError:
        raise ValueError(
            "Cannot find merge base between {} and {}; fetch full history "
            "(for example actions/checkout with fetch-depth: 0)".format(base, head)
        ) from None
    return output.decode("utf-8").strip()


def profile_directory(version):
    return "third_party/profiles/cann-" + version


def profile_directory_exists(ref, directory):
    output = git("ls-tree", "-d", "--name-only", ref, "--", directory)
    return bool(output.strip())


def available_directories(ref):
    output = git("ls-tree", "-d", "--name-only", ref, "--", "third_party/profiles")
    names = [
        line.rsplit("/", 1)[-1] for line in output.decode("utf-8").splitlines() if line
    ]
    return sorted(name for name in names if name.startswith("cann-"))


def profile_files(ref, version):
    directory = profile_directory(version)
    output = git("ls-tree", "-r", "--name-only", "-z", ref, "--", directory)
    files = []
    for raw in output.split(b"\0"):
        if not raw:
            continue
        path = raw.decode("utf-8")
        filename = path.rsplit("/", 1)[-1]
        if filename.endswith(".json") and filename != PYTHON_DEPS_FILENAME:
            files.append(path)
    return sorted(files)


def read_json(ref, path):
    raw = git("cat-file", "blob", "{}:{}".format(ref, path))
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("{}:{}: invalid JSON: {}".format(ref, path, error)) from None


def entry_name(value):
    if not isinstance(value, dict):
        return None
    name = value.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return None


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def snapshot(ref, version):
    """Index each named profile entry by (file path, entry name)."""
    entries = {}
    for path in profile_files(ref, version):
        data = read_json(ref, path)
        if not isinstance(data, dict):
            raise ValueError("{}:{}: profile must be a JSON object".format(ref, path))
        name = entry_name(data)
        if name is not None:
            body = {
                key: value
                for key, value in data.items()
                if key != "additional_builds" and key not in IGNORED_FIELDS
            }
            entries.setdefault((path, name), []).append(canonical(body))
        additional = data.get("additional_builds", [])
        if not isinstance(additional, list):
            raise ValueError(
                "{}:{}: additional_builds must be a list".format(ref, path)
            )
        for item in additional:
            name = entry_name(item)
            if name is None:
                continue
            body = {
                key: value for key, value in item.items() if key not in IGNORED_FIELDS
            }
            entries.setdefault((path, name), []).append(canonical(body))
    return entries


def compare_profile_entries(base_ref, head_ref, version):
    before = snapshot(base_ref, version)
    after = snapshot(head_ref, version)
    changes = []
    names = set()
    for path, name in sorted(before.keys() | after.keys()):
        names.add(name)
        key = (path, name)
        if before.get(key) == after.get(key):
            continue
        if key not in before:
            kind = "added"
        elif key not in after:
            kind = "removed"
        else:
            kind = "modified"
        changes.append((name, path, kind))
    return changes, names


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Detect the active CANN version, compare the named profile entries "
            "under third_party/profiles/cann-<VERSION> between two git revisions, "
            "and print the names of unchanged config entries."
        )
    )
    parser.add_argument(
        "--base",
        required=True,
        help="base revision to compare against (PR base SHA)",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        help="head revision (default: HEAD)",
    )
    parser.add_argument(
        "--cann-version",
        help="override SDK CANN detection (local debugging and tests only)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the unchanged names as a JSON array",
    )
    parser.add_argument(
        "--github-output",
        action="store_true",
        help=(
            "append `changed` and space-separated `profiles` (unchanged names) "
            "to $GITHUB_OUTPUT"
        ),
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.github_output and not os.environ.get("GITHUB_OUTPUT"):
        print("FAIL: --github-output requires GITHUB_OUTPUT", file=sys.stderr)
        return 1

    try:
        version = (
            _normalize_cann_version(args.cann_version)
            if args.cann_version is not None
            else detect_cann_version()
        )
        base_commit = resolve_commit(args.base)
        head_commit = resolve_commit(args.head)
        baseline = merge_base(base_commit, head_commit)
        directory = profile_directory(version)
        if not (
            profile_directory_exists(baseline, directory)
            or profile_directory_exists(head_commit, directory)
        ):
            available = ", ".join(available_directories(head_commit)) or "none"
            raise ValueError(
                "CANN {} has no profile directory {} (available: {})".format(
                    version, directory, available
                )
            )
        changes, entries = compare_profile_entries(baseline, head_commit, version)
    except (ValueError, RuntimeError, OSError) as error:
        print("FAIL: " + str(error), file=sys.stderr)
        return 1

    changed_names = {name for name, _, _ in changes}
    unchanged_names = sorted(entries - changed_names)
    for name, path, kind in changes:
        print("{} {} ({})".format(kind, name, path), file=sys.stderr)

    if args.json:
        print(json.dumps(unchanged_names))
    else:
        for name in unchanged_names:
            print(name)

    if args.github_output:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            stream.write("changed={}\n".format("true" if changed_names else "false"))
            stream.write("profiles={}\n".format(" ".join(unchanged_names)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
