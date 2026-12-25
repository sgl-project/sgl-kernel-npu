"""Find the newest verified manifest published by this repository's main workflow."""

import json
import os
import re
from urllib.parse import quote
from urllib.request import Request, urlopen

BRANCH = "main"
WORKFLOW = ".github/workflows/third-party-refresh.yml"
MANIFEST_PREFIX = "sgl-ci-tp-manifest-v3-"
BUNDLES_PREFIX = "sgl-ci-tp-bundles-v3-"
LEGACY_PREFIX = "sgl-ci-tp-verified-v3-"


def api(path, *, binary=False):
    url = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}"
    request = Request(f"{url}/{path}")
    request.add_unredirected_header(
        "Authorization", "Bearer " + os.environ["GITHUB_TOKEN"]
    )
    with urlopen(request, timeout=15) as response:
        return response.read() if binary else json.load(response)


def _trusted_candidates(name, *, run_id=None):
    """Return trusted artifact candidates, newest first.

    The refresh workflow publishes the manifest and bundle archive as two
    artifacts.  Both are accepted only when they came from the same trusted
    main-branch run.  Keeping provenance checks here means all consumers use
    the same allow-list instead of trusting an artifact name supplied by a
    caller.
    """
    repo = int(os.environ["GITHUB_REPOSITORY_ID"])
    artifacts = api(f"actions/artifacts?name={quote(name, safe='')}&per_page=100")
    candidates = []
    for artifact in artifacts["artifacts"]:
        source = artifact.get("workflow_run") or {}
        if (
            artifact["name"] == name
            and not artifact["expired"]
            and source.get("repository_id") == source.get("head_repository_id") == repo
            and source.get("head_branch") == BRANCH
            and re.fullmatch("[0-9a-f]{40}", source.get("head_sha") or "")
        ):
            candidates.append(
                (int(source["id"]), int(artifact["id"]), source["head_sha"])
            )

    # A rerun gets a new artifact ID but keeps its old run ID. A sibling
    # target may still be running: only verified targets publish this name.
    head = None
    trusted = []
    for candidate_run_id, artifact_id, sha in sorted(candidates, reverse=True):
        if run_id is not None and candidate_run_id != run_id:
            continue
        run = api(f"actions/runs/{candidate_run_id}")
        if (
            run["id"] != candidate_run_id
            or run["path"] != WORKFLOW
            or run["event"] not in ("push", "workflow_dispatch")
            or run["head_branch"] != BRANCH
            or run["head_sha"] != sha
        ):
            continue
        # head_branch alone cannot distinguish a tag named main. Require
        # the workflow revision to belong to the actual branch's history.
        if head is None:
            head = api(f"branches/{quote(BRANCH, safe='')}")["commit"]["sha"]
        if sha != head:
            # Only page one includes the (potentially large) changed-file list.
            comparison = api(f"compare/{sha}...{head}?per_page=1&page=2")
            if comparison["merge_base_commit"]["sha"] != sha:
                continue
        trusted.append((candidate_run_id, artifact_id, sha))
        if run_id is None:
            break
    return trusted


def latest_artifacts(target):
    """Find the manifest and bundle artifacts from one verified main run.

    New refreshes publish separate small-manifest and bundles artifacts.  A
    legacy combined artifact remains a fallback so existing caches can be
    migrated without an all-target cold rebuild.
    """
    manifest = _trusted_candidates(MANIFEST_PREFIX + target)
    if manifest:
        run_id, artifact_id, _ = manifest[0]
        for bundle_run, bundle_id, _ in _trusted_candidates(
            BUNDLES_PREFIX + target, run_id=run_id
        ):
            if bundle_run == run_id:
                return run_id, artifact_id, bundle_id, False
        # A missing bundle artifact is reported to the caller.  The manifest
        # is still useful for planning and may be repaired from unit caches.
        return run_id, artifact_id, None, True

    legacy = _trusted_candidates(LEGACY_PREFIX + target)
    if legacy:
        run_id, artifact_id, _ = legacy[0]
        return run_id, artifact_id, None, True


def latest(target):
    selected = latest_artifacts(target)
    if selected:
        return selected[:2]


def main():
    selected = latest_artifacts(os.environ["TARGET"])
    if selected:
        run_id, artifact_id, bundles_artifact_id, legacy = selected
        print(f"Using verified manifest {artifact_id} from run {run_id}")
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"run_id={run_id}", file=output)
            print(f"artifact_id={artifact_id}", file=output)
            print(f"bundles_artifact_id={bundles_artifact_id or ''}", file=output)
            print(f"legacy_artifact={'true' if legacy else 'false'}", file=output)
    else:
        print("No verified third-party manifest found for this target.")


if __name__ == "__main__":
    main()
