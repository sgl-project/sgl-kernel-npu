"""Find the newest verified manifest published by this repository's main workflow."""

import json
import os
import re
from urllib.parse import quote
from urllib.request import Request, urlopen

BRANCH = "main"
WORKFLOW = ".github/workflows/third-party-refresh.yml"


def api(path, *, binary=False):
    url = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}"
    request = Request(f"{url}/{path}")
    request.add_unredirected_header(
        "Authorization", "Bearer " + os.environ["GITHUB_TOKEN"]
    )
    with urlopen(request, timeout=15) as response:
        return response.read() if binary else json.load(response)


def latest(target):
    repo = int(os.environ["GITHUB_REPOSITORY_ID"])
    name = "sgl-ci-tp-verified-v3-" + target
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
    for run_id, artifact_id, sha in sorted(candidates, reverse=True):
        run = api(f"actions/runs/{run_id}")
        if (
            run["id"] != run_id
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
        return run_id, artifact_id


def main():
    selected = latest(os.environ["TARGET"])
    if selected:
        run_id, artifact_id = selected
        print(f"Using verified manifest {artifact_id} from run {run_id}")
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"run_id={run_id}\nartifact_id={artifact_id}", file=output)
    else:
        print("No verified third-party manifest found for this target.")


if __name__ == "__main__":
    main()
