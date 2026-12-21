"""Keep the manually approved image and seed separate from refreshed locks."""

import json
import os
import re
import subprocess
import sys

from third_party_cache_workflow import (
    DIGEST,
    configure,
    output,
    site_config,
    target_config,
)

ACTIVE = "KERNEL_THIRD_PARTY_ACTIVE_LOCKS"
CONFIG = "KERNEL_THIRD_PARTY_CI"


def active_targets(targets, raw):
    """Bad or obsolete overrides fall back to the operator's original seed."""
    try:
        overrides = json.loads(raw)
    except ValueError:
        overrides = None
    if not isinstance(overrides, dict):
        print("::warning::Ignoring invalid active locks; using manual seeds.")
        return targets
    result = dict(targets)
    for name, cfg in targets.items():
        entry = overrides.get(name)
        if (
            isinstance(cfg, dict)
            and cfg.get("auto_refresh") is True
            and isinstance(entry, dict)
            and entry.get("image") == cfg.get("image")
            and entry.get("seed") == cfg.get("lock")
            and isinstance(cfg.get("lock"), str)
            and re.fullmatch(DIGEST, cfg["lock"])
            and isinstance(entry.get("lock"), str)
            and re.fullmatch(DIGEST, entry["lock"])
        ):
            result[name] = dict(cfg, lock=entry["lock"])
    return result


def select(name):
    if not re.fullmatch(r"9\.2\.0-(a3|950)|9\.[23]\.0-(a3|950)-(x86_64|aarch64)", name):
        raise ValueError("Unknown refresh target")
    cfg = site_config()[name]
    if cfg.get("auto_refresh") is not True:
        raise ValueError("Target not enabled")
    target_config(cfg)
    sdk, device, *host = name.split("-")
    os.environ.update(
        CANN_VERSION=sdk,
        NPU_HARDWARE=device,
        RELEASE_ARCH=host[0] if host else "pr",
        REQUESTED_OPERATION="consume",
    )
    configure()
    output("cann", sdk)
    output("device", device)


def updated_map(config, active, name, image, previous, candidate, source):
    if not isinstance(active, dict) or not isinstance(config, dict):
        raise ValueError("Invalid repository settings")
    cfg = config[name]
    current = active_targets(config, json.dumps(active))[name]
    if (
        cfg.get("auto_refresh") is not True
        or target_config(current) != {"image": image, "lock": previous}
        or not re.fullmatch(DIGEST, candidate)
        or not re.fullmatch("[a-f0-9]{40}", source)
    ):
        raise ValueError("Target disabled, seed changed, or stale candidate")
    result = dict(active)
    if candidate != previous:
        result[name] = dict(
            image=image,
            seed=cfg["lock"],
            lock=candidate,
            previous=previous,
            source=source,
        )
    return result


def variable(name, value=None):
    """Only the protected promotion job has a token for repository variables."""
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/variables/{name}"
    args = ["gh", "api", endpoint]
    if value is None:
        return json.loads(subprocess.check_output(args + ["--jq", ".value"], text=True))
    body = json.dumps(
        dict(name=name, value=json.dumps(value, sort_keys=True, separators=(",", ":")))
    )
    subprocess.run(
        args + ["--method", "PATCH", "--input", "-"], input=body, check=True, text=True
    )


def cache_disabled():
    # The variable is optional. A failed API request must not look like an
    # absent switch, even when the run was queued before the operator stopped it.
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/variables"
    query = (
        '.variables[] | select(.name == "KERNEL_THIRD_PARTY_CACHE_DISABLED") | .value'
    )
    value = subprocess.check_output(
        ["gh", "api", "--paginate", endpoint, "--jq", query], text=True
    )
    return value.strip().lower() == "true"


def promote(name):
    # This job runs on a hosted runner, after an independent read-only job.
    from third_party_refresh_targets import affected, git

    if os.environ["GITHUB_REF"] != "refs/heads/main":
        raise ValueError("Only main can activate a verified candidate")
    source = os.environ["GITHUB_SHA"]
    head = git("rev-parse", "HEAD").decode().strip()
    if not re.fullmatch("[a-f0-9]{40}", source):
        raise ValueError("Invalid refresh revision")
    git("merge-base", "--is-ancestor", source, head)
    if affected([name], source, head):
        raise ValueError("The target changed on main while this job was building")
    # Read fresh state inside the serialized job. The run's vars snapshot can be stale.
    before = variable(ACTIVE)
    after = updated_map(
        variable(CONFIG),
        before,
        name,
        os.environ["PINNED_IMAGE"],
        os.environ["PREVIOUS_LOCK"],
        os.environ["CANDIDATE_LOCK"],
        source,
    )
    if after == before:
        print("Repaired the existing cache without changing its lock.")
        return
    if cache_disabled():
        print("Cache disabled. Leaving the approved lock unchanged.")
        return
    variable(ACTIVE, after)
    if variable(ACTIVE) != after:
        raise RuntimeError("Repository variable read-back differs from verified locks")
    print("Activated verified cache for", name, "from", source)


if __name__ == "__main__":
    {"select": select, "promote": promote}[sys.argv[1]](os.environ["TARGET"])
