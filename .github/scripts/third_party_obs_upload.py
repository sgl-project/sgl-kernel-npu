"""Upload packaged third-party archives to the OBS prefix that serves prebuilt dependencies.

Only archives named by ``build_tools.third_party_package.artifact_stem`` are
accepted, so the object key always follows the published download URL:

    https://<bucket>.obs.<region>.myhuaweicloud.com/<prefix>/<stem>.zip

Credentials come from OBS_THIRD_PARTY_ACCESS_KEY_ID and
OBS_THIRD_PARTY_SECRET_ACCESS_KEY (a dedicated key, distinct from the one that
publishes DeepEP wheels); the SDK is imported lazily so the name checks stay
testable without it.
"""

import os
import re
import sys
from pathlib import Path

ARCHIVE = re.compile(
    r"[a-z][a-z0-9_]*-[0-9a-f]{40}_cann-[0-9A-Za-z.-]+_[A-Za-z0-9]+"
    r"_(?:x86_64|aarch64)\.zip"
)


def archives(directory):
    """Return every valid archive in order, or fail before anything is sent."""
    paths = sorted(Path(directory).glob("*.zip"))
    if not paths:
        raise ValueError("No third-party archives found in " + str(directory))
    for path in paths:
        if not path.is_file() or path.is_symlink() or not ARCHIVE.fullmatch(path.name):
            raise ValueError("Unexpected third-party archive: " + path.name)
    return paths


def upload(client, bucket, prefix, directory):
    """Overwrite each object; a failed upload fails the whole step."""
    uploaded = []
    clean = prefix.strip("/")
    for path in archives(directory):
        key = f"{clean}/{path.name}" if clean else path.name
        response = client.putFile(bucket, key, str(path))
        if response.status >= 300:
            raise RuntimeError(
                f"Failed to upload {key}: {response.errorCode} {response.errorMessage}"
            )
        print(f"Uploaded obs://{bucket}/{key}", flush=True)
        uploaded.append(key)
    return uploaded


def main(directory=None):
    from obs import ObsClient

    client = ObsClient(
        access_key_id=os.environ["OBS_THIRD_PARTY_ACCESS_KEY_ID"],
        secret_access_key=os.environ["OBS_THIRD_PARTY_SECRET_ACCESS_KEY"],
        server=os.environ.get("OBS_SERVER", "https://obs.cn-north-4.myhuaweicloud.com"),
    )
    try:
        upload(
            client,
            os.environ["OBS_BUCKET"],
            os.environ.get("OBS_PATH", ""),
            directory or sys.argv[1],
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
