"""Transport one verified CI object as a regular file, independently of archive ownership."""

import argparse
import hashlib
import json
import os
import re
import stat
import tempfile
import zipfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def copy_and_hash(source, dest):
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        dest.write(chunk)
        digest.update(chunk)
        size += len(chunk)
    return size, digest.hexdigest()


def validate(rows):
    """Every path has an actual directory parent, regardless of manifest order."""
    kinds = {}
    for row in rows:
        require(isinstance(row, list) and len(row) >= 3, "Bad manifest entry")
        path, kind, mode = row[:3]
        require(
            isinstance(path, str)
            and "\x00" not in path
            and (path == "." or all(p not in ("", ".", "..") for p in path.split("/"))),
            "Invalid object path",
        )
        require(
            path not in kinds and type(mode) is int and 0 <= mode <= 0o777,
            "Duplicate path or unsupported permission bits",
        )
        if kind == "file":
            require(
                len(row) == 5
                and type(row[3]) is int
                and row[3] >= 0
                and isinstance(row[4], str)
                and re.fullmatch("[0-9a-f]{64}", row[4]),
                "Invalid file size or digest",
            )
        elif kind == "link":
            require(
                len(row) == 4
                and isinstance(row[3], str)
                and row[3]
                and not row[3].startswith("/")
                and "\x00" not in row[3],
                "Invalid symbolic link",
            )
        else:
            require(kind == "dir" and len(row) == 3, "Unsupported object member type")
        kinds[path] = kind
    require(
        {p: k for p, k in kinds.items() if "/" not in p}
        == {".": "dir", "payload": "dir", "producer.json": "file"},
        "Invalid portable object root",
    )
    for path in kinds:
        if path != ".":
            require(
                kinds.get(str(Path(path).parent)) == "dir",
                "Missing or non-directory parent",
            )


def check_links(root, rows):
    """Check every relative link component on the complete private tree."""
    for name, kind, _, *rest in rows:
        if kind == "link":
            here = (root / name).parent
            for part in rest[0].split("/"):
                here = (here / part).resolve(strict=True)
                require(here.is_relative_to(root), "Symbolic link leaves object")


def pack(source, envelope):
    require(
        not source.is_symlink() and source.is_dir(), "Expected a real object directory"
    )
    source = source.resolve(strict=True)
    require(
        not envelope.resolve().is_relative_to(source),
        "Envelope must be outside its source object",
    )
    rows = []
    with tempfile.TemporaryDirectory(dir=envelope.parent) as tmp:
        result = Path(tmp) / "bundle"
        with zipfile.ZipFile(result, "x", compression=zipfile.ZIP_STORED) as archive:
            for path in (source, *sorted(source.rglob("*"))):
                name = path.relative_to(source).as_posix()
                st = path.lstat()
                mode = stat.S_IMODE(st.st_mode)
                if stat.S_ISREG(st.st_mode):
                    with path.open("rb") as file, archive.open(
                        f"data/{len(rows)}", "w", force_zip64=True
                    ) as out:
                        size, digest = copy_and_hash(file, out)
                    require(size == st.st_size, "Source file changed while packing")
                    row = [name, "file", mode, size, digest]
                elif stat.S_ISDIR(st.st_mode):
                    row = [name, "dir", mode]
                elif stat.S_ISLNK(st.st_mode):
                    row = [name, "link", mode, os.readlink(path)]
                else:
                    raise ValueError("Unsupported source object member: " + name)
                rows.append(row)
            validate(rows)
            check_links(source, rows)
            archive.writestr(
                "manifest.json", json.dumps([1, rows], ensure_ascii=True).encode()
            )
        result.chmod(0o600)
        os.link(result, envelope)  # Atomic publication, never replace a previous file.


def unpack(envelope, destination):
    require(
        not envelope.is_symlink() and envelope.is_file(), "Expected a regular envelope"
    )
    require(not os.path.lexists(destination), "Object destination already exists")
    with zipfile.ZipFile(envelope) as archive, tempfile.TemporaryDirectory(
        dir=destination.parent
    ) as tmp:
        infos = archive.infolist()
        names = {i.filename for i in infos}
        require(
            len(names) == len(infos) and "manifest.json" in names,
            "Missing manifest or duplicate ZIP member",
        )
        require(
            all(
                i.compress_type == zipfile.ZIP_STORED
                and i.compress_size == i.file_size
                and not i.flag_bits & 1
                and not i.is_dir()
                and stat.S_IFMT(i.external_attr >> 16) in (0, stat.S_IFREG)
                for i in infos
            ),
            "Unexpected ZIP encoding",
        )
        # STORED members must fit in the original flat file. Never expand a compressed payload.
        require(
            sum(i.file_size for i in infos) <= envelope.stat().st_size,
            "Invalid total envelope size",
        )
        version, rows = json.loads(archive.read("manifest.json"))
        require(
            type(version) is int and version == 1 and isinstance(rows, list),
            "Unknown bundle format",
        )
        validate(rows)
        expected = {f"data/{i}" for i, row in enumerate(rows) if row[1] == "file"}
        require(
            names == expected | {"manifest.json"},
            "Unexpected or missing flat data member",
        )
        root = (Path(tmp) / "object").resolve()
        # Directories belong to this consumer and stay writable until all children exist.
        dirs = sorted(
            (row for row in rows if row[1] == "dir"),
            key=lambda r: len(Path(r[0]).parts),
        )
        for name, _, _ in dirs:
            (root / name).mkdir(mode=0o700)
            (root / name).chmod(0o700)
        for index, (name, kind, mode, *rest) in enumerate(rows):
            path = root / name
            if kind == "file":
                data = archive.getinfo(f"data/{index}")
                require(data.file_size == rest[0], "Member size differs from manifest")
                with archive.open(data) as member, path.open("xb") as out:
                    require(
                        copy_and_hash(member, out) == tuple(rest),
                        "Member digest mismatch",
                    )
                    os.fchmod(out.fileno(), mode)
        for name, kind, mode, *rest in rows:
            if kind == "link":
                path = root / name
                path.symlink_to(rest[0])
                if stat.S_IMODE(path.lstat().st_mode) != mode:
                    os.chmod(path, mode, follow_symlinks=False)
        check_links(root, rows)
        for name, _, mode in reversed(dirs):
            (root / name).chmod(mode)
        require(not os.path.lexists(destination), "Object destination already exists")
        root.rename(
            destination
        )  # The consumer owns this staging directory exclusively.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["pack", "unpack"])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        (pack if args.operation == "pack" else unpack)(args.source, args.destination)
    except (OSError, ValueError, RuntimeError, TypeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Bundle {args.operation} failed: {exc}\n")
