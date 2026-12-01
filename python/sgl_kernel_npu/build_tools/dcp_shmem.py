"""Build the optional direct-launch DCP extension against installed Ascend SHMEM."""

import hashlib
import json
import os
from pathlib import Path

from build_tools.cann import PROJECT_ROOT, run


def build_dcp_shmem(package, shmem_root, *, source=None):
    sdk = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    shmem = Path(shmem_root).resolve()
    for path in (
        sdk / "bin/bisheng",
        shmem / "include/shmem.h",
        shmem / "lib/libshmem.so",
    ):
        if not path.is_file():
            raise RuntimeError(f"DCP SHMEM dependency not found: {path}")
    directory = (
        PROJECT_ROOT / "build/dcp_shmem"
        if source is None
        else Path(source).parent / "build"
    )
    directory.mkdir(parents=True, exist_ok=True)
    source = (
        PROJECT_ROOT / "csrc/attention/dcp_shmem/dcp_shmem.cpp"
        if source is None
        else Path(source).resolve()
    )
    includes = [
        sdk / name
        for name in (
            "compiler/tikcpp",
            "compiler/tikcpp/tikcfw",
            "compiler/tikcpp/tikcfw/impl",
            "compiler/tikcpp/tikcfw/interface",
            "include",
            "include/aclnn",
            "include/experiment/runtime",
            "include/experiment/msprof",
            "aarch64-linux/include",
            "include/hcomm",
            "pkg_inc/profiling",
            "pkg_inc/runtime",
        )
    ] + [shmem / name for name in ("include", "src", "src/device", "src/device_simt")]
    compiler = str(sdk / "bin/bisheng")
    flags = (
        "-DACLSHMEM_SIMT_UDMA_SUPPORT -DFFTS_CONFIG=1 "
        "-DHAS_ACLRT_MEM_FABRIC_HANDLE -D_GLIBCXX_USE_CXX11_ABI=1 "
        "-O3 -DNDEBUG -fPIC -D_FORTIFY_SOURCE=2 -std=c++17 -Werror "
        "-DL2_CACHE_HINT -DTILING_KEY_VAR -fstack-protector-strong "
        "-Wno-unused-value -Wno-macro-redefined -Wno-ignored-attributes "
        "-xasc -Xhost-start -ftrapv -Xhost-end --npu-arch=dav-2201 "
        "--cce-auto-infer-kernel-type=false --cce-auto-set-ffts=false"
    ).split()
    obj = directory / "dcp_shmem.o"
    run(
        [compiler, *["-I" + str(p) for p in includes], *flags, "-c", source, "-o", obj],
        directory / "compile.log",
        cwd=PROJECT_ROOT,
    )
    library = package / "lib/libsgl_dcp_shmem.so"
    run(
        [
            compiler,
            "-fPIC",
            "-O3",
            "-shared",
            "--cce-fatobj-link",
            "-Wl,-z,relro",
            "-Wl,-z,now",
            "-Wl,-soname,libsgl_dcp_shmem.so",
            "-o",
            library,
            obj,
            "-L" + str(sdk / "lib64"),
            "-L" + str(shmem / "lib"),
            "-lruntime",
            "-lstdc++",
            "-lascendcl",
            "-lm",
            "-ltiling_api",
            "-lplatform",
            "-lc_sec",
            "-ldl",
            "-lnnopbase",
            "-lpthread",
            "-lshmem",
        ],
        directory / "link.log",
        cwd=PROJECT_ROOT,
    )
    path = package / "_build_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["optional_native"] = {
        "dcp_shmem": {
            "arch_version": "2201",
            "peers": [2, 4],
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "shmem_sha256": hashlib.sha256(
                (shmem / "lib/libshmem.so").read_bytes()
            ).hexdigest(),
        }
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n")
