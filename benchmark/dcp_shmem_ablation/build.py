"""Build test-only output variants alongside the production Q/output kernels."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "python/sgl_kernel_npu"))
from build_tools.dcp_shmem import build_dcp_shmem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shmem-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    production = repo / "csrc/attention/dcp_shmem/dcp_shmem.cpp"
    fixture = Path(__file__).with_name("kernels.cpp")
    text = production.read_text()
    # The ablation's independent receive slots need additional symmetric memory.
    # Change only this test copy, leaving the production build unchanged.
    needle = "size_t(32UL << 20)"
    if text.count(needle) != 1:
        raise RuntimeError("Production heap initializer changed; review test capacity")
    text = text.replace(needle, "size_t(256UL << 20)")
    source = output / "dcp_shmem_ablation.cpp"
    source.write_text(text + "\n" + fixture.read_text())
    package = output / "package"
    (package / "lib").mkdir(parents=True, exist_ok=True)
    manifest = package / "_build_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "kind": "benchmark_only",
                "peers": 4,
                "production_source_sha256": hashlib.sha256(
                    production.read_bytes()
                ).hexdigest(),
                "fixture_source_sha256": hashlib.sha256(
                    fixture.read_bytes()
                ).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    build_dcp_shmem(package, args.shmem_root, source=source)
    print(f"BENCHMARK_LIBRARY: {package / 'lib/libsgl_dcp_shmem.so'}")


if __name__ == "__main__":
    main()
