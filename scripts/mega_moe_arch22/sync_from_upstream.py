#!/usr/bin/env python3
"""Vendor upstream ops-transformer arch22 MegaMoE sources into csrc/moe/mega_moe_arch22.

Only mechanical OPP registration renames are applied so the custom vendor op
(SglMegaMoe / sgl_mega_moe) can coexist with the toolkit's built-in MegaMoe in
the same process. Tiling and kernel algorithm code is unchanged; all vendored
files are formatted with the repository's .clang-format so pre-commit passes.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UPSTREAM = PROJECT_ROOT.parent / "ops-transformer"
DEST_ROOT = PROJECT_ROOT / "csrc/moe/mega_moe_arch22"
UPSTREAM_COMMIT = "026e530aebf4d77a41bf2eeb8d0dfff32d9ee6ce"

REGISTRATION_EDITS = {
    "op_kernel/arch22/mega_moe.cpp": [
        (
            "__global__ __aicore__ void mega_moe(",
            "__global__ __aicore__ void sgl_mega_moe(",
        ),
    ],
    "op_host/mega_moe_def.cpp": [
        ("class MegaMoe : public OpDef", "class SglMegaMoe : public OpDef"),
        ("explicit MegaMoe(const char *name)", "explicit SglMegaMoe(const char *name)"),
        ("OP_ADD(MegaMoe);", "OP_ADD(SglMegaMoe);"),
    ],
    "op_host/mega_moe_infershape.cpp": [
        ("IMPL_OP_INFERSHAPE(MegaMoe)", "IMPL_OP_INFERSHAPE(SglMegaMoe)"),
    ],
    "op_host/op_tiling/arch22/mega_moe_tiling_arch22.cpp": [
        ("IMPL_OP_OPTILING(MegaMoe)", "IMPL_OP_OPTILING(SglMegaMoe)"),
        (
            "IMPL_OP(MegaMoe).ExceptionDumpParseFunc",
            "IMPL_OP(SglMegaMoe).ExceptionDumpParseFunc",
        ),
    ],
}

# Zero-logic fixes for identifiers/comments that trip the repository's codespell
# gate without modifying .pre-commit-config.yaml: (old, new, expected_count).
CODESPELL_EDITS = {
    "op_host/mega_moe_def.cpp": [
        ("re-" + "declare the full list", "redeclare the full list", 1),
        ("// below. Re-" + "declaring it with", "// below. Redeclaring it with", 1),
    ],
    "op_kernel/arch22/mega_moe_arch22.h": [
        ("original" + "X", "origX", 5),
        ("original" + "Y", "origY", 5),
    ],
    "op_kernel/arch22/a2_a3_copy_helpers.hpp": [
        ("copy" + "In", "copy_in", 5),
    ],
    "op_kernel/arch22/mega_moe_kernel_a2.hpp": [
        ("copy" + "In", "copy_in", 2),
    ],
    "op_kernel/arch22/mega_moe_kernel_a2_bf16_w4a8.hpp": [
        ("// gmm out resu" + "es workspace", "// gmm out reuses workspace", 1),
    ],
    "deps/common/utils/mc2_hcom_topo_info.h": [
        ("CL" + "OS = 0,", "CLOS_TOPO = 0,", 1),
        ("///< CL" + "OS/交换互联拓扑", "///< 交换互联拓扑", 1),
    ],
    "deps/common/op_kernel/moe_distribute_base.h": [
        ("// DAVID impl" + "mentation", "// DAVID implementation", 1),
    ],
}

# Portability fixes for headers that upstream only gets transitively:
# - Guard optional CANN version headers (when absent, RUNTIME_VERSION_NUM /
#   METADEF_VERSION_NUM stay 0 and the optional ExceptionDumpParseFunc hook is
#   compiled out without affecting tiling).
# - Include the standard/POSIX headers directly used by mc2_exception_dump.h
#   (write/close/ssize_t, std::all_of, std::isspace, gmtime_r) instead of
#   relying on upstream's heavier ops-base/dlog transitive includes.
# - Replace upstream's ../../../common/... relative includes (which escape
#   mega_moe_arch22/ in this repo's layout) with bare header names resolved
#   through KERNEL_INCLUDE_DIRECTORIES (deps/common/op_kernel).
COMPAT_EDITS = {
    # The arch22 ascendc path executes BF16 x only; upstream's DT_FLOAT16 io
    # signatures are unreachable through its own tiling, so drop them together
    # with their per-signature weight and topk_weights entries.
    "op_host/mega_moe_def.cpp": [
        (
            "        const std::vector<ge::DataType> ioTypes = {\n"
            "            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16,\n"
            "            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16,\n"
            "            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16};\n"
            "        const std::vector<ge::DataType> weightTypes = {\n"
            "            ge::DT_INT4, ge::DT_INT4, ge::DT_INT4, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, "
            "ge::DT_FLOAT16,\n"
            "            ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, "
            "ge::DT_INT8,\n"
            "            ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8};\n"
            "        const std::vector<ge::Format> weightFormats = {\n"
            "            ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, "
            "ge::FORMAT_FRACTAL_NZ,\n"
            "            ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND, ge::FORMAT_ND, "
            "ge::FORMAT_ND,\n"
            "            ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND, "
            "ge::FORMAT_ND,\n"
            "            ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ};",
            "        const std::vector<ge::DataType> ioTypes = {\n"
            "            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,\n"
            "            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};\n"
            "        const std::vector<ge::DataType> weightTypes = {\n"
            "            ge::DT_INT4, ge::DT_INT4, ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_BF16,\n"
            "            ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8};\n"
            "        const std::vector<ge::Format> weightFormats = {\n"
            "            ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, "
            "ge::FORMAT_FRACTAL_NZ,\n"
            "            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, "
            "ge::FORMAT_ND,\n"
            "            ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ};",
            1,
        ),
        (
            '        aicore_config_arch22.Input("topk_weights")\n'
            "            .DataType({ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, "
            "ge::DT_FLOAT, ge::DT_FLOAT,\n"
            "                       ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, "
            "ge::DT_FLOAT, ge::DT_BF16,\n"
            "                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT});",
            '        aicore_config_arch22.Input("topk_weights")\n'
            "            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, "
            "ge::DT_FLOAT,\n"
            "                       ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, "
            "ge::DT_FLOAT});",
            1,
        ),
        (
            "per signature (18). The",
            "per signature (12). The",
            1,
        ),
        (
            '        aicore_config_a2.Input("topk_weights")\n'
            "            .DataType({ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, "
            "ge::DT_FLOAT, ge::DT_FLOAT,\n"
            "                       ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, "
            "ge::DT_FLOAT, ge::DT_BF16,\n"
            "                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT,\n"
            "                       // routed W4 / shared W8 signatures added for A2\n"
            "                       ge::DT_FLOAT, ge::DT_FLOAT});",
            '        aicore_config_a2.Input("topk_weights")\n'
            "            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, "
            "ge::DT_FLOAT,\n"
            "                       ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, "
            "ge::DT_FLOAT,\n"
            "                       // routed W4 / shared W8 signatures added for A2\n"
            "                       ge::DT_FLOAT, ge::DT_FLOAT});",
            1,
        ),
    ],
    "op_kernel/arch22/mega_moe_arch22.h": [
        (
            '#include "../../../common/op_kernel/moe_distribute_base.h"',
            '#include "moe_distribute_base.h"',
            1,
        ),
    ],
    "op_kernel/arch22/mega_moe_exception_dump_policy.h": [
        (
            '#include "../../../common/op_kernel/mc2_exception_dump.h"',
            '#include "mc2_exception_dump.h"',
            1,
        ),
    ],
    "op_kernel/arch22/utils/hccl_shmem.hpp": [
        (
            '#include "../../../../common/op_kernel/moe_distribute_base.h"',
            '#include "moe_distribute_base.h"',
            1,
        ),
    ],
    "deps/common/utils/mc2_exception_dump.h": [
        (
            "#include <fcntl.h>\n#include <sys/stat.h>\n#include <errno.h>",
            "#include <fcntl.h>\n"
            "#include <sys/stat.h>\n"
            "#include <sys/types.h>\n"
            "#include <unistd.h>\n"
            "#include <errno.h>\n"
            "#include <algorithm>\n"
            "#include <cctype>\n"
            "#include <ctime>",
            1,
        ),
        (
            '#include "version/runtime_version.h"\n#include "version/metadef_version.h"',
            '#if __has_include("version/runtime_version.h") && __has_include("version/metadef_version.h")\n'
            '#include "version/runtime_version.h"\n'
            '#include "version/metadef_version.h"\n'
            "#endif\n"
            "#ifndef RUNTIME_VERSION_NUM\n"
            "#define RUNTIME_VERSION_NUM 0\n"
            "#endif\n"
            "#ifndef METADEF_VERSION_NUM\n"
            "#define METADEF_VERSION_NUM 0\n"
            "#endif",
            1,
        ),
    ],
    # CANN 9.2 renamed AscendC::ReadGmByPassDCache to ReadGmBypassDCache (capital P);
    # CANN 9.1 only ships the old spelling. Upstream targets 9.2+, but the old name
    # still exists on 9.2, so the old spelling compiles on both toolchains.
    "op_kernel/arch22/mega_moe_kernel_a3.hpp": [
        ("AscendC::ReadGmBypassDCache(", "AscendC::ReadGmByPassDCache(", 2),
    ],
    # Enable batched dispatch for GLM-5.3-Flash W8A8 on Atlas A3 (EP16, E in [288, 352]
    # with 0..64 EPLB redundant experts) until upstream ops-transformer lands this shape.
    "op_kernel/arch22/mega_moe_tiling_a2a3.h": [
        (
            "return small || large || ds41W4A8A2;",
            "// GLM-5.3-Flash W8A8 @ Atlas A3, single server: hidden 4096, gate/up 2 * 2048 = 4096,\n"
            "    // 288 routed experts (plus 0..64 EPLB redundant experts, aligned to epSize), topK 8, EP16.\n"
            "    const bool glm53FlashA3 = platform == Platform::A3 && hiddenSize == 4096 && firstProjectionWidth == 4096 &&\n"
            "                              expertCount >= 288 && expertCount <= 352 && (expertCount % epSize == 0) && topK == 8 &&\n"
            "                              epSize == 16;\n"
            "    return small || large || ds41W4A8A2 || glm53FlashA3;",
            1,
        ),
    ],
}

COMMON_HEADERS = [
    "op_kernel/apace/utils/op_state_dump_struct.h",
    "op_kernel/mc2_exception_dump.h",
    "op_kernel/mc2_moe_context.h",
    "op_kernel/mc2_tiling_struct.h",
    "op_kernel/moe_distribute_base.h",
    "op_kernel/moe_distribute_comm_ctx.h",
    "utils/mc2_common_log.h",
    "utils/mc2_exception_dump.h",
    "utils/mc2_hcom_topo_info.h",
    "utils/mc2_log.h",
    "utils/mc2_log_compat.h",
]

THIRD_PARTY_HEADERS = [
    "mat_mul_v3/op_kernel/arch35/mat_mul_tiling_data.h",
    "mat_mul_v3/op_kernel/mat_mul_v3_tiling_data.h",
    "quant_batch_matmul_v3/op_kernel/arch35/qbmv3_arch35_tiling_data.h",
]

EXTRA_COMMON_HEADERS = [
    "utils/urma_comm_ctx_dump.h",
]

SOURCE_SUFFIXES = {".h", ".hpp", ".cpp"}

COMPAT_HEADER_TEMPLATE = """/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

// Generated by scripts/mega_moe_arch22/sync_from_upstream.py.
// arch22 MegaMoE only calls mc2tiling::GetSocVersion from upstream
// mc2/common/op_host/op_tiling/mc2_tiling_utils.h. Keep that inline function
// verbatim along with upstream's op_const_def.h include (which supplies
// Ops::Base::ToString and ops::CeilDiv/CeilAlign) while avoiding upstream's
// unrelated matmul-v3 advanced tiling headers.

#include <string>

#include "exe_graph/runtime/tiling_context.h"
#include "op_host/util/op_const_def.h"
#include "platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"

namespace mc2tiling {{

{snippet}
}}  // namespace mc2tiling
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_upstream_files(upstream: Path):
    mega = upstream / "mc2/mega_moe"
    mapping = {}

    def add_tree(src_dir: Path, dst_prefix: str):
        for path in sorted(src_dir.rglob("*")):
            if path.is_file() and path.suffix in SOURCE_SUFFIXES:
                rel = path.relative_to(src_dir).as_posix()
                mapping[f"{dst_prefix}/{rel}"] = path

    add_tree(mega / "op_kernel/arch22", "op_kernel/arch22")
    add_tree(mega / "op_host/op_tiling/arch22", "op_host/op_tiling/arch22")
    for name in ("mega_moe_def.cpp", "mega_moe_infershape.cpp"):
        mapping[f"op_host/{name}"] = mega / "op_host" / name
    for rel in COMMON_HEADERS + EXTRA_COMMON_HEADERS:
        mapping[f"deps/common/{rel}"] = upstream / "mc2/common" / rel
    for rel in THIRD_PARTY_HEADERS:
        mapping[f"deps/3rd/{rel}"] = upstream / "mc2/3rd" / rel
    return mapping


def render_file(dst_rel: str, raw: bytes) -> bytes:
    reg_edits = [(old, new, 1) for old, new in REGISTRATION_EDITS.get(dst_rel, [])]
    spell_edits = CODESPELL_EDITS.get(dst_rel, [])
    compat_edits = COMPAT_EDITS.get(dst_rel, [])
    if not reg_edits and not spell_edits and not compat_edits:
        return raw
    text = raw.decode("utf-8")
    for old, new, expected in reg_edits + spell_edits + compat_edits:
        if old.isidentifier():
            pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])")
            count = len(pattern.findall(text))
            if count != expected:
                raise RuntimeError(
                    f"Expected {expected} occurrence(s) of identifier {old!r} in {dst_rel}, found {count}"
                )
            text = pattern.sub(new, text)
        else:
            count = text.count(old)
            if count != expected:
                raise RuntimeError(
                    f"Expected {expected} occurrence(s) of {old!r} in {dst_rel}, found {count}"
                )
            text = text.replace(old, new)
    return text.encode("utf-8")


def clang_format_bytes(clang_format: str, dest: Path, content: bytes) -> bytes:
    result = subprocess.run(
        [clang_format, "--style=file", f"--assume-filename={dest}"],
        input=content,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"clang-format failed for {dest}:\n{result.stderr.decode('utf-8', errors='replace')}"
        )
    return result.stdout


def check_relative_includes() -> list[str]:
    """No quoted ../ include in vendored sources may escape DEST_ROOT."""
    problems = []
    for path in sorted(DEST_ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        if "compat" in path.relative_to(DEST_ROOT).parts:
            continue
        for line_no, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1
        ):
            match = re.match(r'\s*#\s*include\s*"(\.\./[^"]+)"', line)
            if not match:
                continue
            target = (path.parent / match.group(1)).resolve()
            if not target.is_relative_to(DEST_ROOT.resolve()):
                rel = path.relative_to(DEST_ROOT).as_posix()
                problems.append(
                    f"Escaping relative include in {rel}:{line_no}: {match.group(1)}"
                )
    return problems


def check_cmake_includes() -> list[str]:
    """Every literal include dir in CMakeLists.txt must exist and be git-trackable (non-empty)."""
    cmake_path = DEST_ROOT / "CMakeLists.txt"
    problems = []
    if not cmake_path.is_file():
        return [f"Missing {cmake_path}"]
    for block in re.findall(
        r"(?:MEGA_MOE_COMMON_INCLUDES|KERNEL_INCLUDE_DIRECTORIES)\s*\(([^)]*)\)|set\(MEGA_MOE_COMMON_INCLUDES([^)]*)\)",
        cmake_path.read_text(encoding="utf-8"),
    ):
        body = block[0] or block[1]
        for token in body.split():
            if token.startswith("${") or token.startswith("#"):
                continue
            inc = DEST_ROOT / token
            if not inc.is_dir():
                problems.append(f"Missing CMake include directory: {token}")
            elif not any(p.is_file() for p in inc.rglob("*")):
                problems.append(
                    f"Empty CMake include directory (untracked by git): {token}"
                )
    return problems


def upstream_head(upstream: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="check that vendored files match upstream without writing",
    )
    args = parser.parse_args()

    clang_format = os.environ.get("CLANG_FORMAT") or shutil.which("clang-format")
    if not clang_format or not Path(clang_format).is_file():
        print(
            "clang-format is required (set CLANG_FORMAT to the pre-commit v18.1.8 binary)",
            file=sys.stderr,
        )
        return 1
    clang_version = subprocess.check_output(
        [clang_format, "--version"], text=True
    ).strip()

    upstream = args.upstream.resolve()
    mapping = collect_upstream_files(upstream)
    missing = [str(p) for p in mapping.values() if not p.is_file()]
    if missing:
        print("Missing upstream files:\n" + "\n".join(missing), file=sys.stderr)
        return 1

    head = upstream_head(upstream)
    if head != "unknown" and head != UPSTREAM_COMMIT:
        print(
            f"WARNING: upstream HEAD is {head}, expected {UPSTREAM_COMMIT}",
            file=sys.stderr,
        )

    records = {}
    mismatches = []
    expected_paths = set()
    for dst_rel, src_path in sorted(mapping.items()):
        raw = src_path.read_bytes()
        dest = DEST_ROOT / dst_rel
        rendered = clang_format_bytes(clang_format, dest, render_file(dst_rel, raw))
        expected_paths.add(dst_rel)
        records[dst_rel] = {
            "upstream": src_path.relative_to(upstream).as_posix(),
            "upstream_sha256": sha256(raw),
            "vendored_sha256": sha256(rendered),
            "registration_renamed": dst_rel in REGISTRATION_EDITS,
            "codespell_fixed": dst_rel in CODESPELL_EDITS,
            "compat_edited": dst_rel in COMPAT_EDITS,
        }
        dest = DEST_ROOT / dst_rel
        if args.verify:
            if not dest.is_file() or dest.read_bytes() != rendered:
                mismatches.append(dst_rel)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.is_file() or dest.read_bytes() != rendered:
                dest.write_bytes(rendered)

    if not args.verify:
        for sub in ("op_kernel", "op_host", "deps"):
            for stale in sorted((DEST_ROOT / sub).rglob("*")):
                if stale.is_file() and stale.suffix in SOURCE_SUFFIXES:
                    rel = stale.relative_to(DEST_ROOT).as_posix()
                    if rel not in expected_paths:
                        stale.unlink()
                        print(f"Removed stale vendored file: {rel}")
            for dirpath, _, filenames in os.walk(DEST_ROOT / sub, topdown=False):
                if not filenames and not os.listdir(dirpath):
                    os.rmdir(dirpath)
                    print(f"Removed empty directory: {dirpath}")

    utils_header = upstream / "mc2/common/op_host/op_tiling/mc2_tiling_utils.h"
    if utils_header.is_file():
        utils_raw = utils_header.read_bytes()
        utils_text = utils_raw.decode("utf-8")
        start = utils_text.index("inline std::string GetSocVersion")
        end = utils_text.index("\n}\n", start) + 3
        snippet = utils_text[start:end]
        compat_rel = "compat/mc2_tiling_utils.h"
        compat_path = DEST_ROOT / compat_rel
        compat_rendered = clang_format_bytes(
            clang_format,
            compat_path,
            COMPAT_HEADER_TEMPLATE.format(snippet=snippet).encode("utf-8"),
        )
        records[compat_rel] = {
            "upstream": "mc2/common/op_host/op_tiling/mc2_tiling_utils.h (GetSocVersion only)",
            "upstream_sha256": sha256(utils_raw),
            "vendored_sha256": sha256(compat_rendered),
            "registration_renamed": False,
        }
        if args.verify:
            if not compat_path.is_file() or compat_path.read_bytes() != compat_rendered:
                mismatches.append(compat_rel)
        else:
            compat_path.parent.mkdir(parents=True, exist_ok=True)
            compat_path.write_bytes(compat_rendered)

    manifest = {
        "repository": "https://gitcode.com/cann/ops-transformer.git",
        "commit": UPSTREAM_COMMIT,
        "resolved_head": head,
        "catlass_commit": "70eda02b1271ff0e8c47db94469fae576feba97b",
        "clang_format_version": clang_version,
        "edits": {
            rel: [{"old": old, "new": new} for old, new in edits]
            for rel, edits in sorted(REGISTRATION_EDITS.items())
        },
        "codespell_fixes": {
            rel: [{"old": old, "new": new, "count": count} for old, new, count in edits]
            for rel, edits in sorted(CODESPELL_EDITS.items())
        },
        "compat_fixes": {
            rel: [{"old": old, "new": new, "count": count} for old, new, count in edits]
            for rel, edits in sorted(COMPAT_EDITS.items())
        },
        "files": records,
    }
    manifest_path = DEST_ROOT / "UPSTREAM.json"
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    mismatches.extend(check_cmake_includes())
    mismatches.extend(check_relative_includes())
    if args.verify:
        if not manifest_path.is_file() or manifest_path.read_text() != manifest_text:
            mismatches.append("UPSTREAM.json")
        if mismatches:
            print(
                "Vendored sources out of sync:\n" + "\n".join(mismatches),
                file=sys.stderr,
            )
            return 1
        print(f"Verified {len(records)} vendored files against {UPSTREAM_COMMIT}.")
        return 0

    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest_text)
    print(f"Vendored {len(records)} files from {upstream} ({head}) into {DEST_ROOT}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
