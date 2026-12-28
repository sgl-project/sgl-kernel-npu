"""Build and package the custom ops-transformer vendor and Python bindings."""

import ast
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from build_tools.cann import run
from build_tools.third_party import extract_python, read_json, resolve_soc_version

from third_party.opapi import isolate_staged_opapis


def configure(config, jobs):
    """Resolve ops-transformer's names and command placeholders."""
    config = dict(config)
    config["soc"] = resolve_soc_version(config["arch_version"])
    config["vendor_name"] = "vendor_" + config["name"]
    config["python_package"] = config["name"]
    config["python_bindings"] = config.get("python_bindings", True)
    if not isinstance(config["python_bindings"], bool):
        raise ValueError("python_bindings must be a boolean")
    values = dict(config, jobs=jobs or 8)
    values["ops"] = ",".join(config["ops"])
    # DSV4 exports metadata through each compute binding.
    if any("--ops={torch_ops}" in command for command in config["commands"]):
        config["torch_ops"] = [
            op for op in config["ops"] if not op.endswith("_metadata")
        ]
        values["torch_ops"] = ",".join(config["torch_ops"])
    config["commands"] = [
        [arg.format(**values) for arg in command] for command in config["commands"]
    ]
    return config


def _isolate_python_bindings(source, namespaces, name, vendor_name, *, op_builder):
    """Give staged bindings private Torch registrations and JIT cache names.

    The system and bundled CANN 9.3 bindings can register the same operators.
    Rewrite the relevant AST spans so both packages can load in one process.
    """
    nodes = list(ast.walk(ast.parse(source)))
    library_calls = {"torch.library.Library"}
    jit_calls = {"torch.utils.cpp_extension.load"}
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if node.module == "torch.library" and alias.name == "Library":
                    library_calls.add(alias.asname or alias.name)
                if node.module == "torch.utils.cpp_extension" and alias.name == "load":
                    jit_calls.add(alias.asname or alias.name)

    # AST columns are UTF-8 byte offsets. Edit only matched spans so the wheel
    # keeps its formatting, comments and unrelated string literals.
    data = source.encode("utf-8")
    offsets = [0]
    for line in data.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    edits = {}

    def replace(node, replacement):
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        edits[start, end] = replacement.encode("utf-8")

    def argument(call, keyword):
        for arg in call.keywords:
            if arg.arg == keyword:
                return arg.value
        if call.args and not isinstance(call.args[0], ast.Starred):
            return call.args[0]

    def rename_namespace(node):
        if isinstance(node, ast.Constant) and node.value in namespaces:
            replace(node, repr(name))

    def rename_extension(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if not node.value.startswith((name + "_", vendor_name + "_")):
                replace(node, repr(name + "_" + node.value))
        elif node is not None:
            replace(node, f"({name + '_'!r} + ({ast.unparse(node)}))")

    # Literal chunks of f-strings share their parent's offsets in older Python.
    fstring_parts = {
        value
        for node in nodes
        if isinstance(node, ast.JoinedStr)
        for value in node.values
    }
    for node in nodes:
        if isinstance(node, ast.Attribute) and node.attr in namespaces:
            if ast.unparse(node.value) == "torch.ops":
                replace(node, "torch.ops." + name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            namespace, separator, op = node.value.partition("::")
            if separator and namespace in namespaces and node not in fstring_parts:
                replace(node, repr(name + separator + op))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                re.fullmatch(
                    r"(?:[A-Z0-9_]+_)?(?:NAMESPACE|LIBRARY_NAME)",
                    ast.unparse(target),
                )
                for target in targets
            ):
                rename_namespace(node.value)
        elif isinstance(node, ast.Call):
            function = ast.unparse(node.func)
            if function in library_calls:
                rename_namespace(argument(node, "ns"))
            elif function in jit_calls or (
                op_builder
                and function in {"_get_build_directory", "_import_module_from_library"}
            ):
                rename_extension(argument(node, "name"))
            elif (
                function == "getattr"
                and len(node.args) >= 2
                and ast.unparse(node.args[0]) == "torch.ops"
            ):
                rename_namespace(node.args[1])
        elif (
            op_builder
            and isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mod)
            and isinstance(node.left, ast.Constant)
            and node.left.value in ("%s.compile.lock", "%s.compile.fprint", "%s.so")
            and ast.unparse(node.right) == "self.name"
        ):
            # The pinned builders share these paths with their JIT cache lookup.
            # Keep self.name itself for Torch schemas and operator lookups.
            rename_extension(node.right)

    for (start, end), replacement in sorted(edits.items(), reverse=True):
        data = data[:start] + replacement + data[end:]
    return data.decode("utf-8")


def _isolate_cpp_bindings(destination, alternatives, name):
    """Isolate Torch namespaces and make pybind11 classes module-local."""
    cpp_binding = re.compile(
        r"(\bTORCH_LIBRARY(?:_IMPL|_FRAGMENT)?\s*\(\s*)(?:"
        + alternatives
        + r")(?=\s*,)"
        r"|(\b(?:py|pybind11)::(?:class_|enum_)\s*<\s*[^;{}]*?>\s*"
        r"\(\s*[A-Za-z_]\w*\s*,\s*\"(?:[^\"\\]|\\.)*\")"
        r"(?!\s*,\s*(?:py|pybind11)::module_local\b)"
        r"""|//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'"""
    )

    def rewrite(match):
        if match[1] is not None:
            return match[1] + name
        if match[2] is not None:
            return match[2] + ", pybind11::module_local()"
        return match[0]

    for path in destination.rglob("*"):
        if (
            path.suffix in {".cpp", ".h"}
            and "csrc" in path.relative_to(destination).parts
        ):
            source = path.read_text()
            rewritten = cpp_binding.sub(rewrite, source)
            if rewritten != source:
                path.write_text(rewritten)


def stage_python(wheel, item, package):
    name = item["name"]
    destination = package / "_third_party" / item["python_package"]
    # Upstream adds its own package prefix; only its temporary wheel uses it.
    upstream_package = "cann_ops_transformer_" + item["vendor_name"]
    with zipfile.ZipFile(wheel) as archive:
        roots = {name.split("/", 1)[0] for name in archive.namelist()}
    # The pinned 9.1 setup.py predates vendor-suffixed packages and op folders.
    if upstream_package not in roots:
        upstream_package = "cann_ops_transformer"
    extract_python(wheel, upstream_package, destination)
    ops_root = destination / "ops"
    modules = sorted(
        ".".join(path.parent.relative_to(ops_root).parts)
        for path in ops_root.glob("*/*/__init__.py")
        if path.parent.name in item["ops"]
    )
    if not modules:
        modules = sorted(
            path.stem for path in ops_root.glob("*.py") if path.stem in item["ops"]
        )
    if not modules:
        raise RuntimeError("No selected Python bindings found in upstream wheel")
    if "torch_ops" in item:
        sources = {
            path.parent.name: destination / "csrc" / path.parent.parent.name
            for path in ops_root.glob("*/*/__init__.py")
        }
        for op in item["torch_ops"]:
            cpp = op.removesuffix("_v2") + ".cpp"
            if op not in sources or not (sources[op] / cpp).is_file():
                raise RuntimeError(f"Missing {name} Python/JIT binding for {op}")
    qualified = "sgl_kernel_npu._third_party." + name
    # Upstream's builder still contains absolute imports of the unsuffixed package.
    # CANN 9.3+ isolates system and bundled Torch registrations/JIT caches.
    # Older releases can opt in per profile when a bundled binding may coexist
    # with a system cann_ops_transformer package in the same process.
    version = tuple(map(int, item["cann_version"].split(".")))
    isolate_bindings = version >= (9, 3, 0) or bool(item.get("isolate_bindings", False))
    namespaces = {upstream_package, "cann_ops_transformer"}
    alternatives = "|".join(map(re.escape, sorted(namespaces)))
    pattern = r"(?m)^(\s*(?:from|import)\s+)(?:" + alternatives + r")(?=[.\s])"
    for path in destination.rglob("*.py"):
        source = re.sub(pattern, lambda m: m[1] + qualified, path.read_text())
        # The flat 9.1 builder references the package by its original root name.
        source = source.replace(
            "import " + qualified + "\n",
            "import " + qualified + " as cann_ops_transformer\n",
        )
        # CompressorV2 creates ops.ds41 using a Python module-cache lookup.
        source = source.replace(
            'sys.modules["cann_ops_transformer.ops"]',
            'sys.modules["{}.ops"]'.format(qualified),
        )
        if isolate_bindings:
            source = _isolate_python_bindings(
                source,
                namespaces,
                name,
                item["vendor_name"],
                op_builder="op_builder" in path.relative_to(destination).parts,
            )
        path.write_text(source)
    if isolate_bindings:
        _isolate_cpp_bindings(destination, alternatives, name)
    # Do not discover globally installed entry points or import unrelated operators.
    (destination / "__init__.py").write_text("from .ops import *  # noqa: F403\n")
    (destination / "ops/__init__.py").write_text(
        "".join(
            "from .{} import *  # noqa: F403\n".format(module) for module in modules
        )
    )


def inspect_vendor(vendor, item):
    """Validate the custom ops-transformer layout, including selected op coverage."""
    vendor = Path(vendor)

    def require(path):
        if (
            not path.is_file()
            or not path.stat().st_size
            or vendor.resolve() not in path.resolve().parents
        ):
            raise RuntimeError("Missing or external vendor resource: " + str(path))
        return path

    def normalize(name):
        return name.replace("_", "").lower()

    require(vendor / "op_api/lib/libcust_opapi.so")
    covered = set()
    cpu_configs = sorted((vendor / "op_impl/cpu/config").glob("*.json"))
    cpu_count = 0
    for path in cpu_configs:
        declarations = read_json(require(path))
        for name, declaration in declarations.items():
            info = declaration.get("opInfo", {})
            library = info.get("kernelSo")
            if not library:
                raise RuntimeError("Missing AICPU kernelSo in " + str(path))
            if Path(library).name != library:
                raise RuntimeError("Invalid AICPU library name: " + library)
            matches = list((vendor / "op_impl/cpu").rglob(library))
            if len(matches) != 1:
                raise RuntimeError("Expected one AICPU library: " + library)
            require(matches[0])
            covered.add(normalize(name))
            cpu_count += 1
    if item.get("has_aicpu", False) != bool(cpu_count):
        raise RuntimeError("has_aicpu does not match installed AICPU declarations")

    kernel = vendor / "op_impl/ai_core/tbe/kernel"
    for op in item["ops"]:
        config = kernel / "config" / item["soc"] / (op + ".json")
        # AscendC template kernels use an _apt suffix in installed paths.
        if not config.exists():
            config = config.with_name(op + "_apt.json")
        if config.exists():
            read_json(require(config))
            binaries = sorted((kernel / item["soc"] / config.stem).glob("*.o"))
            if not binaries:
                raise RuntimeError("No AICore binaries for " + op)
            for binary in binaries:
                require(binary)
                read_json(require(binary.with_suffix(".json")))
            covered.add(normalize(op))
        if normalize(op) not in covered:
            raise RuntimeError("No installed AICore/AICPU implementation for " + op)


def _prepare_a3_int8(item, source, directory):
    """Backport only the verified arch22 kernels into this private checkout."""
    # CANN PR 20200: the 9.2 compiler needs an explicit int32 conversion.
    reader = source / (
        "attention/mixed_quant_sparse_flash_mla/op_kernel/arch22/"
        "mixed_quant_sparse_flash_mla_int8_csa_input.h"
    )
    data = reader.read_bytes()
    if hashlib.sha256(data).hexdigest() != (
        "ef77e736e65ba416407e933b997a0bdbb3c91194d45effaab879ba1fcbb68011"
    ):
        raise RuntimeError(f"Unexpected INT8 reader before CANN PR 20200: {reader}")
    for expr in (b"tokenStart", b"tokenStart + count - 1U"):
        data = data.replace(
            b"static_cast<float>(%s)" % expr,
            b"static_cast<float>(static_cast<int32_t>(%s))" % expr,
        )
    if hashlib.sha256(data).hexdigest() != (
        "603c6f85d99da1546fb1fd402905f313694521aabb1a783cd18d9209fa162fd7"
    ):
        raise RuntimeError(f"Unexpected INT8 reader after CANN PR 20200: {reader}")
    reader.write_bytes(data)

    # PR 19592 is not necessarily reachable from the cloned branch heads.
    fix = item["a3_int8_writer_commit"]
    writer = "attention/kv_compress_epilog/op_kernel/arch22/kv_compress_epilog_kernel_arch22.h"
    if not re.fullmatch(r"[0-9a-f]{40}", fix):
        raise ValueError("a3_int8_writer_commit must be a full SHA")
    if subprocess.call(["git", "cat-file", "-e", fix], cwd=source) != 0:
        run(
            ["git", "fetch", "--no-tags", "--depth=1", "origin", fix],
            directory / "fetch-writer.log",
            cwd=source,
        )
    blobs = subprocess.check_output(
        ["git", "rev-parse", "HEAD:" + writer, fix + ":" + writer],
        cwd=source,
        text=True,
    ).splitlines()
    if blobs != [
        "e017a1241ba856858c94d34507e345b1302f4570",
        "67d1e594765e54dba1c6b2b14c334c6a32115934",
    ]:
        raise RuntimeError(f"Unexpected INT8 writer blobs for CANN PR 19592: {blobs}")
    run(
        ["git", "restore", "--source=" + fix, "--worktree", "--", writer],
        directory / "restore-writer.log",
        cwd=source,
    )

    # The SDK loads custom AiCPU libraries by basename across all vendors.
    # Keep the linker output, OpDef defaults and installed declarations together.
    paths = [
        source / "cmake/symbol.cmake",
        source / "common/include/common/aicpu_op_def.h",
    ]
    paths.extend(
        source / "attention" / op / "op_kernel_aicpu" / (op + "_aicpu.json")
        for op in item["ops"]
        if op.endswith("_metadata")
    )
    for path in paths:
        original = b"libtransformer_aicpu_kernels.so"
        data = path.read_bytes()
        if data.count(original) != 1:
            raise RuntimeError(f"Unexpected AiCPU library declaration: {path}")
        path.write_bytes(data.replace(original, b"libsgl_dsv4_aicpu_kernels.so"))


def _isolate_mhc_pre_sinkhorn(source):
    """Give the bundled V2 its own OPP type and ACLNN symbols."""
    op = source / "mhc/mhc_pre_sinkhorn"

    def rename(text):
        changes = (
            (r"(?<!aclnn_)mhc_pre_sinkhorn(?!_backward|_v2)", "mhc_pre_sinkhorn_v2"),
            (r"(?<!aclnn)MhcPreSinkhorn(?!Backward|V2)", "MhcPreSinkhornV2"),
            (r"(?<!ACLNN_)MHC_PRE_SINKHORN(?!_BACKWARD|_V2)", "MHC_PRE_SINKHORN_V2"),
            (r"aclnn_mhc_pre_sinkhorn", "aclnn_sgl_mhc_pre_sinkhorn"),
            (r"aclnnMhcPreSinkhorn", "aclnnSglMhcPreSinkhorn"),
            (r"ACLNN_MHC_PRE_SINKHORN", "ACLNN_SGL_MHC_PRE_SINKHORN"),
        )
        for original, private in changes:
            text = re.sub(original, private, text)
        return text

    for path in sorted(op.rglob("*"), key=lambda path: len(path.parts), reverse=True):
        if path.is_file() and (
            path.suffix in (".cpp", ".h", ".py", ".json", ".ini")
            or path.name == "CMakeLists.txt"
        ):
            path.write_text(rename(path.read_text(encoding="utf-8")), encoding="utf-8")
        name = rename(path.name)
        if name != path.name:
            path.rename(path.with_name(name))
    op.rename(source / "experimental/mhc/mhc_pre_sinkhorn_v2")


def _isolate_megamoe(source):
    """Give the bundled MegaMoE its own OPP type and ACLNN symbols."""
    op = source / "mc2/mega_moe"

    def rename(text):
        changes = (
            (r"(?<!aclnn_)(?<!sgl_)mega_moe", "sgl_mega_moe"),
            (r"(?<!aclnn)(?<!Sgl)MegaMoe", "SglMegaMoe"),
            (r"aclnn_mega_moe", "aclnn_sgl_mega_moe"),
            (r"aclnnMegaMoe", "aclnnSglMegaMoe"),
        )
        for original, private in changes:
            text = re.sub(original, private, text)
        return text

    for path in sorted(op.rglob("*"), key=lambda path: len(path.parts), reverse=True):
        if path.is_file() and (
            path.suffix in (".cpp", ".h", ".hpp", ".py", ".json", ".ini")
            or path.name == "CMakeLists.txt"
        ):
            path.write_text(rename(path.read_text(encoding="utf-8")), encoding="utf-8")
        name = rename(path.name)
        if name != path.name:
            path.rename(path.with_name(name))
    op.rename(source / "mc2/sgl_mega_moe")

    dump_header = source / "mc2/common/utils/mc2_exception_dump.h"
    if dump_header.is_file():
        text = dump_header.read_text(encoding="utf-8")
        old = '{"MegaMoe", "Mc2MoeContext"}'
        new = '{"MegaMoe", "Mc2MoeContext"}, {"SglMegaMoe", "Mc2MoeContext"}'
        if old in text and '"SglMegaMoe"' not in text:
            dump_header.write_text(text.replace(old, new), encoding="utf-8")


def _torch_extension_ops(source, ops, *, experimental):
    """Return requested ops that upstream exposes with torch_extension bindings."""
    available = set()
    for category in source.iterdir():
        if (
            not category.is_dir()
            or category.name.startswith((".", "_"))
            or (category.name == "experimental") != experimental
        ):
            continue
        for child in category.iterdir():
            if not child.is_dir():
                continue
            if (child / "torch_extension").is_dir():
                available.add(child.name)
                continue
            for op in child.iterdir():
                if op.is_dir() and (op / "torch_extension").is_dir():
                    available.add(op.name)
    return [op for op in ops if op in available]


def _filter_torch_extension_command(source, item, command):
    if "--torch_extension" not in command:
        return command
    experimental = "--experimental" in command
    ops = _torch_extension_ops(source, item["ops"], experimental=experimental)
    if not ops:
        raise RuntimeError("No selected torch_extension bindings found upstream")
    return [
        "--ops=" + ",".join(ops) if argument.startswith("--ops=") else argument
        for argument in command
    ]


def build(item, source, directory):
    if "a3_int8_writer_commit" in item and item["arch_version"] == "2201":
        _prepare_a3_int8(item, source, directory)
    if "mhc_pre_sinkhorn_v2" in item["ops"]:
        _isolate_mhc_pre_sinkhorn(source)
    if "sgl_mega_moe" in item["ops"]:
        _isolate_megamoe(source)
    for index, command in enumerate(item["commands"]):
        command = _filter_torch_extension_command(source, item, command)
        run(command, directory / ("build-{}.log".format(index)), cwd=source)
    # The pinned 9.1 build.sh has no --torch_extension option.
    if item["python_bindings"] and not any(
        "--torch_extension" in command for command in item["commands"]
    ):
        run(
            [sys.executable, "setup.py", "bdist_wheel"],
            directory / "build-python.log",
            cwd=source / "torch_extension",
        )
    installers = list((source / "build_out").glob("*.run"))
    wheels = list((source / "torch_extension/dist").glob("*.whl"))
    if len(installers) != 1 or (item["python_bindings"] and len(wheels) != 1):
        raise RuntimeError("Expected one upstream .run and, if enabled, Python wheel")
    installed = directory / "installed"
    installed.mkdir()
    run(
        ["bash", installers[0], "--quiet", "--install-path=" + str(installed)],
        directory / "install.log",
        cwd=directory,
    )
    vendors = [path for path in (installed / "vendors").glob("*") if path.is_dir()]
    if len(vendors) != 1 or vendors[0].is_symlink():
        raise RuntimeError("Expected exactly one installed vendor directory")
    vendor = vendors[0]
    inspect_vendor(vendor, item)
    return dict(
        config=item,
        vendor=vendor,
        wheel=wheels[0] if item["python_bindings"] else None,
        license=source / item["license"],
    )


def stage(result, package):
    item = result["config"]
    vendor = result["vendor"]
    for path in vendor.rglob("*"):
        if path.is_symlink() and vendor.resolve() not in path.resolve().parents:
            raise RuntimeError("External vendor symlink: " + str(path))
    target = package / "_cann/vendors" / vendor.name
    if target.exists():
        raise RuntimeError("Duplicate vendor: " + str(target))
    shutil.copytree(vendor, target)
    # Installer-generated scripts embed the temporary absolute installation path.
    if (target / "bin").exists():
        shutil.rmtree(target / "bin")
    opapi_sonames = isolate_staged_opapis(package)
    if item["python_bindings"]:
        stage_python(result["wheel"], item, package)
    licenses = package / "_third_party/licenses" / item["name"]
    licenses.mkdir(parents=True)
    shutil.copy2(result["license"], licenses / "LICENSE")
    hashes = {
        p.relative_to(target).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in target.rglob("*")
        if p.is_file()
    }
    return dict(
        item,
        vendor_directory=vendor.name,
        files=hashes,
        binding="upstream_jit" if item["python_bindings"] else "vendor_only",
        opapi_soname=opapi_sonames[vendor.name],
    )
