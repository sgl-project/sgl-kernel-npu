"""Runtime validation for pinned third-party Python package dependencies."""

import importlib.metadata
import json
import pathlib
import re
import sys
import warnings

_CLAUSE_PATTERN = re.compile(r"^\s*(==|!=|>=|<=|>|<|~=)\s*([^\s,]+)\s*$")


def _parse_version_tuple(version_str):
    """Best-effort numeric version tuple parser used when packaging is unavailable."""
    base = version_str.split("+", 1)[0].strip()
    match = re.match(r"^(\d+(?:\.\d+)*)", base)
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _compare_tuples(lhs, rhs):
    width = max(len(lhs), len(rhs))
    padded_lhs = lhs + (0,) * (width - len(lhs))
    padded_rhs = rhs + (0,) * (width - len(rhs))
    if padded_lhs < padded_rhs:
        return -1
    if padded_lhs > padded_rhs:
        return 1
    return 0


def _fallback_version_matches(installed, spec):
    installed_tuple = _parse_version_tuple(installed)
    installed_base = installed.split("+", 1)[0].strip()
    for raw_clause in spec.split(","):
        clause = raw_clause.strip()
        if not clause:
            continue
        match = _CLAUSE_PATTERN.match(clause)
        if not match:
            raise ValueError("Invalid version specifier clause: " + clause)
        operator, target = match.groups()
        target_base = target.split("+", 1)[0].strip()
        if operator == "==" and target_base.endswith(".*"):
            prefix = target_base[:-2]
            if not (
                installed_base == prefix or installed_base.startswith(prefix + ".")
            ):
                return False
            continue
        target_tuple = _parse_version_tuple(target_base)
        if installed_tuple is None or target_tuple is None:
            if operator == "==":
                if installed_base != target_base:
                    return False
            elif operator == "!=":
                if installed_base == target_base:
                    return False
            else:
                return False
            continue
        cmp = _compare_tuples(installed_tuple, target_tuple)
        if operator == "==" and cmp != 0:
            return False
        if operator == "!=" and cmp == 0:
            return False
        if operator == ">=" and cmp < 0:
            return False
        if operator == "<=" and cmp > 0:
            return False
        if operator == ">" and cmp <= 0:
            return False
        if operator == "<" and cmp >= 0:
            return False
        if operator == "~=":
            if len(target_tuple) < 2:
                if cmp < 0:
                    return False
            else:
                upper = target_tuple[:-2] + (target_tuple[-2] + 1,)
                if cmp < 0 or _compare_tuples(installed_tuple, upper) >= 0:
                    return False
    return True


def version_matches(installed, spec):
    """Return True if an installed version satisfies a PEP 440 version specifier."""
    try:
        from packaging.specifiers import InvalidSpecifier, SpecifierSet
        from packaging.version import InvalidVersion, Version
    except ImportError:
        return _fallback_version_matches(installed, spec)

    try:
        specifier = SpecifierSet(spec)
    except InvalidSpecifier:
        return _fallback_version_matches(installed, spec)
    try:
        parsed = Version(installed)
    except InvalidVersion:
        return _fallback_version_matches(installed, spec)
    return parsed in specifier


def _get_installed_version(package, import_name=None):
    candidates = [package, package.replace("-", "_"), package.replace("_", "-")]
    if import_name:
        candidates.append(import_name)
    for candidate in dict.fromkeys(candidates):
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _format_warning(issues, manifest):
    context_parts = []
    cann_version = manifest.get("cann_version")
    arch_version = manifest.get("arch_version")
    if cann_version:
        context_parts.append("CANN " + str(cann_version))
    if arch_version:
        context_parts.append("arch " + str(arch_version))
    context = " ({})".format(", ".join(context_parts)) if context_parts else ""
    lines = [
        "sgl_kernel_npu detected Python dependency mismatch{}.".format(context),
        "Affected operators may fail to load or raise runtime errors:",
    ]
    for issue in issues:
        detail = (
            "not installed, expected {}".format(issue["spec"])
            if issue["status"] == "missing"
            else "installed {}, expected {}".format(issue["installed"], issue["spec"])
        )
        lines.append("  - {}: {}".format(issue["package"], detail))
        description = issue.get("description")
        if description:
            lines.append("      {}".format(description))
    return "\n".join(lines)


def check_python_dependencies(
    manifest,
    *,
    emit_warning=True,
    include_non_import=False,
    version_getter=None,
):
    """Validate Python dependencies declared in a build manifest."""
    if not isinstance(manifest, dict):
        return []
    dependencies = manifest.get("python_dependencies")
    if not isinstance(dependencies, dict) or not dependencies:
        return []

    get_version = version_getter or _get_installed_version
    issues = []
    for package, rule in sorted(dependencies.items()):
        if not isinstance(rule, dict):
            continue
        if not include_non_import and not rule.get("check_on_import", True):
            continue
        spec = rule.get("spec")
        if not isinstance(spec, str) or not spec.strip():
            continue
        installed = get_version(package, rule.get("import_name"))
        if installed is None:
            if rule.get("warn_if_missing", True):
                issues.append(
                    {
                        "package": package,
                        "status": "missing",
                        "installed": None,
                        "spec": spec,
                        "description": rule.get("description", ""),
                    }
                )
            continue
        if not version_matches(installed, spec):
            issues.append(
                {
                    "package": package,
                    "status": "mismatch",
                    "installed": installed,
                    "spec": spec,
                    "description": rule.get("description", ""),
                }
            )

    if issues and emit_warning:
        warnings.warn(_format_warning(issues, manifest), UserWarning, stacklevel=2)
    return issues


def _load_installed_manifest():
    path = pathlib.Path(__file__).resolve().parent / "_build_manifest.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None):
    manifest = _load_installed_manifest()
    issues = check_python_dependencies(
        manifest, emit_warning=False, include_non_import=True
    )
    if not issues:
        print("OK: all pinned Python dependencies match.")
        return 0
    print(_format_warning(issues, manifest), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
