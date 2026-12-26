"""Runtime validation for pinned third-party Python package dependencies."""

import importlib.metadata
import re
import warnings

_CLAUSE_PATTERN = re.compile(r"^\s*(==|!=|>=|<=|>|<|~=)\s*([^\s,]+)\s*$")
_PEP440_PATTERN = re.compile(
    r"^\s*(?:(?P<epoch>\d+)!)?"
    r"(?P<release>\d+(?:\.\d+)*)"
    r"(?:[._-]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[._-]?(?P<pre_n>\d*))?"
    r"(?:(?:-(?P<post_n1>\d+))|(?:[._-]?(?P<post_l>post|rev|r)[._-]?(?P<post_n2>\d*)))?"
    r"(?:[._-]?dev(?P<dev_n>\d*))?\s*$",
    re.IGNORECASE,
)
_PRE_RANK = {
    "a": 0,
    "alpha": 0,
    "b": 1,
    "beta": 1,
    "c": 2,
    "rc": 2,
    "pre": 2,
    "preview": 2,
}


def _parse_pep440(version_str):
    """Parse a PEP 440 version into (release, sort_key) without packaging."""
    base = version_str.split("+", 1)[0].strip()
    match = _PEP440_PATTERN.match(base)
    if not match:
        return None
    epoch = int(match.group("epoch") or 0)
    release = tuple(int(part) for part in match.group("release").split("."))
    norm_release = release
    while len(norm_release) > 1 and norm_release[-1] == 0:
        norm_release = norm_release[:-1]

    pre_l = match.group("pre_l")
    post_n1 = match.group("post_n1")
    post_l = match.group("post_l")
    dev_n = match.group("dev_n")

    has_pre = pre_l is not None
    has_post = post_n1 is not None or post_l is not None
    has_dev = dev_n is not None

    pre_rank = _PRE_RANK[pre_l.lower()] if has_pre else 0
    pre_num = int(match.group("pre_n") or 0) if has_pre else 0
    post_num = (
        int(post_n1 if post_n1 is not None else (match.group("post_n2") or 0))
        if has_post
        else 0
    )
    dev_num = int(dev_n or 0) if has_dev else 0

    if not has_pre and not has_post and has_dev:
        primary = -2
        post_flag = 0
        dev_flag = 0
    elif has_pre:
        primary = -1
        post_flag = 1 if has_post else 0
        dev_flag = -1 if has_dev else 0
    elif has_post:
        primary = 1
        post_flag = 1
        dev_flag = -1 if has_dev else 0
    else:
        primary = 0
        post_flag = 0
        dev_flag = 0

    key = (
        epoch,
        norm_release,
        primary,
        pre_rank,
        pre_num,
        post_flag,
        post_num,
        dev_flag,
        dev_num,
    )
    return release, key


def _release_prefix_matches(installed_parsed, prefix_release, epoch):
    installed_release, installed_key = installed_parsed
    if installed_key[0] != epoch:
        return False
    width = len(prefix_release)
    padded = installed_release + (0,) * max(0, width - len(installed_release))
    return padded[:width] == prefix_release


def _wildcard_matches(installed_base, installed_parsed, prefix):
    prefix_parsed = _parse_pep440(prefix)
    if installed_parsed is not None and prefix_parsed is not None:
        prefix_release, prefix_key = prefix_parsed
        return _release_prefix_matches(installed_parsed, prefix_release, prefix_key[0])
    return installed_base == prefix or installed_base.startswith(prefix + ".")


def _fallback_version_matches(installed, spec):
    installed_base = installed.split("+", 1)[0].strip()
    installed_parsed = _parse_pep440(installed_base)
    for raw_clause in spec.split(","):
        clause = raw_clause.strip()
        if not clause:
            continue
        match = _CLAUSE_PATTERN.match(clause)
        if not match:
            raise ValueError("Invalid version specifier clause: " + clause)
        operator, target = match.groups()
        target_base = target.split("+", 1)[0].strip()
        if target_base.endswith(".*"):
            if operator not in ("==", "!="):
                raise ValueError("Wildcard is only valid with == or !=: " + clause)
            matched = _wildcard_matches(
                installed_base, installed_parsed, target_base[:-2]
            )
            if operator == "==" and not matched:
                return False
            if operator == "!=" and matched:
                return False
            continue
        target_parsed = _parse_pep440(target_base)
        if installed_parsed is None or target_parsed is None:
            if operator == "==":
                if installed_base != target_base:
                    return False
            elif operator == "!=":
                if installed_base == target_base:
                    return False
            else:
                return False
            continue
        _, installed_key = installed_parsed
        target_release, target_key = target_parsed
        if operator == "==" and installed_key != target_key:
            return False
        if operator == "!=" and installed_key == target_key:
            return False
        if operator == ">=" and installed_key < target_key:
            return False
        if operator == "<=" and installed_key > target_key:
            return False
        if operator == ">" and installed_key <= target_key:
            return False
        if operator == "<" and installed_key >= target_key:
            return False
        if operator == "~=":
            if len(target_release) < 2:
                raise ValueError("~= requires at least two release segments: " + clause)
            if installed_key < target_key or not _release_prefix_matches(
                installed_parsed, target_release[:-1], target_key[0]
            ):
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
        try:
            matched = version_matches(installed, spec)
        except ValueError:
            if emit_warning:
                warnings.warn(
                    "sgl_kernel_npu ignored invalid Python dependency specifier "
                    "for {}: {!r}".format(package, spec),
                    UserWarning,
                    stacklevel=2,
                )
            continue
        if not matched:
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
