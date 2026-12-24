# Third-Party Profiles

This directory stores per-CANN-release third-party configurations under `cann-<X.Y.Z>/` (for example, `cann-9.1.0/`, `cann-9.2.0/`, `cann-9.3.0/`).

During a wheel build, `setup.py` detects the installed CANN SDK version (normalizing prerelease suffixes such as `9.3.0-beta.2` to `9.3.0`) and reads the matching `cann-<X.Y.Z>/` directory.

Each release directory can contain two kinds of JSON files:

1. **Operator build profiles** (e.g., `ops_transformer.json`, `ops_transformer_dsv4.json`, `cann_recipes_infer.json`): pin upstream C++/AscendC operator repositories, commits, build commands, and per-architecture operator lists.
2. **Runtime Python dependency manifest** (`python_deps.json`): pins third-party Python package version requirements that are embedded into the wheel's `_build_manifest.json` and validated when `sgl_kernel_npu` is imported.

`python_deps.json` is a reserved filename and is ignored by `--third-party` operator build planning.

---

## `python_deps.json` Schema Reference

Example (`cann-9.2.0/python_deps.json`):

```json
{
  "_comment": "Pinned Python runtime dependencies for CANN 9.2.0. Checked on import of sgl_kernel_npu.",
  "schema_version": 1,
  "dependencies": {
    "cannbot-dsl": {
      "spec": "==0.8.0",
      "import_name": "cannbotdsl",
      "arch": ["arch35"],
      "check_on_import": true,
      "warn_if_missing": true,
      "description": "Required by arch35 *_dsl operators (attention/indexer DSL backends). Install a compatible version, e.g. pip install 'cannbot-dsl==0.8.0'."
    }
  }
}
```

### Top-Level Fields

| Field | Required | Type | Description |
| :--- | :--- | :--- | :--- |
| `_comment` | No | `string` | Human-readable note. Ignored by the build resolver and not written into `_build_manifest.json`. |
| `schema_version` | Yes | `integer` | Configuration schema version. Must be `1`. |
| `dependencies` | Yes | `object` | Mapping from Python distribution name (as used by `pip`, e.g. `"cannbot-dsl"`) to its dependency rule object. Use `{}` when a CANN release has no pinned Python dependencies. |

### Per-Dependency Entry Fields

Each key under `dependencies` is the Python distribution name queried via `importlib.metadata.version()`. Its value is an object with the following fields:

| Field | Required | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `spec` | Yes | `string` | — | PEP 440 version specifier (supports `==`, `!=`, `>=`, `<=`, `>`, `<`, `~=`, wildcards like `==0.8.*`, and comma-separated clauses like `>=0.8.0,<0.9.0`). |
| `import_name` | No | `string` | `null` | Python module import name when it differs from the distribution name (for example, distribution `cannbot-dsl` vs. import `cannbotdsl`). Used as a fallback lookup name in `importlib.metadata.version()` and for readability. |
| `arch` | No | `list[string]` | All architectures | Target architectures to which this dependency applies (`"arch22"` for `--arch-version 2201`, `"arch35"` for `--arch-version 3510`). Entries that do not match the build architecture are filtered out at wheel build time so wheels for other architectures do not emit unrelated warnings. Omit to apply to all architectures. |
| `check_on_import` | No | `boolean` | `true` | Whether to validate this dependency automatically on `import sgl_kernel_npu`. Entries with `false` are skipped on import but still checked by the manual diagnostic command. |
| `warn_if_missing` | No | `boolean` | `true` | Controls behavior when the package is not installed in the Python environment. If `true`, emit a `UserWarning` when missing or mismatched; if `false`, stay silent when missing and warn only when an installed version violates `spec`. |
| `description` | No | `string` | `""` | Human-readable detail printed under the package entry in the warning message (e.g., affected operators and recommended installation/upgrade guidance). |
| `urls` | No | `object` | `null` | Optional architecture-to-URL string mapping (e.g., `{"aarch64": "...", "x86_64": "..."}`) reserved for external/CI installers of non-PyPI wheels. Validated at build time, but omitted from the wheel's `_build_manifest.json`. |

---

## Runtime Validation Behavior

1. **Build time**: `setup.py` resolves `python_deps.json` for the detected CANN release and target architecture, then embeds the filtered rules into `sgl_kernel_npu/_build_manifest.json`.
2. **Import time**: `import sgl_kernel_npu` validates all entries with `check_on_import: true` via `sgl_kernel_npu._dep_check` and emits a `UserWarning` if any dependency is missing (when `warn_if_missing: true`) or has a version mismatch.
3. **Manual check**: Run the built-in diagnostic command to inspect all entries (including those with `check_on_import: false`):

```bash
python3 -m sgl_kernel_npu._dep_check
```
