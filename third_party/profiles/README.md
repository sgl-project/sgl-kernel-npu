# Third-Party Profiles

This directory stores per-CANN-release third-party configurations under `cann-<X.Y.Z>/` (for example, `cann-9.1.0/`, `cann-9.2.0/`, `cann-9.3.0/`).

During a wheel build, `setup.py` detects the installed CANN SDK version (normalizing prerelease suffixes such as `9.3.0-beta.2` to `9.3.0`) and reads the matching `cann-<X.Y.Z>/` directory.

Each release directory can contain two kinds of JSON files:

1. **Operator build profiles** (e.g., `ops_transformer.json`, `ops_transformer_dsv4.json`, `cann_recipes_infer.json`): pin upstream C++/AscendC operator repositories, commits, build commands, and per-architecture operator lists.
2. **Runtime Python dependency manifest** (`python_deps.json`): pins third-party Python package version requirements that drive both wheel packaging (`install_requires` / `extras_require`) and import-time validation via `sgl_kernel_npu/_build_manifest.json`.

`python_deps.json` is a reserved filename and is ignored by `--third-party` operator build planning.

---

## `python_deps.json` Schema Reference

Example (`cann-9.2.0/python_deps.json`):

```json
{
  "_comment": "Pinned Python runtime dependencies for CANN 9.2.0. Required entries are also emitted into wheel install_requires and checked on import of sgl_kernel_npu.",
  "schema_version": 1,
  "dependencies": {
    "cannbot-dsl": {
      "spec": "==0.8.0",
      "import_name": "cannbotdsl",
      "arch": ["arch35"],
      "install": "required",
      "check_on_import": true,
      "warn_if_missing": true,
      "description": "Required by arch35 *_dsl operators (attention/indexer DSL backends). Install a compatible version, e.g. pip install 'cannbot-dsl==0.8.0'."
    },
    "triton-ascend": {
      "spec": "==3.6.0.post3",
      "arch": ["arch22", "arch35"],
      "install": "required",
      "check_on_import": true,
      "warn_if_missing": true,
      "description": "Required by Triton-Ascend kernels across attention, norm, MoE, and sampling operators. Install a compatible version, e.g. pip install 'triton-ascend==3.6.0.post3'."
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
| `spec` | Yes* | `string` | — | PEP 440 version specifier (supports `==`, `!=`, `>=`, `<=`, `>`, `<`, `~=`, wildcards like `==0.8.*`, and comma-separated clauses like `>=0.8.0,<0.9.0`). *May be omitted at the top level if every applicable architecture defines `spec` under `by_arch`. |
| `import_name` | No | `string` | `null` | Python module import name when it differs from the distribution name (for example, distribution `cannbot-dsl` vs. import `cannbotdsl`). Used as a fallback lookup name in `importlib.metadata.version()` and for readability. Do not set this to a different distribution's name (such as `"triton"` for `"triton-ascend"`). |
| `arch` | No | `list[string]` | All architectures | Target architectures to which this dependency applies (`"arch22"` for `--arch-version 2201`, `"arch35"` for `--arch-version 3510`). Entries that do not match the build architecture are filtered out at wheel build time so wheels for other architectures neither declare nor warn on unrelated packages. Omit to apply to all architectures. |
| `install` | No | `string` | `"none"` | Controls how the dependency is emitted into wheel metadata: `"required"` adds `<package><spec>` to `install_requires` (auto-installed by `pip install <wheel>`, skipped by `--no-deps`); `"optional"` adds it to `extras_require[extra]` (and aggregated `extras_require["all"]`); `"none"` keeps it out of wheel metadata and only uses it for runtime validation (suitable for packages hosted outside default PyPI). `torch` and `torch_npu` are pinned automatically by the build and cannot use `"required"` or `"optional"`. |
| `extra` | Conditional | `string` | `null` | Extra group name (matching `[a-z][a-z0-9_-]*`, excluding `"all"`). Required when `install` is `"optional"` and disallowed otherwise. |
| `check_on_import` | No | `boolean` | `true` | Whether to validate this dependency automatically on `import sgl_kernel_npu`. Set to `false` to disable automatic import-time validation for an entry. |
| `warn_if_missing` | No | `boolean` | `true` | Controls behavior when the package is not installed in the Python environment. If `true`, emit a `UserWarning` when missing or mismatched; if `false`, stay silent when missing and warn only when an installed version violates `spec`. |
| `description` | No | `string` | `""` | Human-readable detail printed under the package entry in the warning message (e.g., affected operators and recommended installation/upgrade guidance). |
| `urls` | No | `object` | `null` | Optional direct wheel URL mapping for temporary or non-PyPI packages. Allowed keys are `"cp<XY>-aarch64"`, `"cp<XY>-x86_64"`, `"aarch64"`, `"x86_64"`, or `"any"` (resolved in that priority order for the wheel build's Python tag and CPU architecture). URL values must start with `http://` or `https://` and may use `{pytag}` (e.g. `cp312`) and `{arch}` (e.g. `aarch64`) placeholders. When set alongside `install: "required"` or `"optional"`, the wheel emits a PEP 508 direct URL requirement (`<package> @ <url>`). Note: wheels with direct URL requirements are intended for direct `.whl` / GitHub Release distribution and cannot be uploaded to PyPI. |
| `by_arch` | No | `object` | `null` | Optional per-architecture override map keyed by `"arch22"` and/or `"arch35"`. Each value is a partial entry object merged onto the base fields when resolving for that architecture (e.g., to pin different `spec`, `urls`, `install`, `extra`, or `description` between A3 and A5). Set a field to `null` inside `by_arch` to clear an inherited optional field such as `urls` or `extra`. Keys in `by_arch` must be a subset of `arch` when `arch` is specified, and nested `arch`/`by_arch` keys are disallowed. |

---

## Packaging & Runtime Validation Behavior

1. **Build time**: `setup.py` resolves `python_deps.json` for the detected CANN release and target architecture, embeds the filtered rules into `sgl_kernel_npu/_build_manifest.json`, and emits entries with `install: "required"` / `"optional"` into the wheel's `install_requires` / `extras_require`.
2. **Install time**:
   - `pip install sgl_kernel_npu-*.whl` installs `sgl_kernel_npu` together with all `install: "required"` dependencies for that wheel's CANN release and architecture.
   - `pip install 'sgl_kernel_npu-*.whl[<extra>]'` (or `[all]`) additionally installs optional dependencies declared under that extra.
   - `pip install --no-deps sgl_kernel_npu-*.whl` installs only `sgl_kernel_npu`.
3. **Import time**: `import sgl_kernel_npu` validates all entries with `check_on_import: true` via `sgl_kernel_npu._dep_check` and emits a `UserWarning` if any dependency is missing (when `warn_if_missing: true`) or has a version mismatch.

### Example: Temporary / Non-PyPI Wheel via `urls`

```json
"example-temp-pkg": {
  "spec": "==1.0.0",
  "arch": ["arch22", "arch35"],
  "install": "required",
  "urls": {
    "aarch64": "https://example.com/wheels/example_temp_pkg-1.0.0-{pytag}-{pytag}-linux_{arch}.whl",
    "x86_64": "https://example.com/wheels/example_temp_pkg-1.0.0-{pytag}-{pytag}-linux_{arch}.whl"
  },
  "check_on_import": true,
  "warn_if_missing": true,
  "description": "Example temporary wheel not yet published on PyPI."
}
```

### Example: Different Versions or Sources on `arch22` vs `arch35` via `by_arch`

```json
"example-pkg": {
  "arch": ["arch22", "arch35"],
  "install": "required",
  "check_on_import": true,
  "warn_if_missing": true,
  "by_arch": {
    "arch22": {
      "spec": "==1.0.0",
      "urls": {
        "aarch64": "https://example.com/wheels/example_pkg-1.0.0-{pytag}-{pytag}-linux_{arch}.whl"
      }
    },
    "arch35": {
      "spec": "==2.0.0"
    }
  }
}
```
