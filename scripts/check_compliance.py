"""Compliance verifier for `zero_zoo`, snapshots, and 17-repo zero-JSON/YAML DAG."""

from __future__ import annotations

import ast
import importlib.resources
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import ml_ecosystem_snapshots
import ml_switcheroo_types
import zero_chex
import zero_flax
import zero_grain
import zero_jax
import zero_keras
import zero_mlx
import zero_optax
import zero_orbax
import zero_pax
import zero_tensorflow
import zero_torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import zero_zoo

SnapshotCandidateSpec = str | tuple[str, ...]
SnapshotPinSpec = tuple[str, str, str, SnapshotCandidateSpec]

ECOSYSTEM_SNAPSHOT_PINS: tuple[SnapshotPinSpec, ...] = (
    (
        "ml-switcheroo-types",
        ml_switcheroo_types.__version__,
        "0.0.2",
        "switcheroo_types_v0.0.2.json",
    ),
    (
        "ml-ecosystem-snapshots",
        ml_ecosystem_snapshots.__version__,
        "0.0.11",
        "switcheroo_custom_v0.0.11.json",
    ),
    (
        "zero-jax",
        zero_jax.__version__,
        "0.12.2",
        ("jax_v0.12.2.json", "jax_v0.12.1.json"),
    ),
    ("zero-flax", zero_flax.__version__, "0.12.12", "flax_nnx_v0.12.12.json"),
    ("zero-pax", zero_pax.__version__, "1.4.0", "pax_v1.4.0.json"),
    ("zero-pytorch", zero_torch.__version__, "2.16.0", "torch_v2.16.0_cpu.json"),
    ("zero-keras", zero_keras.__version__, "3.16.0", "keras_v3.16.0.json"),
    (
        "zero-tensorflow",
        zero_tensorflow.__version__,
        "2.22.0",
        ("tensorflow_v2.22.1.json", "tensorflow_v2.22.0.json"),
    ),
    ("zero-mlx", zero_mlx.__version__, "0.33.0", "mlx_v0.33.0.json"),
    ("zero-chex", zero_chex.__version__, "0.1.92", "chex_v0.1.92.json"),
    ("zero-optax", zero_optax.__version__, "0.2.9", "optax_v0.2.9.json"),
    (
        "zero-orbax",
        zero_orbax.__version__,
        "0.12.13",
        "orbax_checkpoint_v0.12.13.json",
    ),
    ("zero-grain", zero_grain.__version__, "0.2.19", "grain_v0.2.19.json"),
)

STRICT_ZERO_DATA_REPOS: tuple[str, ...] = (
    "ml-switcheroo-types",
    "ml-switcheroo-ir",
    "zero-jax",
    "zero-keras",
    "zero-mlx",
    "zero-pytorch",
    "zero-chex",
    "zero-tensorflow",
    "zero-optax",
    "zero-orbax",
    "zero-flax",
    "zero-grain",
    "zero-pax",
    "zero-zoo",
)

SCOPED_ZERO_DATA_REPOS: tuple[str, ...] = (
    "ml-switcheroo-compiler",
    "ml-switcheroo",
)

_IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
    }
)

_IGNORED_FILE_NAMES: frozenset[str] = frozenset({"coverage.json"})

_DATA_SUFFIXES: frozenset[str] = frozenset({".json", ".yaml", ".yml"})

_TIER2_PLUS_PREFIXES: tuple[str, ...] = (
    "ml_switcheroo_ir",
    "ml_switcheroo_compiler",
    "zero_",
)


def _is_data_file_name(name: str) -> bool:
    """Return whether `name` has a `.json`, `.yaml`, or `.yml` data extension.

    Args:
        name: Basename of the candidate filesystem entry.

    Returns:
        `True` if `name` is a JSON or YAML file; `False` otherwise.
    """
    lower = name.lower()
    return any(lower.endswith(sfx) or f"{sfx}." in lower for sfx in _DATA_SUFFIXES)


def _scan_disallowed_data_files(
    root: Path,
    *,
    allow_ci_configs: bool,
) -> list[Path]:
    """Recursively find disallowed `.json`/`.yaml`/`.yml` files under `root`.

    Args:
        root: Directory root to walk.
        allow_ci_configs: Whether `.pre-commit-config.yaml` and
            `.github/workflows/*.yml` are permitted relative to `root`.

    Returns:
        Sorted list of offending file paths.
    """
    offending: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        for entry in sorted(current.iterdir()):
            if (
                entry.name in _IGNORED_DIR_NAMES
                or entry.name in _IGNORED_FILE_NAMES
                or entry.name.endswith(".egg-info")
            ):
                continue
            if entry.is_dir():
                stack.append(entry)
            elif _is_data_file_name(entry.name):
                rel = entry.relative_to(root).as_posix()
                is_allowed_ci = allow_ci_configs and (
                    rel == ".pre-commit-config.yaml"
                    or (
                        rel.startswith(".github/workflows/")
                        and (rel.endswith(".yml") or rel.endswith(".yaml"))
                    )
                )
                if not is_allowed_ci:
                    offending.append(entry)
    return sorted(offending)


def _is_tier2_plus_module(module_name: str) -> bool:
    """Return whether `module_name` belongs to Tier 2+ (`ir`, `compiler`, `zero_*`).

    Args:
        module_name: Dotted module path from an `import` or `from ... import` node.

    Returns:
        `True` when `module_name` targets a Tier 2+ package; `False` otherwise.
    """
    top = module_name.split(".")[0]
    if top == "ml_switcheroo":
        return True
    return any(top.startswith(prefix) for prefix in _TIER2_PLUS_PREFIXES)


def _audit_snapshots_package_tree(snapshots_pkg_dir: Path) -> list[str]:
    """Verify format boundaries and Tier-1 DAG isolation inside `snapshots_pkg_dir`.

    Args:
        snapshots_pkg_dir: Path to `src/ml_ecosystem_snapshots`.

    Returns:
        List of format-boundary or upward-dependency violation messages.
    """
    errors: list[str] = []
    odl_dir = snapshots_pkg_dir / "odl"
    for candidate in sorted(snapshots_pkg_dir.rglob("*")):
        if not candidate.is_file():
            continue
        suffix = candidate.suffix.lower()
        in_odl = odl_dir in candidate.parents
        if suffix in (".yaml", ".yml") and not in_odl:
            errors.append(f"Non-ODL YAML file in snapshots: {candidate}.")
        elif suffix == ".json" and in_odl:
            errors.append(f"JSON file inside ODL YAML directory: {candidate}.")
        elif suffix == ".py" and candidate.name != "ir.py":
            tree = ast.parse(
                candidate.read_text(encoding="utf-8"),
                filename=str(candidate),
            )
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if _is_tier2_plus_module(alias.name):
                            errors.append(
                                f"{candidate}:{node.lineno}: Upward Tier-2+ import "
                                f"'{alias.name}'."
                            )
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.level == 0
                    and node.module is not None
                    and _is_tier2_plus_module(node.module)
                ):
                    errors.append(
                        f"{candidate}:{node.lineno}: Upward Tier-2+ import "
                        f"'{node.module}'."
                    )
    return errors


def audit_ecosystem_zero_json_yaml_and_dag(
    workspace_parent: Path,
) -> list[str]:
    """Audit all present ecosystem repositories under `workspace_parent`.

    Verifies:
    1. Every present repo in `STRICT_ZERO_DATA_REPOS` contains zero `.json`/`.yaml`
       files outside `.github/workflows/*.yml` and `.pre-commit-config.yaml`.
    2. Every present repo in `SCOPED_ZERO_DATA_REPOS` contains zero `.json`/`.yaml`
       files under `src/`, `scripts/`, `tests/`, and `tests_js/`.
    3. `ml-ecosystem-snapshots` stores YAML exclusively under `odl/`, JSON for all
       snapshots/catalogs/compiler manifests, and has zero runtime Tier-2+ imports.

    Args:
        workspace_parent: Parent directory containing sibling repository checkouts.

    Returns:
        List of violation strings across all discovered repositories.
    """
    errors: list[str] = []
    for repo_name in STRICT_ZERO_DATA_REPOS:
        repo_dir = workspace_parent / repo_name
        if repo_dir.is_dir():
            for bad in _scan_disallowed_data_files(repo_dir, allow_ci_configs=True):
                errors.append(f"{repo_name}: disallowed data file {bad}.")

    for repo_name in SCOPED_ZERO_DATA_REPOS:
        repo_dir = workspace_parent / repo_name
        if repo_dir.is_dir():
            for sub in ("src", "scripts", "tests", "tests_js"):
                sub_dir = repo_dir / sub
                if sub_dir.is_dir():
                    for bad in _scan_disallowed_data_files(
                        sub_dir,
                        allow_ci_configs=False,
                    ):
                        errors.append(f"{repo_name}/{sub}: disallowed data file {bad}.")

    snapshots_pkg = (
        workspace_parent / "ml-ecosystem-snapshots" / "src" / "ml_ecosystem_snapshots"
    )
    if snapshots_pkg.is_dir():
        errors.extend(_audit_snapshots_package_tree(snapshots_pkg))
    return errors


def verify_ecosystem_snapshots_conformance(
    snapshots_dir: Path | None = None,
    pins: Sequence[SnapshotPinSpec] = ECOSYSTEM_SNAPSHOT_PINS,
    expected_zoo_version: str = "0.2.0",
) -> list[str]:
    """Verify `zero_zoo` and frontend versions match `ml-ecosystem-snapshots` files.

    Args:
        snapshots_dir: Optional override directory containing snapshot `.json` files.
        pins: Sequence of `(package, actual_version, expected_version, filename)`.
        expected_zoo_version: Target `zero_zoo.__version__` string.

    Returns:
        List of version or snapshot conformance error strings (empty when compliant).
    """
    resolved_dir = (
        snapshots_dir
        if snapshots_dir is not None
        else Path(
            str(
                importlib.resources.files("ml_ecosystem_snapshots").joinpath(
                    "snapshots"
                )
            )
        )
    )
    errors: list[str] = []
    if zero_zoo.__version__ != expected_zoo_version:
        errors.append(
            f"zero_zoo.__version__ mismatch: expected {expected_zoo_version!r}, "
            f"got {zero_zoo.__version__!r}."
        )
    for pkg_name, actual_ver, expected_ver, snap_spec in pins:
        if actual_ver != expected_ver:
            errors.append(
                f"{pkg_name} version mismatch: expected {expected_ver!r}, "
                f"got {actual_ver!r}."
            )
        candidates: tuple[str, ...] = (
            (snap_spec,) if isinstance(snap_spec, str) else snap_spec
        )
        if not any((resolved_dir / name).is_file() for name in candidates):
            errors.append(
                f"Missing snapshot artifact for {pkg_name}: "
                f"{resolved_dir / candidates[0]}."
            )
    return errors


def check_compliance(
    plan_path: Path = Path("SEMANTIC_PLAN.md"),
    todo_path: Path = Path("TODO_PLAN.md"),
    snapshots_dir: Path | None = None,
) -> int:
    """Verify public `zero_zoo` exports, plan files, and ecosystem snapshot pins.

    Args:
        plan_path: Path to `SEMANTIC_PLAN.md`.
        todo_path: Path to `TODO_PLAN.md` or `TODO.md`.
        snapshots_dir: Optional override directory for bundled snapshot files.

    Returns:
        `0` if compliant; `1` if snapshot pins, `todo_path`, or exports fail.
    """
    snap_errors = verify_ecosystem_snapshots_conformance(snapshots_dir=snapshots_dir)
    if snap_errors:
        for err in snap_errors:
            print(err)
        return 1

    runtime_exports = set(zero_zoo.__all__)
    if todo_path.exists():
        todo_text = todo_path.read_text(encoding="utf-8")
        if len(todo_text.strip()) == 0:
            return 1

    if not plan_path.exists():
        print("Compliance Check Passed (ecosystem snapshots verified)!")
        return 0

    content = plan_path.read_text(encoding="utf-8")
    init_text = Path("src/zero_zoo/__init__.py").read_text(encoding="utf-8")
    exported = set(re.findall(r'"([A-Za-z0-9_]+)"', init_text)) & runtime_exports
    required_symbols = re.findall(r"`([a-zA-Z_][a-zA-Z0-9_]*)`", content)

    missing = [sym for sym in required_symbols if sym not in exported]
    if missing:
        print(f"Missing exports: {missing}")
        return 1

    print("Compliance Check Passed!")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the compliance check script.

    Args:
        argv: Optional CLI arguments (`[plan_path, todo_path]`).

    Returns:
        Exit status code (`0` on success, `1` on failure).
    """
    args = list(argv) if argv is not None else []
    plan_path = Path(args[0]) if len(args) >= 1 else Path("SEMANTIC_PLAN.md")
    todo_path = Path(args[1]) if len(args) >= 2 else Path("TODO_PLAN.md")
    return check_compliance(plan_path=plan_path, todo_path=todo_path)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or None))
