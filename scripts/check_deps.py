"""Dependency isolation and unused-dependency verifier for Zero Zoo."""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import collect_python_files

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "__future__",
        "ast",
        "collections",
        "contextlib",
        "ctypes",
        "dataclasses",
        "hashlib",
        "importlib",
        "inspect",
        "json",
        "math",
        "os",
        "pathlib",
        "platform",
        "re",
        "shutil",
        "struct",
        "subprocess",
        "sys",
        "tempfile",
        "types",
        "typing",
        "unittest",
        "pydantic",
        "cdd",
        "ml_switcheroo_types",
        "ml_switcheroo_ir",
        "ml_switcheroo_compiler",
        "ml_switcheroo",
        "ml_ecosystem_snapshots",
        "zero_jax",
        "zero_flax",
        "zero_torch",
        "zero_pytorch",
        "zero_keras",
        "zero_tensorflow",
        "zero_mlx",
        "zero_pax",
        "zero_grain",
        "zero_optax",
        "zero_orbax",
        "zero_chex",
        "zero_zoo",
        "scripts",
        "tests",
        "pytest",
    }
)

FORBIDDEN_NATIVE_IMPORTS: frozenset[str] = frozenset(
    {
        "numpy",
        "jax",
        "jaxlib",
        "flax",
        "torch",
        "tensorflow",
        "keras",
        "mlx",
        "cupy",
        "scipy",
        "optax",
        "orbax",
        "chex",
        "grain",
        "praxis",
        "paxml",
        "dask",
        "numba",
        "sklearn",
        "pandas",
        "pyarrow",
        "onnx",
        "h5py",
    }
)

PARITY_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "numpy",
        "jax",
        "flax",
        "torch",
        "tensorflow",
        "keras",
        "mlx",
    }
)

BACKEND_TEST_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "numpy",
        "scipy",
        "jax",
        "flax",
        "torch",
        "tensorflow",
        "keras",
        "mlx",
        "dask",
        "numba",
        "cupy",
        "sparse",
        "awkward",
        "dpnp",
        "pyarrow",
        "onnx",
        "onnxruntime",
    }
)

BACKEND_OPTIONAL_REQUIREMENTS: frozenset[str] = frozenset(
    {
        "numpy",
        "scipy",
        "jax",
        "jaxlib",
        "torch",
        "tensorflow",
        "keras",
        "mlx",
        "dask",
        "numba",
        "cupy",
        "cupy-cuda12x",
        "sparse",
        "awkward",
        "dpnp",
        "pyarrow",
        "onnx",
        "onnxruntime",
    }
)

BANNED_REQUIREMENT_FILES: frozenset[str] = frozenset(
    {
        "requirements-numpy.txt",
        "requirements-cupy.txt",
    }
)

RUNTIME_PACKAGE_TO_IMPORT: dict[str, frozenset[str]] = {
    "pydantic": frozenset({"pydantic"}),
    "cdd": frozenset({"cdd"}),
    "ml-switcheroo-types": frozenset({"ml_switcheroo_types"}),
    "ml-switcheroo-ir": frozenset({"ml_switcheroo_ir"}),
    "ml-switcheroo-compiler": frozenset({"ml_switcheroo_compiler"}),
    "ml-switcheroo": frozenset({"ml_switcheroo"}),
    "ml-ecosystem-snapshots": frozenset({"ml_ecosystem_snapshots"}),
    "zero-jax": frozenset({"zero_jax"}),
    "zero-flax": frozenset({"zero_flax"}),
    "zero-pytorch": frozenset({"zero_torch", "zero_pytorch"}),
    "zero-keras": frozenset({"zero_keras"}),
    "zero-tensorflow": frozenset({"zero_tensorflow"}),
    "zero-mlx": frozenset({"zero_mlx"}),
    "zero-pax": frozenset({"zero_pax"}),
    "zero-grain": frozenset({"zero_grain"}),
    "zero-optax": frozenset({"zero_optax"}),
    "zero-orbax": frozenset({"zero_orbax"}),
    "zero-chex": frozenset({"zero_chex"}),
}

ALLOWED_REQUIREMENTS: frozenset[str] = frozenset(
    set(RUNTIME_PACKAGE_TO_IMPORT.keys())
    | {
        "pytest",
        "pytest-cov",
        "mypy",
        "ruff",
        "interrogate",
        "build",
        "hatchling",
        "hatch-requirements-txt",
        "tox",
        "tox-uv",
    }
)


def is_parity_test_file(file_path: Path) -> bool:
    """Return whether `file_path` is a dedicated parity test module.

    Parity test modules are the singular exception allowed to import reference
    native frameworks (`PARITY_ALLOWED_IMPORTS`). They must reside under `tests/`
    and either be named `test_parity.py` / `test_*_parity.py` or reside in a
    `parity` subdirectory under `tests/`.

    Args:
        file_path: Path to the Python file being inspected.

    Returns:
        `True` if `file_path` is a parity test module; `False` otherwise.
    """
    parts = file_path.parts
    if "tests" not in parts or "zero_zoo" in parts or "scripts" in parts:
        return False
    name = file_path.name
    return (
        name == "test_parity.py"
        or (name.startswith("test_") and name.endswith("_parity.py"))
        or "parity" in parts
    )


def is_backend_test_file(file_path: Path) -> bool:
    """Return whether `file_path` is a dedicated compiler backend test module.

    Backend test modules reside under `tests/backends/` and are permitted to
    import their target backend runtimes (`BACKEND_TEST_ALLOWED_IMPORTS`).

    Args:
        file_path: Path to the Python file being inspected.

    Returns:
        `True` if `file_path` is inside `tests/backends/`; `False` otherwise.
    """
    parts = file_path.parts
    if "tests" not in parts or "zero_zoo" in parts or "scripts" in parts:
        return False
    return "backends" in parts


def _extract_dynamic_import_target(node: ast.Call) -> str | None:
    """Extract the top-level package name from `__import__` or `import_module` calls.

    Args:
        node: AST call node to inspect.

    Returns:
        Top-level imported package name if `node` is a dynamic import with a string
        literal argument, or `None` otherwise.
    """
    is_dunder_import = isinstance(node.func, ast.Name) and node.func.id == "__import__"
    is_import_module = (
        isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
    )
    if (
        (is_dunder_import or is_import_module)
        and len(node.args) >= 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return node.args[0].value.split(".")[0]
    return None


def collect_top_level_imports(targets: Sequence[str]) -> set[str]:
    """Collect all top-level imported module names across `targets`.

    Args:
        targets: Sequence of file or directory path strings to scan.

    Returns:
        Set of top-level imported package names discovered in ASTs.
    """
    imported: set[str] = set()
    for py_file in collect_python_files(targets):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module is not None
            ):
                imported.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call):
                dyn_pkg = _extract_dynamic_import_target(node)
                if dyn_pkg is not None:
                    imported.add(dyn_pkg)
    return imported


def check_python_imports(file_path: Path) -> list[str]:
    """Verify that a Python file only imports approved stdlib and ecosystem modules.

    Enforces strict zero-dependency isolation across `src/zero_zoo`, `scripts`,
    and `tests`, with the singular exception of `PARITY_ALLOWED_IMPORTS` inside
    dedicated parity test files (`is_parity_test_file(file_path)`).

    Args:
        file_path: Path to the `.py` file to inspect.

    Returns:
        List of disallowed import error messages.
    """
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))
    errors: list[str] = []
    allowed = (
        ALLOWED_IMPORTS | BACKEND_TEST_ALLOWED_IMPORTS
        if is_backend_test_file(file_path)
        else (
            ALLOWED_IMPORTS | PARITY_ALLOWED_IMPORTS
            if is_parity_test_file(file_path)
            else ALLOWED_IMPORTS
        )
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_pkg = alias.name.split(".")[0]
                if top_pkg not in allowed:
                    errors.append(
                        f"{file_path}:{node.lineno}: Disallowed import '{top_pkg}'."
                    )
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module is not None
        ):
            top_pkg = node.module.split(".")[0]
            if top_pkg not in allowed:
                errors.append(
                    f"{file_path}:{node.lineno}: Disallowed import from '{top_pkg}'."
                )
        elif isinstance(node, ast.Call):
            dyn_pkg = _extract_dynamic_import_target(node)
            if dyn_pkg is not None and dyn_pkg not in allowed:
                errors.append(
                    f"{file_path}:{node.lineno}: Disallowed dynamic import '{dyn_pkg}'."
                )

    return errors


def check_requirements_file(req_path: Path) -> list[str]:
    """Verify that a `requirements*.txt` file is permitted and lists approved packages.

    Args:
        req_path: Path to the requirements file.

    Returns:
        List of disallowed requirement error messages.
    """
    errors: list[str] = []
    if req_path.name in BANNED_REQUIREMENT_FILES:
        errors.append(f"{req_path}:1: Banned requirements manifest '{req_path.name}'.")
        return errors

    allowed_reqs = (
        ALLOWED_REQUIREMENTS | BACKEND_OPTIONAL_REQUIREMENTS
        if req_path.name.startswith("requirements-backend-")
        else ALLOWED_REQUIREMENTS
    )
    for lineno, raw_line in enumerate(
        req_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("-r ", "--requirement ")):
            included_name = Path(line.split(maxsplit=1)[1].strip()).name
            if included_name in BANNED_REQUIREMENT_FILES:
                errors.append(
                    f"{req_path}:{lineno}: Banned requirements manifest "
                    f"'{included_name}'."
                )
            continue
        pkg_name = re.split(r"[^A-Za-z0-9_.-]+", line)[0]
        if pkg_name not in allowed_reqs:
            errors.append(f"{req_path}:{lineno}: Disallowed requirement '{pkg_name}'.")
    return errors


def check_used_runtime_requirements(
    req_path: Path = Path("requirements.txt"),
    src_targets: Sequence[str] = ("src/zero_zoo", "tests"),
) -> list[str]:
    """Verify every runtime package declared in `req_path` is imported by `src_targets`.

    Enforces the "Only depend if you use them" rule across package and zoo test suites.

    Args:
        req_path: Path to the runtime `requirements.txt` manifest.
        src_targets: Source and test directories whose imports justify dependencies.

    Returns:
        List of unused runtime dependency violation strings.
    """
    if not req_path.is_file():
        return []
    used_imports = collect_top_level_imports(src_targets)
    errors: list[str] = []
    for lineno, raw_line in enumerate(
        req_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pkg_name = re.split(r"[^A-Za-z0-9_.-]+", line)[0]
        expected_modules = RUNTIME_PACKAGE_TO_IMPORT.get(pkg_name)
        if expected_modules is not None and not (expected_modules & used_imports):
            errors.append(
                f"{req_path}:{lineno}: Unused runtime requirement '{pkg_name}'."
            )
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """Run the dependency isolation check across Python files and requirements files.

    Args:
        argv: Optional target directory/file paths.

    Returns:
        Exit code `0` if all imports and requirements are compliant, else `1`.
    """
    targets = list(argv) if argv is not None else ["src/zero_zoo", "scripts", "tests"]
    errors: list[str] = []
    for py_file in collect_python_files(targets):
        errors.extend(check_python_imports(py_file))

    if argv is None:
        for req_file in sorted(Path(".").glob("requirements*.txt")):
            errors.extend(check_requirements_file(req_file))
        errors.extend(check_used_runtime_requirements())

    for err in errors:
        print(err)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or None))
