"""AST-versus-`coverage.json` validator enforcing 100% function execution coverage."""

from __future__ import annotations

import ast
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import collect_python_files


class FileCoveragePayload(BaseModel):
    """Validated per-file execution record parsed from `coverage.json`.

    Attributes:
        executed_lines: Line numbers executed during the test suite run.
        excluded_lines: Line numbers excluded by configuration rules.
    """

    model_config = ConfigDict(extra="ignore")

    executed_lines: list[int] = Field(default_factory=list)
    excluded_lines: list[int] = Field(default_factory=list)


class CoverageReportPayload(BaseModel):
    """Validated top-level `coverage.json` structure.

    Attributes:
        files: Mapping from file paths to `FileCoveragePayload` records.
    """

    model_config = ConfigDict(extra="ignore")

    files: dict[str, FileCoveragePayload] = Field(default_factory=dict)


def _is_protocol_or_overload_stub(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    """Return whether `func_node` is a non-executable `@overload` or protocol body stub.

    Args:
        func_node: AST function or method definition node.

    Returns:
        `True` when `func_node` is decorated with `@overload` or has only a
        docstring and/or `...` body.
    """
    for dec in func_node.decorator_list:
        if (isinstance(dec, ast.Name) and dec.id == "overload") or (
            isinstance(dec, ast.Attribute) and dec.attr == "overload"
        ):
            return True

    for idx, stmt in enumerate(func_node.body):
        is_doc = (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        is_ellipsis = (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is Ellipsis
        )
        if not is_doc and not is_ellipsis:
            return False
    return True


def _executable_body_lines(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> set[int]:
    """Collect direct executable statement line numbers belonging to `func_node`.

    Args:
        func_node: AST function or method definition node.

    Returns:
        Set of line numbers of executable statements inside `func_node`'s own body.
    """
    lines: set[int] = set()
    stack: list[ast.AST] = []
    for idx, stmt in enumerate(func_node.body):
        is_doc = (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        if not is_doc:
            stack.append(stmt)

    while stack:
        curr = stack.pop()
        if isinstance(curr, ast.stmt):
            lines.add(curr.lineno)
        if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(curr))
    return lines


def check_function_coverage(
    cov_json_path: Path = Path("coverage.json"),
    target_dirs: Sequence[str] = ("src/zero_zoo", "scripts", "tests"),
) -> list[str]:
    """Verify every executable function in `target_dirs` has executed body lines.

    Args:
        cov_json_path: Path to the `coverage.json` file produced by `pytest --cov`.
        target_dirs: Directories or Python files to audit for 100% function coverage.

    Returns:
        Violation messages for any unexecuted functions or missing report.
    """
    if not cov_json_path.is_file():
        return [f"{cov_json_path}: coverage JSON file does not exist."]

    payload = CoverageReportPayload.model_validate_json(
        cov_json_path.read_text(encoding="utf-8")
    )
    normalized_files: dict[str, FileCoveragePayload] = {
        Path(k).as_posix(): v for k, v in payload.files.items()
    }

    violations: list[str] = []
    for py_file in collect_python_files(target_dirs):
        rel_key = py_file.as_posix()
        rel_suffix = rel_key.lstrip("/")
        matching_covs = [
            cov_val
            for cand_key, cov_val in normalized_files.items()
            if cand_key == rel_key or cand_key.endswith(f"/{rel_suffix}")
        ]
        if not matching_covs:
            violations.append(f"{rel_key}:1: File missing from coverage report.")
            continue

        file_cov = matching_covs[0]
        covered = set(file_cov.executed_lines) | set(file_cov.excluded_lines)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and not _is_protocol_or_overload_stub(node):
                body_lines = _executable_body_lines(node)
                if not (body_lines & covered):
                    violations.append(
                        f"{rel_key}:{node.lineno}: Function '{node.name}' was never "
                        f"executed."
                    )
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point validating 100% AST function coverage against `coverage.json`.

    Args:
        argv: Optional command-line arguments `[cov_json_path, *target_dirs]`.

    Returns:
        Exit code (`0` when 100% of functions are covered, `1` otherwise).
    """
    args = list(argv) if argv is not None else []
    cov_json = Path(args[0]) if len(args) >= 1 else Path("coverage.json")
    targets: Sequence[str] = (
        tuple(args[1:]) if len(args) > 1 else ("src/zero_zoo", "scripts", "tests")
    )

    violations = check_function_coverage(cov_json_path=cov_json, target_dirs=targets)
    for violation in violations:
        print(violation)
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or None))
