"""Unit tests for all verification, coverage, and badge scripts in `scripts/`."""

from __future__ import annotations

import tempfile
from pathlib import Path

from scripts import (
    check_compliance,
    check_deps,
    check_docs,
    check_function_coverage,
    lint_typing,
    update_badges,
)

NL = chr(10)


def test_update_badges() -> None:
    """Test `get_color`, `update_readme_badges`, and `update_badges.main`."""
    assert update_badges.get_color(100.0) == "brightgreen"
    assert update_badges.get_color(95.0) == "green"
    assert update_badges.get_color(85.0) == "yellowgreen"
    assert update_badges.get_color(75.0) == "yellow"
    assert update_badges.get_color(65.0) == "orange"
    assert update_badges.get_color(50.0) == "red"

    with tempfile.TemporaryDirectory() as tmpdir:
        missing_readme = Path(tmpdir) / "MISSING.md"
        assert update_badges.update_readme_badges(missing_readme) is False

        readme = Path(tmpdir) / "README.md"
        readme_lines = [
            "![cov](https://img.shields.io/badge/coverage-80%25-yellowgreen)",
            "![docs](https://img.shields.io/badge/docs-90%25-green)",
            "![tcov](https://img.shields.io/badge/test_coverage-80%25-yellowgreen)",
            "![dcov](https://img.shields.io/badge/doc_coverage-90%25-green)",
        ]
        readme.write_text(NL.join(readme_lines), encoding="utf-8")
        assert (
            update_badges.update_readme_badges(readme, test_cov=100.0, doc_cov=100.0)
            is True
        )
        text = readme.read_text(encoding="utf-8")
        assert "coverage-100%25-brightgreen" in text
        assert "docs-100%25-brightgreen" in text
        assert "test_coverage-100%25-brightgreen" in text
        assert "doc_coverage-100%25-brightgreen" in text

        assert (
            update_badges.update_readme_badges(readme, test_cov=100.0, doc_cov=100.0)
            is True
        )
        assert update_badges.main([str(readme)]) == 0
        assert update_badges.main() == 0


def test_check_compliance() -> None:
    """Test `check_compliance` with missing, passing, empty, and failing files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        missing_plan = Path(tmpdir) / "NONEXISTENT.md"
        missing_todo = Path(tmpdir) / "NONEXISTENT_TODO.md"
        todo_file = Path(tmpdir) / "TODO_PLAN.md"
        assert check_compliance.main([str(missing_plan), str(missing_todo)]) == 0

        empty_todo = Path(tmpdir) / "EMPTY_TODO.md"
        empty_todo.write_text("   ", encoding="utf-8")
        assert check_compliance.main([str(missing_plan), str(empty_todo)]) == 1

        valid_plan = Path(tmpdir) / "SEMANTIC_PLAN.md"
        valid_plan.write_text("Requires `get_zero_pytorch_mlp`.", encoding="utf-8")
        todo_file.write_text("- [x] get_zero_pytorch_mlp", encoding="utf-8")
        assert check_compliance.main([str(valid_plan), str(todo_file)]) == 0

        invalid_plan = Path(tmpdir) / "INVALID_PLAN.md"
        invalid_plan.write_text("Requires `nonexistent_api_symbol`.", encoding="utf-8")
        assert check_compliance.main([str(invalid_plan)]) == 1
        assert check_compliance.main() == 0


def test_lint_typing() -> None:
    """Test `lint_typing` on both clean and violation-containing files."""
    assert lint_typing.main(["src/zero_zoo", "scripts", "tests"]) == 0
    assert lint_typing.main() == 0

    with tempfile.TemporaryDirectory() as tmpdir:
        zoo_dir = Path(tmpdir) / "zero_zoo"
        zoo_dir.mkdir()
        bad_file = zoo_dir / "bad.py"
        bad_lines = [
            '"""Doc."""',
            "from typing import " + "Any, " + "TYPE_CHECKING, " + "cast",
            "#" + " type: ignore",
            "#" + " pragma: no cover",
            "#" + " pragma: no branch",
            "#" + " noqa",
            "def f(a, *args, **kwargs):",
            "    assert a is not None",
            "    x: " + "Any = " + "object()",
            "    y = a." + "__dict__",
            "    z = a." + "unwrap()",
            "    return " + "getattr(x, 'b')",
        ]
        bad_file.write_text(NL.join(bad_lines), encoding="utf-8")
        assert lint_typing.main([str(bad_file), str(Path(tmpdir) / "nonexistent")]) == 1


def test_check_docs() -> None:
    """Test `check_docs` on clean files and files with missing docstrings/sections."""
    assert check_docs.main(["src/zero_zoo", "scripts", "tests"]) == 0
    assert check_docs.main() == 0

    with tempfile.TemporaryDirectory() as tmpdir:
        zoo_dir = Path(tmpdir) / "zero_zoo"
        zoo_dir.mkdir()
        bad_doc_file = zoo_dir / "bad_docs.py"
        bad_doc_lines = [
            "class UndocClass:",
            "    def __init__(self, x: int) -> None:",
            '        """Initialize."""',
            "        self.x = x",
            "",
            "def undoc_fn(a: int) -> int:",
            "    return a",
            "",
            "def missing_param_in_args(a: int, b: int) -> int:",
            '    """Has Args and Returns but misses parameter b.',
            "",
            "    Args:",
            "        a: Documented parameter.",
            "",
            "    Returns:",
            "        Sum integer.",
            '    """',
            "    return a + b",
            "",
            "def bad_sections(a: int, *args: int, **kwargs: int) -> int:",
            '    """Missing Args, Returns, and Raises."""',
            "    def inner() -> None:",
            '        """Inner."""',
            "        raise RuntimeError('inner')",
            "    raise ValueError('bad')",
        ]
        bad_doc_file.write_text(NL.join(bad_doc_lines), encoding="utf-8")
        assert (
            check_docs.main([str(bad_doc_file), str(Path(tmpdir) / "nonexistent")]) == 1
        )


def test_check_deps() -> None:
    """Test `check_deps` on clean files, parity exceptions, and unused/banned deps."""
    assert check_deps.main(["src/zero_zoo", "scripts", "tests"]) == 0
    assert check_deps.main() == 0

    assert check_deps.is_parity_test_file(Path("tests/test_parity.py")) is True
    assert check_deps.is_parity_test_file(Path("tests/test_mlp_parity.py")) is True
    assert check_deps.is_parity_test_file(Path("tests/parity/test_models.py")) is True
    assert check_deps.is_parity_test_file(Path("tests/test_mlp.py")) is False
    assert check_deps.is_parity_test_file(Path("src/zero_zoo/mlp.py")) is False
    assert check_deps.is_parity_test_file(Path("scripts/check_deps.py")) is False
    assert (
        check_deps.is_backend_test_file(Path("tests/backends/test_backend_jax.py"))
        is True
    )
    assert check_deps.is_backend_test_file(Path("tests/test_mlp.py")) is False
    assert check_deps.is_backend_test_file(Path("src/zero_zoo/mlp.py")) is False

    with tempfile.TemporaryDirectory() as tmpdir:
        bad_py = Path(tmpdir) / "bad_import.py"
        bad_py_lines = [
            '"""Doc."""',
            "import importlib",
            "import disallowed_pkg",
            "from another_bad import item",
            "from . import rel",
            "importlib.import_module('numpy')",
            "__import__('jax')",
            "importlib.import_module('math')",
        ]
        bad_py.write_text(NL.join(bad_py_lines), encoding="utf-8")
        assert check_deps.main([str(bad_py), str(Path(tmpdir) / "nonexistent")]) == 1

        tests_dir = Path(tmpdir) / "tests"
        tests_dir.mkdir()
        parity_py = tests_dir / "test_sample_parity.py"
        parity_lines = [
            '"""Parity test doc."""',
            "import numpy as np",
            "import jax",
        ]
        parity_py.write_text(NL.join(parity_lines), encoding="utf-8")
        assert check_deps.check_python_imports(parity_py) == []

        bad_parity_py = tests_dir / "test_bad_parity.py"
        bad_parity_lines = [
            '"""Bad parity test doc."""',
            "import numpy as np",
            "import requests",
        ]
        bad_parity_py.write_text(NL.join(bad_parity_lines), encoding="utf-8")
        assert len(check_deps.check_python_imports(bad_parity_py)) == 1

        backends_dir = tests_dir / "backends"
        backends_dir.mkdir()
        backend_py = backends_dir / "test_backend_sample.py"
        backend_py.write_text(
            NL.join(['"""Backend test."""', "import torch", "import pyarrow"]),
            encoding="utf-8",
        )
        assert check_deps.check_python_imports(backend_py) == []

        backend_req = Path(tmpdir) / "requirements-backend-sample.txt"
        backend_req.write_text("torch>=2.2.0\n", encoding="utf-8")
        assert check_deps.check_requirements_file(backend_req) == []

        bad_req = Path(tmpdir) / "requirements-bad.txt"
        bad_req_lines = [
            "# comment",
            "",
            "-r requirements-test.txt",
            "--requirement requirements-numpy.txt",
            "disallowed-package>=1.0",
            "pydantic>=2.0.0",
        ]
        bad_req.write_text(NL.join(bad_req_lines), encoding="utf-8")
        req_errs = check_deps.check_requirements_file(bad_req)
        assert len(req_errs) == 2

        banned_numpy_req = Path(tmpdir) / "requirements-numpy.txt"
        banned_numpy_req.write_text("numpy>=1.0", encoding="utf-8")
        assert len(check_deps.check_requirements_file(banned_numpy_req)) == 1

        missing_req = Path(tmpdir) / "missing-reqs.txt"
        assert check_deps.check_used_runtime_requirements(missing_req) == []

        sample_src = Path(tmpdir) / "sample_src.py"
        sample_src.write_text(
            NL.join(
                [
                    '"""Sample src."""',
                    "import importlib",
                    "import zero_jax",
                    "from . import local_mod",
                    "importlib.import_module('ml_switcheroo_ir')",
                ]
            ),
            encoding="utf-8",
        )
        unused_req = Path(tmpdir) / "requirements-runtime.txt"
        unused_req.write_text(
            NL.join(
                [
                    "# runtime deps",
                    "",
                    "zero-jax",
                    "ml-switcheroo-ir",
                    "ml-ecosystem-snapshots",
                    "pytest",
                ]
            ),
            encoding="utf-8",
        )
        unused_errs = check_deps.check_used_runtime_requirements(
            unused_req,
            src_targets=(str(sample_src),),
        )
        assert len(unused_errs) == 1
        assert "ml-ecosystem-snapshots" in unused_errs[0]


def test_check_function_coverage() -> None:
    """Test `check_function_coverage` across covered, uncovered, and stub cases."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        missing_cov = tmp / "missing_coverage.json"
        assert check_function_coverage.main([str(missing_cov), str(tmp)]) == 1

        mod_file = tmp / "sample_mod.py"
        mod_lines = [
            '"""Sample module."""',
            "import typing",
            "from typing import Protocol, overload",
            "",
            "@overload",
            "def ov(x: int) -> int:",
            "    ...",
            "",
            "@typing.overload",
            "def ov(x: str) -> str:",
            '    """Overload doc."""',
            "    ...",
            "",
            "def ov(x: int | str) -> int | str:",
            '    """Impl."""',
            "    def nested_helper() -> int:",
            '        """Nested."""',
            "        return 1",
            "    return x",
            "",
            "class Proto(Protocol):",
            '    """Sample protocol."""',
            "    def method(self, x: int) -> int:",
            '        """Docstring-only protocol stub."""',
            "",
            "class Helper:",
            '    """Class with non-overload decorator."""',
            "    @staticmethod",
            "    def run() -> int:",
            '        """Static method."""',
            "        return 7",
            "",
            "def unexecuted_fn() -> int:",
            '    """Never run."""',
            "    return 42",
        ]
        mod_file.write_text(NL.join(mod_lines), encoding="utf-8")

        unlisted_file = tmp / "unlisted.py"
        unlisted_file.write_text('"""Unlisted."""' + NL, encoding="utf-8")

        cov_partial = tmp / "cov_partial.json"
        mod_posix = mod_file.as_posix()
        cov_partial.write_text(
            '{"files": {"'
            + mod_posix
            + '": {"executed_lines": [18, 19, 31], "excluded_lines": []}}}',
            encoding="utf-8",
        )
        assert (
            check_function_coverage.main(
                [str(cov_partial), str(mod_file), str(unlisted_file)]
            )
            == 1
        )

        cov_full = tmp / "cov_full.json"
        cov_full.write_text(
            '{"files": {"'
            + mod_posix
            + '": {"executed_lines": [18, 19, 31, 35], "excluded_lines": []}}}',
            encoding="utf-8",
        )
        assert check_function_coverage.main([str(cov_full), str(mod_file)]) == 0
