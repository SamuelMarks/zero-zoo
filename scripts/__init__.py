"""Verification, linting, and badge update scripts for Zero Zoo."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path


def collect_python_files(targets: Sequence[str]) -> list[Path]:
    """Collect all Python files under the given file or directory paths.

    Args:
        targets: Sequence of file or directory path strings.

    Returns:
        Sorted list of `.py` `Path` objects.
    """
    files: list[Path] = []
    for target in targets:
        path = Path(target)
        if path.is_file() and path.suffix == ".py":
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.py")))
    return files


__all__ = ["collect_python_files"]
