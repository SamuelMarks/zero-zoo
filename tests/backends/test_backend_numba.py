"""Backend test suite 9/23: `numba` lowering and JIT AOT parity verification."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
def test_backend_numba_codegen() -> None:
    """Verify `numba` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "numba",
        expected_tokens=("import numba as nb",),
    )
    assert_backend_workload_codegen(
        "numba",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import numba as nb",),
    )


@pytest.mark.backend
def test_backend_numba_aot_execution() -> None:
    """Verify `numba` JIT AOT execution parity when `numba` is installed."""
    assert_backend_aot_parity_or_skip("numba", workloads=ALL_FIVE_WORKLOADS)
