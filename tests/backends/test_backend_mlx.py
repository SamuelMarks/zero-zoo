"""Backend test suite 7/23: `mlx` lowering and Apple Silicon AOT parity verification."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
@pytest.mark.mlx
def test_backend_mlx_codegen() -> None:
    """Verify `mlx` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "mlx",
        expected_tokens=("import mlx.core as mx", "mlx.nn"),
    )
    assert_backend_workload_codegen(
        "mlx",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import mlx.core as mx", "mlx.nn"),
    )


@pytest.mark.backend
@pytest.mark.mlx
@pytest.mark.apple_silicon
def test_backend_mlx_aot_execution() -> None:
    """Verify `mlx` AOT execution parity on Apple Silicon when `mlx` is installed."""
    assert_backend_aot_parity_or_skip("mlx", workloads=ALL_FIVE_WORKLOADS)
