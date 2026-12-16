"""Backend test suite 10/23: `cupy` lowering and CUDA GPU AOT parity verification."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
@pytest.mark.hardware_gpu
def test_backend_cupy_codegen() -> None:
    """Verify `cupy` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "cupy",
        expected_tokens=("import cupy as cp", "def evaluate"),
    )
    assert_backend_workload_codegen(
        "cupy",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import cupy as cp", "def evaluate"),
    )


@pytest.mark.backend
@pytest.mark.hardware_gpu
def test_backend_cupy_aot_execution() -> None:
    """Verify `cupy` AOT execution parity when `cupy` and physical CUDA GPU exist."""
    assert_backend_aot_parity_or_skip("cupy", workloads=ALL_FIVE_WORKLOADS)
