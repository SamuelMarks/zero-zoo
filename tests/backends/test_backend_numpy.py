"""Backend test suite 2/23: `numpy` lowering and AOT parity verification."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
def test_backend_numpy_codegen() -> None:
    """Verify `numpy` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "numpy",
        expected_tokens=("def evaluate", "np."),
    )
    assert_backend_workload_codegen(
        "numpy",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("def evaluate", "np."),
    )


@pytest.mark.backend
def test_backend_numpy_aot_execution() -> None:
    """Verify `numpy` AOT execution matches golden reference across all 5 workloads."""
    assert_backend_aot_parity_or_skip("numpy", workloads=ALL_FIVE_WORKLOADS)
