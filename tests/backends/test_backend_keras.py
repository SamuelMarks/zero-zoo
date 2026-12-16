"""Backend test suite 6/23: `keras` lowering and AOT parity verification."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
@pytest.mark.tf
def test_backend_keras_codegen() -> None:
    """Verify `keras` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "keras",
        expected_tokens=("import keras", "keras.ops"),
    )
    assert_backend_workload_codegen(
        "keras",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import keras", "keras.ops"),
    )


@pytest.mark.backend
@pytest.mark.tf
def test_backend_keras_aot_execution() -> None:
    """Verify `keras` AOT execution parity when native `keras` is installed."""
    assert_backend_aot_parity_or_skip("keras", workloads=ALL_FIVE_WORKLOADS)
