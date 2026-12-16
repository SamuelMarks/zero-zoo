"""Backend test suite 5/23: `tensorflow` lowering and AOT parity verification."""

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
def test_backend_tensorflow_codegen() -> None:
    """Verify `tensorflow` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "tensorflow",
        expected_tokens=("import tensorflow as tf", "@tf.function"),
    )
    assert_backend_workload_codegen(
        "tensorflow",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import tensorflow as tf", "@tf.function"),
    )


@pytest.mark.backend
@pytest.mark.tf
def test_backend_tensorflow_aot_execution() -> None:
    """Verify `tensorflow` AOT parity when native `tensorflow` is installed."""
    assert_backend_aot_parity_or_skip("tensorflow", workloads=ALL_FIVE_WORKLOADS)
