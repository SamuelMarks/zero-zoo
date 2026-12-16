"""Backend test suite 3/23: `jax` lowering and AOT parity verification."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
@pytest.mark.jax
def test_backend_jax_codegen() -> None:
    """Verify `jax` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "jax",
        expected_tokens=("import jax", "jnp"),
    )
    assert_backend_workload_codegen(
        "jax",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import jax", "jnp"),
    )


@pytest.mark.backend
@pytest.mark.jax
def test_backend_jax_aot_execution() -> None:
    """Verify `jax` AOT execution parity when native `jax` + `jaxlib` are installed."""
    assert_backend_aot_parity_or_skip("jax", workloads=ALL_FIVE_WORKLOADS)
