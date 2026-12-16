"""Backend test suite 23/23: `edge_stablehlo` MLIR lowering and XLA AOT parity."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
    assert_edge_headless_payload_validation,
)


@pytest.mark.backend
@pytest.mark.edge_toolchain
def test_backend_edge_stablehlo_codegen() -> None:
    """Verify `edge_stablehlo` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "edge_stablehlo",
        expected_tokens=("module @jit_fun", "func.func @main"),
    )
    assert_backend_workload_codegen(
        "edge_stablehlo",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("module @jit_fun", "func.func @main"),
    )
    assert_edge_headless_payload_validation("edge_stablehlo")


@pytest.mark.backend
@pytest.mark.edge_toolchain
def test_backend_edge_stablehlo_aot_execution() -> None:
    """Verify `edge_stablehlo` AOT execution parity when `jax` + `jaxlib` exist."""
    assert_backend_aot_parity_or_skip("edge_stablehlo", workloads=ALL_FIVE_WORKLOADS)
