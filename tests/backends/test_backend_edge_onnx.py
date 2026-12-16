"""Backend test suite 22/23: `edge_onnx` wire serialization and ONNX AOT parity."""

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
def test_backend_edge_onnx_codegen() -> None:
    """Verify `edge_onnx` serializes all 8 MLP dialects and all 5 architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "edge_onnx",
        expected_tokens=("ml-switcheroo-compiler",),
    )
    assert_backend_workload_codegen(
        "edge_onnx",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("ml-switcheroo-compiler",),
    )
    assert_edge_headless_payload_validation("edge_onnx")


@pytest.mark.backend
@pytest.mark.edge_toolchain
def test_backend_edge_onnx_aot_execution() -> None:
    """Verify `edge_onnx` AOT execution parity when `onnx` runtime is installed."""
    assert_backend_aot_parity_or_skip("edge_onnx", workloads=ALL_FIVE_WORKLOADS)
