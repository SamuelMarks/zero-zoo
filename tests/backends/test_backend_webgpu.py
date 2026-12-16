"""Backend test suite 19/23: `webgpu` WGSL compute shader lowering and edge checks."""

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
def test_backend_webgpu_codegen() -> None:
    """Verify `webgpu` lowers all 8 MLP dialects and all 5 architectures to WGSL."""
    assert_backend_8_dialect_mlp_codegen(
        "webgpu",
        expected_tokens=("@group(0)", "@compute", "@workgroup_size"),
    )
    assert_backend_workload_codegen(
        "webgpu",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("@compute", "@workgroup_size"),
    )
    assert_edge_headless_payload_validation("webgpu")


@pytest.mark.backend
@pytest.mark.edge_toolchain
def test_backend_webgpu_aot_execution() -> None:
    """Skip cleanly when headless browser WebGPU adapter is unavailable on host."""
    assert_backend_aot_parity_or_skip("webgpu", workloads=("mlp",))
