"""Backend test suite 21/23: `edge_webgl` GLSL ES 3.00 shader lowering and checks."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_structured_capability_fault,
    assert_edge_headless_payload_validation,
)


@pytest.mark.backend
@pytest.mark.edge_toolchain
def test_backend_edge_webgl_codegen() -> None:
    """Verify `edge_webgl` lowers all 8 MLP dialects to GLSL ES 3.00 shaders."""
    assert_backend_8_dialect_mlp_codegen(
        "edge_webgl",
        expected_tokens=("getContext('webgl2')", "#version 300 es"),
    )
    assert_edge_headless_payload_validation("edge_webgl")
    assert_backend_structured_capability_fault(
        "edge_webgl",
        "gemma4",
        dialect="flax_nnx",
    )


@pytest.mark.backend
@pytest.mark.edge_toolchain
def test_backend_edge_webgl_aot_execution() -> None:
    """Skip cleanly when headless browser WebGL2 GPU context is unavailable on host."""
    assert_backend_aot_parity_or_skip("edge_webgl", workloads=("mlp",))
