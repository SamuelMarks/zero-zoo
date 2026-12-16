"""Backend test suite 18/23: `metal` MSL shader lowering and Apple GPU AOT parity."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_structured_capability_fault,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
@pytest.mark.apple_silicon
def test_backend_metal_codegen() -> None:
    """Verify `metal` lowers 8-dialect MLP, Gemma 4, Qwen 3, and checks boundaries."""
    assert_backend_8_dialect_mlp_codegen(
        "metal",
        expected_tokens=("#include <metal_stdlib>", "using namespace metal;"),
    )
    assert_backend_workload_codegen(
        "metal",
        workloads=("mlp", "gemma4", "qwen3"),
        dialect="zero_torch",
        expected_tokens=("#include <metal_stdlib>", "using namespace metal;"),
    )
    assert_backend_structured_capability_fault("metal", "cnn", dialect="flax_nnx")


@pytest.mark.backend
@pytest.mark.apple_silicon
def test_backend_metal_aot_execution() -> None:
    """Verify `metal` AOT shader parity when Apple Metal GPU + Xcode `metal` exist."""
    assert_backend_aot_parity_or_skip("metal", workloads=("mlp",))
