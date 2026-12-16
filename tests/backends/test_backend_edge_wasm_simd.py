"""Backend test suite 20/23: `edge_wasm_simd` SIMD128 C++ lowering and `.wasm` AOT."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_structured_capability_fault,
    assert_backend_workload_codegen,
    assert_edge_headless_payload_validation,
)


@pytest.mark.backend
@pytest.mark.edge_toolchain
def test_backend_edge_wasm_simd_codegen() -> None:
    """Verify `edge_wasm_simd` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "edge_wasm_simd",
        expected_tokens=("#include <wasm_simd128.h>", "main_kernel"),
    )
    assert_backend_workload_codegen(
        "edge_wasm_simd",
        workloads=ALL_FIVE_WORKLOADS,
        dialect="zero_torch",
        expected_tokens=("#include <wasm_simd128.h>", "main_kernel"),
    )
    assert_edge_headless_payload_validation("edge_wasm_simd")
    assert_backend_structured_capability_fault(
        "edge_wasm_simd",
        "qwen3",
        dialect="flax_nnx",
    )


@pytest.mark.backend
@pytest.mark.edge_toolchain
def test_backend_edge_wasm_simd_aot_execution() -> None:
    """Compile `.wasm` SIMD128 binaries via `emcc` and validate with `node`."""
    assert_backend_aot_parity_or_skip("edge_wasm_simd", workloads=("mlp", "cnn"))
