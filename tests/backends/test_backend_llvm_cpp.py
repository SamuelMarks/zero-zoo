"""Backend test suite 15/23: `llvm_cpp` C++17 lowering and shared-lib AOT parity."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
@pytest.mark.edge_toolchain
def test_backend_llvm_cpp_codegen() -> None:
    """Verify `llvm_cpp` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "llvm_cpp",
        expected_tokens=("#include <vector>", "compute_graph"),
    )
    assert_backend_workload_codegen(
        "llvm_cpp",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("#include <vector>", "compute_graph"),
    )


@pytest.mark.backend
@pytest.mark.edge_toolchain
def test_backend_llvm_cpp_aot_execution() -> None:
    """Compile C++17 shared lib via `clang++`/`g++` and verify `ctypes` MLP parity."""
    assert_backend_aot_parity_or_skip("llvm_cpp", workloads=("mlp",))
