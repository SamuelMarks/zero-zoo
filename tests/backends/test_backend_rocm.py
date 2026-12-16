"""Backend test suite 17/23: `rocm` HIP kernel lowering and AMD GPU AOT parity."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_structured_capability_fault,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
@pytest.mark.hardware_gpu
def test_backend_rocm_codegen() -> None:
    """Verify `rocm` lowers 8-dialect MLP, Gemma 4, Qwen 3, and checks op boundaries."""
    assert_backend_8_dialect_mlp_codegen(
        "rocm",
        expected_tokens=("#include <hip/hip_runtime.h>", "__global__"),
    )
    assert_backend_workload_codegen(
        "rocm",
        workloads=("mlp", "gemma4", "qwen3"),
        dialect="zero_torch",
        expected_tokens=("#include <hip/hip_runtime.h>", "__global__"),
    )
    assert_backend_structured_capability_fault("rocm", "cnn", dialect="flax_nnx")


@pytest.mark.backend
@pytest.mark.hardware_gpu
def test_backend_rocm_aot_execution() -> None:
    """Verify `rocm` `hipcc` AOT kernel parity when physical AMD ROCm GPU is present."""
    assert_backend_aot_parity_or_skip("rocm", workloads=("mlp",))
