"""Backend test suite 16/23: `cuda` C++/CUDA kernel lowering and GPU AOT parity."""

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
def test_backend_cuda_codegen() -> None:
    """Verify `cuda` lowers 8-dialect MLP, Gemma 4, Qwen 3, and checks op boundaries."""
    assert_backend_8_dialect_mlp_codegen(
        "cuda",
        expected_tokens=("#include <cuda_runtime.h>", "__global__"),
    )
    assert_backend_workload_codegen(
        "cuda",
        workloads=("mlp", "gemma4", "qwen3"),
        dialect="zero_torch",
        expected_tokens=("#include <cuda_runtime.h>", "__global__"),
    )
    assert_backend_structured_capability_fault("cuda", "cnn", dialect="flax_nnx")


@pytest.mark.backend
@pytest.mark.hardware_gpu
def test_backend_cuda_aot_execution() -> None:
    """Verify `cuda` `nvcc` AOT kernel parity when physical NVIDIA GPU is present."""
    assert_backend_aot_parity_or_skip("cuda", workloads=("mlp",))
