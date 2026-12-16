"""Backend test suite 4/23: `pytorch` lowering and AOT parity verification."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
@pytest.mark.torch
def test_backend_pytorch_codegen() -> None:
    """Verify `pytorch` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "pytorch",
        expected_tokens=("import torch", "torch.nn"),
    )
    assert_backend_workload_codegen(
        "pytorch",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import torch", "torch.nn"),
    )


@pytest.mark.backend
@pytest.mark.torch
def test_backend_pytorch_aot_execution() -> None:
    """Verify `pytorch` AOT execution parity when native `torch` is installed."""
    assert_backend_aot_parity_or_skip("pytorch", workloads=ALL_FIVE_WORKLOADS)
