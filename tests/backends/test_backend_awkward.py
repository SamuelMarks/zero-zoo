"""Backend test suite 12/23: `awkward` lowering and ragged-array AOT parity."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_workload_codegen,
    assert_domain_elementwise_aot_or_skip,
)


@pytest.mark.backend
def test_backend_awkward_codegen() -> None:
    """Verify `awkward` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "awkward",
        expected_tokens=("import awkward as ak",),
    )
    assert_backend_workload_codegen(
        "awkward",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import awkward as ak",),
    )


@pytest.mark.backend
def test_backend_awkward_aot_execution() -> None:
    """Verify `awkward` AOT execution parity when `awkward` is installed."""
    assert_domain_elementwise_aot_or_skip("awkward")
