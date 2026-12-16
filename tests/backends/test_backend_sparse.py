"""Backend test suite 11/23: `sparse` (`pydata/sparse`) lowering and AOT parity."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_workload_codegen,
    assert_domain_elementwise_aot_or_skip,
)


@pytest.mark.backend
def test_backend_sparse_codegen() -> None:
    """Verify `sparse` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "sparse",
        expected_tokens=("ml_switcheroo_compiler.backends.sparse",),
    )
    assert_backend_workload_codegen(
        "sparse",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("ml_switcheroo_compiler.backends.sparse",),
    )


@pytest.mark.backend
def test_backend_sparse_aot_execution() -> None:
    """Verify `sparse` COO AOT execution parity when `sparse` + `scipy` exist."""
    assert_domain_elementwise_aot_or_skip("sparse")
