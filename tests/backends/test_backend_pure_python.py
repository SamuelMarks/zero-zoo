"""Backend test suite 1/23: `pure_python` lowering and AOT parity verification."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
    assert_domain_elementwise_aot_or_skip,
)


@pytest.mark.backend
def test_backend_pure_python_codegen() -> None:
    """Verify `pure_python` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "pure_python",
        expected_tokens=("import math", "def evaluate"),
    )
    assert_backend_workload_codegen(
        "pure_python",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("def evaluate",),
    )


@pytest.mark.backend
def test_backend_pure_python_aot_execution() -> None:
    """Verify `pure_python` AOT execution matches golden MLP and 1-D vector parity."""
    assert_backend_aot_parity_or_skip("pure_python", workloads=("mlp",))
    assert_domain_elementwise_aot_or_skip("pure_python")
