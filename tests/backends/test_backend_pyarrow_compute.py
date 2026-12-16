"""Backend test suite 14/23: `pyarrow_compute` lowering and columnar AOT parity."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_workload_codegen,
    assert_domain_elementwise_aot_or_skip,
)


@pytest.mark.backend
def test_backend_pyarrow_compute_codegen() -> None:
    """Verify `pyarrow_compute` lowers all 8 MLP dialects and all 5 architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "pyarrow_compute",
        expected_tokens=("import pyarrow.compute as pc", "import pyarrow as pa"),
    )
    assert_backend_workload_codegen(
        "pyarrow_compute",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import pyarrow.compute as pc", "import pyarrow as pa"),
    )


@pytest.mark.backend
def test_backend_pyarrow_compute_aot_execution() -> None:
    """Verify `pyarrow_compute` 1-D columnar AOT parity when `pyarrow` is installed."""
    assert_domain_elementwise_aot_or_skip("pyarrow_compute")
