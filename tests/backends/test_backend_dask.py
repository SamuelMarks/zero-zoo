"""Backend test suite 8/23: `dask` lowering and lazy-array AOT parity verification."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
def test_backend_dask_codegen() -> None:
    """Verify `dask` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "dask",
        expected_tokens=("import dask.array as da", "def evaluate"),
    )
    assert_backend_workload_codegen(
        "dask",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import dask.array as da", "def evaluate"),
    )


@pytest.mark.backend
def test_backend_dask_aot_execution() -> None:
    """Verify `dask` task-graph AOT parity when `dask[array]` is installed."""
    assert_backend_aot_parity_or_skip("dask", workloads=ALL_FIVE_WORKLOADS)
