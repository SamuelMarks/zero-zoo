"""Backend test suite 13/23: `dpnp` (Intel OneAPI SYCL) lowering and AOT parity."""

from __future__ import annotations

import pytest

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_backend_8_dialect_mlp_codegen,
    assert_backend_aot_parity_or_skip,
    assert_backend_workload_codegen,
)


@pytest.mark.backend
@pytest.mark.hardware_gpu
def test_backend_dpnp_codegen() -> None:
    """Verify `dpnp` lowers all 8 MLP dialects and all 5 zoo architectures."""
    assert_backend_8_dialect_mlp_codegen(
        "dpnp",
        expected_tokens=("import dpnp", "def evaluate"),
    )
    assert_backend_workload_codegen(
        "dpnp",
        workloads=ALL_FIVE_WORKLOADS,
        expected_tokens=("import dpnp", "def evaluate"),
    )


@pytest.mark.backend
@pytest.mark.hardware_gpu
def test_backend_dpnp_aot_execution() -> None:
    """Verify `dpnp` SYCL AOT parity when Intel OneAPI `dpnp` runtime is installed."""
    assert_backend_aot_parity_or_skip("dpnp", workloads=ALL_FIVE_WORKLOADS)
