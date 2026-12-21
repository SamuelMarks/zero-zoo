"""End-to-end Eager, AoT, grounding, serialization, and 8-way alignment IR tests."""

from __future__ import annotations

import pytest
from ml_switcheroo_compiler.verification import verify_lossless_json_roundtrip
from ml_switcheroo_ir.validation.grounding import audit_graph_grounding

from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    assert_domain_elementwise_aot_or_skip,
    get_cached_aligned_bundles,
    get_cached_suite,
)
from zero_zoo import (
    ALL_DIALECTS,
    unwrap_or_raise_zoo,
    verify_zoo_workload_eager,
)


@pytest.mark.ir_sanity
def test_eager_ir_routing_across_all_40_workload_dialect_pairs() -> None:
    """Verify Eager mode routes all 40 `(5 workloads x 8 dialects)` pairs via IR."""
    for workload in ALL_FIVE_WORKLOADS:
        suite = get_cached_suite(workload)
        assert tuple(suite.dialects.keys()) == ALL_DIALECTS
        for dialect in ALL_DIALECTS:
            entry = suite.dialects[dialect]
            assert entry.workload == workload
            assert entry.dialect == dialect
            assert len(entry.sample_inputs) >= 1
            assert entry.semantic_contract.workload == workload
            report = unwrap_or_raise_zoo(verify_zoo_workload_eager(entry))
            assert report.workload == workload
            assert report.dialect == dialect
            assert report.eager_ir_steps > 0
            assert len(report.sampled_proven_graphs) > 0
            assert len(report.observed_op_types) > 0


@pytest.mark.ir_sanity
def test_aot_grounding_roundtrip_and_8_way_alignment_across_all_suites() -> None:
    """Verify AoT `ProvenGraph` grounding, JSON round-trip, and 8-way float parity."""
    for workload in ALL_FIVE_WORKLOADS:
        bundles = get_cached_aligned_bundles(workload)
        assert tuple(bundles.keys()) == ALL_DIALECTS
        for dialect, bundle in bundles.items():
            assert bundle.workload == workload
            assert bundle.dialect == dialect
            assert bundle.parity_verdict.matched is True
            grounding = audit_graph_grounding(bundle.proven_graph.graph)
            assert grounding.hallucination_score == 0.0
            assert verify_lossless_json_roundtrip(bundle.proven_graph.graph) is True


@pytest.mark.ir_sanity
def test_columnar_domain_bundle_executes_on_pure_python_aot() -> None:
    """Verify the 1-D domain-array verification bundle executes cleanly via AOT."""
    assert_domain_elementwise_aot_or_skip("pure_python")
