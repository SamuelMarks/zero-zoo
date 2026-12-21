"""Shared memoized IR bundle cache, codegen audit, and real-hardware AOT harness."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.contracts._verification_grad_backend import (
    _emit_backend_payload,
)
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_compiler.verification import (
    EquivalenceVerdict,
    VerifiedGraphBundle,
    build_float_tensor,
    upgrade_logical_graph_to_fully_verified,
)
from ml_switcheroo_ir import (
    LogicalGraph,
    LogicalNode,
    TensorSpec,
)
from ml_switcheroo_types import (
    DType as IRDType,
)
from ml_switcheroo_types import (
    Err,
    SpatialLayout,
)

from zero_zoo import (
    ALL_DIALECTS,
    ALL_WORKLOADS,
    DialectId,
    UpstreamVerificationFault,
    WorkloadId,
    ZooModelSuite,
    build_zoo_suite,
    unwrap_or_raise_compiler,
    unwrap_or_raise_zoo,
    verify_zoo_backend,
    verify_zoo_suite_alignment,
)

ALL_FIVE_WORKLOADS: tuple[WorkloadId, ...] = ALL_WORKLOADS

_SUITE_CACHE: dict[WorkloadId, ZooModelSuite] = {}
_ALIGNED_BUNDLES_CACHE: dict[WorkloadId, dict[DialectId, VerifiedGraphBundle]] = {}
_COLUMNAR_BUNDLE_CACHE: list[VerifiedGraphBundle] = []


def get_cached_suite(workload: WorkloadId) -> ZooModelSuite:
    """Return a memoized 8-dialect `ZooModelSuite` for `workload`.

    Args:
        workload: Canonical zoo architecture identifier.

    Returns:
        Hydrated 8-dialect `ZooModelSuite` seeded with `seed=17`.
    """
    if workload not in _SUITE_CACHE:
        _SUITE_CACHE[workload] = build_zoo_suite(workload, seed=17)
    return _SUITE_CACHE[workload]


def get_cached_aligned_bundles(
    workload: WorkloadId,
) -> dict[DialectId, VerifiedGraphBundle]:
    """Return memoized, cross-dialect-aligned `VerifiedGraphBundle` map for `workload`.

    Args:
        workload: Canonical zoo architecture identifier.

    Returns:
        Mapping from each `DialectId` to its certified `VerifiedGraphBundle`.
    """
    if workload not in _ALIGNED_BUNDLES_CACHE:
        suite = get_cached_suite(workload)
        _ALIGNED_BUNDLES_CACHE[workload] = unwrap_or_raise_zoo(
            verify_zoo_suite_alignment(suite)
        )
    return _ALIGNED_BUNDLES_CACHE[workload]


def get_cached_verified_bundle(
    workload: WorkloadId,
    dialect: DialectId = "zero_torch",
) -> VerifiedGraphBundle:
    """Return a memoized `VerifiedGraphBundle` for `(workload, dialect)`.

    Args:
        workload: Canonical zoo architecture identifier.
        dialect: Source frontend dialect identifier.

    Returns:
        Certified `VerifiedGraphBundle` instance.
    """
    return get_cached_aligned_bundles(workload)[dialect]


def _assert_tokens_in_payload(
    payload: str | bytes,
    expected_tokens: Sequence[str],
) -> None:
    """Assert every substring in `expected_tokens` appears in `payload`.

    Args:
        payload: Emitted textual source code or binary wire bytes.
        expected_tokens: Substrings expected in the decoded payload.
    """
    text = (
        payload.decode("utf-8", errors="ignore")
        if isinstance(payload, bytes)
        else payload
    )
    for token in expected_tokens:
        assert token in text


def assert_backend_8_dialect_mlp_codegen(
    backend: str,
    expected_tokens: Sequence[str] = (),
) -> None:
    """Verify all 8 frontend dialects lower their MLP `ProvenGraph` to `backend`.

    Args:
        backend: Target compiler backend identifier (one of the 23 targets).
        expected_tokens: Substrings expected in emitted artifacts.
    """
    for dialect in ALL_DIALECTS:
        bundle = get_cached_verified_bundle("mlp", dialect)
        payload, byte_len = unwrap_or_raise_compiler(
            _emit_backend_payload(bundle, backend),
            workload="mlp",
            dialect_or_backend=backend,
        )
        assert byte_len > 0
        _assert_tokens_in_payload(payload, expected_tokens)


def assert_backend_workload_codegen(
    backend: str,
    workloads: Sequence[WorkloadId] = ALL_FIVE_WORKLOADS,
    dialect: DialectId = "zero_torch",
    expected_tokens: Sequence[str] = (),
) -> None:
    """Verify `backend` lowers every workload in `workloads` into non-empty output.

    Args:
        backend: Target compiler backend identifier.
        workloads: Workload identifiers expected to lower cleanly on `backend`.
        dialect: Source frontend dialect for `VerifiedGraphBundle` lookup.
        expected_tokens: Required syntax tokens in emitted code.
    """
    for workload in workloads:
        bundle = get_cached_verified_bundle(workload, dialect)
        payload, byte_len = unwrap_or_raise_compiler(
            _emit_backend_payload(bundle, backend),
            workload=workload,
            dialect_or_backend=backend,
        )
        assert byte_len > 0
        _assert_tokens_in_payload(payload, expected_tokens)


def assert_backend_structured_capability_fault(
    backend: str,
    workload: WorkloadId,
    dialect: DialectId = "flax_nnx",
) -> None:
    """Verify `backend` returns `Err(UpstreamVerificationFault)` on unsupported ops.

    Args:
        backend: Target compiler backend with a known kernel operator boundary.
        workload: Workload exercising an operator outside `backend`'s kernel set.
        dialect: Source frontend dialect producing the unsupported operator.
    """
    bundle = get_cached_verified_bundle(workload, dialect)
    res = verify_zoo_backend(bundle, backend)
    assert isinstance(res, Err)
    assert isinstance(res.error, UpstreamVerificationFault)
    assert res.error.dialect_or_backend == backend


def assert_edge_headless_payload_validation(
    edge_backend: str,
    dialect: DialectId = "flax_nnx",
) -> None:
    """Verify `verify_zoo_backend` validates emitted edge payload structure.

    Args:
        edge_backend: Target edge compiler backend identifier.
        dialect: Source frontend dialect for the MLP `VerifiedGraphBundle`.
    """
    bundle = get_cached_verified_bundle("mlp", dialect)
    report = unwrap_or_raise_zoo(verify_zoo_backend(bundle, edge_backend))
    assert report.backend == edge_backend
    assert report.artifact_byte_length > 0
    assert report.edge_validation is not None
    assert report.edge_validation.byte_length > 0


def _verify_bundles_aot_or_skip(
    bundles: Sequence[VerifiedGraphBundle],
    backend: str,
    *,
    rtol: float,
    atol: float,
) -> None:
    """Run real native AOT compilation and parity on `bundles`, or `pytest.skip`.

    Args:
        bundles: Certified `VerifiedGraphBundle` sequence to compile and execute.
        backend: Target compiler backend identifier.
        rtol: Relative floating-point tolerance.
        atol: Absolute floating-point tolerance.
    """
    avail = BackendRegistry.detect_runtime_availability(backend)
    if not avail.native_execution_available:
        pytest.skip(str(avail.reason))
    for bundle in bundles:
        report = unwrap_or_raise_zoo(
            verify_zoo_backend(bundle, backend, rtol=rtol, atol=atol)
        )
        assert report.executed_aot is True
        assert report.skip_reason is None
        assert report.artifact_byte_length > 0
        assert report.verdict is not None
        assert report.verdict.matched is True


def assert_backend_aot_parity_or_skip(
    backend: str,
    workloads: Sequence[WorkloadId] = ("mlp",),
    dialect: DialectId = "flax_nnx",
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> None:
    """Execute real AOT compilation & numerical parity on `backend`, or `pytest.skip`.

    Never builds or invokes simulators, emulators, or virtual devices: skips cleanly
    via `pytest.skip` whenever physical GPU hardware, native compilers, or optional
    third-party backend libraries are absent on the current host.

    Args:
        backend: Target compiler backend identifier.
        workloads: Sequence of workloads to compile and execute AOT.
        dialect: Source frontend dialect for `VerifiedGraphBundle` lookup.
        rtol: Relative floating-point tolerance.
        atol: Absolute floating-point tolerance.
    """
    bundles = [get_cached_verified_bundle(w, dialect) for w in workloads]
    _verify_bundles_aot_or_skip(bundles, backend, rtol=rtol, atol=atol)


def get_cached_columnar_elementwise_bundle() -> VerifiedGraphBundle:
    """Return a memoized 1-D affine `VerifiedGraphBundle` for domain-array AOT suites.

    Returns:
        Certified `VerifiedGraphBundle` computing `(input_0 * param_0) + param_1`.
    """
    if not _COLUMNAR_BUNDLE_CACHE:
        x_t = build_float_tensor([1.0, -2.0, 3.5, 0.5], (4,))
        scale_t = build_float_tensor([2.0, 0.5, -1.0, 4.0], (4,))
        bias_t = build_float_tensor([0.25, -0.5, 1.0, -1.0], (4,))
        ref_t = build_float_tensor([2.25, -1.5, -2.5, 1.0], (4,))
        bound: dict[str, SwitcherooTensor] = {
            "param_0": scale_t,
            "param_1": bias_t,
            "input_0": x_t,
        }

        graph = LogicalGraph(name="columnar_affine_1d")
        graph.inputs = ["param_0", "param_1", "input_0"]
        for inp_name in graph.inputs:
            graph.input_specs[inp_name] = TensorSpec(
                shape=(4,),
                dtype=IRDType("float32"),
            )
        graph.nodes["scaled"] = LogicalNode(
            id="scaled",
            op_type="Mul",
            domain="ai.onnx",
            inputs=["input_0", "param_0"],
            outputs=["scaled"],
            shape_metadata=(4,),
        )
        graph.nodes["out"] = LogicalNode(
            id="out",
            op_type="Add",
            domain="ai.onnx",
            inputs=["scaled", "param_1"],
            outputs=["out"],
            shape_metadata=(4,),
        )
        graph.outputs = ["out"]
        proven = unwrap_or_raise_compiler(
            upgrade_logical_graph_to_fully_verified(
                graph,
                workload="columnar_affine_1d",
                dialect="zero_jax",
            ),
            workload="columnar_affine_1d",
            dialect_or_backend="zero_jax",
        )
        bundle = VerifiedGraphBundle(
            workload="columnar_affine_1d",
            dialect="zero_jax",
            spatial_layout=SpatialLayout.NHWC,
            proven_graph=proven,
            bound_inputs=bound,
            trainable_param_ids=("param_0", "param_1"),
            eager_reference_output=ref_t,
            aot_interpreted_output=ref_t,
            canonical_op_histogram={"Mul": 1, "Add": 1},
            parity_verdict=EquivalenceVerdict(
                matched=True,
                max_abs_diff=0.0,
                max_rel_diff=0.0,
                rtol=1e-4,
                atol=1e-4,
                compared_elements=4,
            ),
        )
        _COLUMNAR_BUNDLE_CACHE.append(bundle)
    return _COLUMNAR_BUNDLE_CACHE[0]


def assert_domain_elementwise_aot_or_skip(
    backend: str,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> None:
    """Execute 1-D domain-array (`sparse`/`awkward`/`pyarrow_compute`) AOT or skip.

    Args:
        backend: Domain-specialized compiler backend identifier.
        rtol: Relative floating-point tolerance.
        atol: Absolute floating-point tolerance.
    """
    bundle = get_cached_columnar_elementwise_bundle()
    _verify_bundles_aot_or_skip((bundle,), backend, rtol=rtol, atol=atol)
