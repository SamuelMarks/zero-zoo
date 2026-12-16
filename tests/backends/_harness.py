"""Shared IR caching, codegen inspection, and real-hardware AOT verification harness."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest
import zero_jax.numpy as jnp
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import (
    LogicalGraph,
    LogicalNode,
    TensorSpec,
)
from ml_switcheroo_ir.typeclasses import Err

from zero_zoo._algebra import (
    FRONTEND_DIALECTS,
    BackendLoweringFault,
    CompilerBackendName,
    FrontendDialectId,
    WorkloadName,
    raise_on_zoo_err,
    raise_on_zoo_validation,
)
from zero_zoo._types import EagerExecutionScope, as_jax, to_compiler_tensor
from zero_zoo.cnn import build_canonical_cnn_specs
from zero_zoo.compiler_bridge import (
    IrSemanticContract,
    VerifiedWorkloadIr,
    ZooWorkloadDialectSpec,
    detect_backend_runtime_availability,
    lower_and_verify_backend,
    lower_ir_to_backend_artifact,
    trace_aot_to_verified_ir,
    upgrade_graph_to_fully_verified,
    verify_ir_makes_sense,
)
from zero_zoo.gemma import build_canonical_gemma4_specs
from zero_zoo.headless_ci import (
    EdgeBackendName,
    compile_and_validate_edge_payload_result,
)
from zero_zoo.mlp import build_canonical_mlp_specs
from zero_zoo.nanogpt import build_canonical_nanogpt_specs
from zero_zoo.qwen import build_canonical_qwen3_specs

ALL_FIVE_WORKLOADS: tuple[WorkloadName, ...] = (
    "mlp",
    "cnn",
    "nanogpt",
    "gemma4",
    "qwen3",
)

_SPEC_BUILDERS: dict[
    WorkloadName,
    Callable[[int], dict[FrontendDialectId, ZooWorkloadDialectSpec]],
] = {
    "mlp": build_canonical_mlp_specs,
    "cnn": build_canonical_cnn_specs,
    "nanogpt": build_canonical_nanogpt_specs,
    "gemma4": build_canonical_gemma4_specs,
    "qwen3": build_canonical_qwen3_specs,
}

_WORKLOAD_SPECS_CACHE: dict[
    WorkloadName,
    dict[FrontendDialectId, ZooWorkloadDialectSpec],
] = {}

_VERIFIED_IR_CACHE: dict[
    tuple[WorkloadName, FrontendDialectId], VerifiedWorkloadIr
] = {}


def get_cached_workload_specs(
    workload: WorkloadName,
) -> dict[FrontendDialectId, ZooWorkloadDialectSpec]:
    """Return memoized 8-dialect `ZooWorkloadDialectSpec` map for `workload`.

    Args:
        workload: Canonical zoo architecture identifier.

    Returns:
        Mapping from each `FrontendDialectId` to its `ZooWorkloadDialectSpec`.
    """
    if workload not in _WORKLOAD_SPECS_CACHE:
        _WORKLOAD_SPECS_CACHE[workload] = _SPEC_BUILDERS[workload](17)
    return _WORKLOAD_SPECS_CACHE[workload]


def get_cached_verified_ir(
    workload: WorkloadName,
    dialect: FrontendDialectId = "zero_torch",
) -> VerifiedWorkloadIr:
    """Return a memoized `VerifiedWorkloadIr` for `(workload, dialect)`.

    Args:
        workload: Canonical zoo architecture identifier.
        dialect: Frontend model dialect identifier.

    Returns:
        Certified Phase-4 `VerifiedWorkloadIr` bundle.
    """
    key = (workload, dialect)
    if key not in _VERIFIED_IR_CACHE:
        spec = get_cached_workload_specs(workload)[dialect]
        _VERIFIED_IR_CACHE[key] = raise_on_zoo_err(trace_aot_to_verified_ir(spec))
    return _VERIFIED_IR_CACHE[key]


def assert_backend_8_dialect_mlp_codegen(
    backend: CompilerBackendName,
    expected_tokens: Sequence[str] = (),
) -> None:
    """Verify all 8 frontend dialects lower their MLP `ProvenGraph` to `backend`.

    Args:
        backend: Target compiler backend identifier (one of the 23 targets).
        expected_tokens: Substrings expected in textual emitted artifacts.
    """
    for dialect in FRONTEND_DIALECTS:
        verified_ir = get_cached_verified_ir("mlp", dialect)
        payload, byte_len = raise_on_zoo_err(
            lower_ir_to_backend_artifact(verified_ir, backend)
        )
        assert byte_len > 0
        text = (
            payload.decode("utf-8", errors="ignore")
            if isinstance(payload, bytes)
            else payload
        )
        for token in expected_tokens:
            assert token in text


def assert_backend_workload_codegen(
    backend: CompilerBackendName,
    workloads: Sequence[WorkloadName] = ALL_FIVE_WORKLOADS,
    dialect: FrontendDialectId = "zero_torch",
    expected_tokens: Sequence[str] = (),
) -> None:
    """Verify `backend` lowers every workload in `workloads` into non-empty output.

    Args:
        backend: Target compiler backend identifier.
        workloads: Workload identifiers expected to lower cleanly on `backend`.
        dialect: Source frontend dialect for `VerifiedWorkloadIr` lookup.
        expected_tokens: Required syntax tokens in emitted textual code.
    """
    for workload in workloads:
        verified_ir = get_cached_verified_ir(workload, dialect)
        payload, byte_len = raise_on_zoo_err(
            lower_ir_to_backend_artifact(verified_ir, backend)
        )
        assert byte_len > 0
        text = (
            payload.decode("utf-8", errors="ignore")
            if isinstance(payload, bytes)
            else payload
        )
        for token in expected_tokens:
            assert token in text


def assert_backend_structured_capability_fault(
    backend: CompilerBackendName,
    workload: WorkloadName,
    dialect: FrontendDialectId = "flax_nnx",
) -> None:
    """Verify `backend` returns `Err(BackendLoweringFault)` on unsupported ops.

    Args:
        backend: Target compiler backend with a known domain/kernel op boundary.
        workload: Workload exercising an operator outside `backend`'s kernel set.
        dialect: Source frontend dialect producing the unsupported operator.
    """
    verified_ir = get_cached_verified_ir(workload, dialect)
    res = lower_ir_to_backend_artifact(verified_ir, backend)
    assert isinstance(res, Err)
    assert isinstance(res.error, BackendLoweringFault)
    assert res.error.backend_name == backend
    assert len(res.error.detail) > 0


def assert_edge_headless_payload_validation(
    edge_backend: EdgeBackendName,
    dialect: FrontendDialectId = "flax_nnx",
) -> None:
    """Verify `compile_and_validate_edge_payload_result` succeeds for `edge_backend`.

    Args:
        edge_backend: Target edge compiler backend literal.
        dialect: Source frontend dialect for the MLP `VerifiedWorkloadIr`.
    """
    verified_ir = get_cached_verified_ir("mlp", dialect)
    report = raise_on_zoo_err(
        compile_and_validate_edge_payload_result(verified_ir, edge_backend)
    )
    assert report.backend == edge_backend
    assert report.artifact_byte_length > 0


def assert_backend_aot_parity_or_skip(
    backend: CompilerBackendName,
    workloads: Sequence[WorkloadName] = ("mlp",),
    dialect: FrontendDialectId = "flax_nnx",
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> None:
    """Execute real AOT compilation & numerical parity on `backend`, or `pytest.skip`.

    Never builds or invokes simulators, emulators, or virtual devices: skips cleanly
    via `pytest.skip(reason)` whenever the physical GPU, native compiler, or optional
    third-party backend library is absent on the current host.

    Args:
        backend: Target compiler backend identifier.
        workloads: Sequence of workloads to compile and execute AOT.
        dialect: Source frontend dialect for `VerifiedWorkloadIr` lookup.
        rtol: Relative floating-point tolerance.
        atol: Absolute floating-point tolerance.
    """
    available, skip_reason = detect_backend_runtime_availability(backend)
    if not available:
        pytest.skip(skip_reason or f"Backend '{backend}' unavailable on this host.")
    for workload in workloads:
        verified_ir = get_cached_verified_ir(workload, dialect)
        report = raise_on_zoo_err(
            lower_and_verify_backend(
                verified_ir,
                backend,
                rtol=rtol,
                atol=atol,
            )
        )
        assert report.executed_aot is True
        assert report.skip_reason is None
        assert report.artifact_byte_length > 0
        assert report.verdict is not None
        assert report.verdict.matched is True


_COLUMNAR_IR_CACHE: list[VerifiedWorkloadIr] = []


def get_cached_columnar_elementwise_ir() -> VerifiedWorkloadIr:
    """Return a memoized 1-D affine `VerifiedWorkloadIr` for domain-array AOT suites.

    Returns:
        Certified `VerifiedWorkloadIr` computing `(input_0 * param_0) + param_1`.
    """
    if not _COLUMNAR_IR_CACHE:
        with EagerExecutionScope(True):
            x_arr = as_jax(jnp.asarray([1.0, -2.0, 3.5, 0.5]))
            scale_arr = as_jax(jnp.asarray([2.0, 0.5, -1.0, 4.0]))
            bias_arr = as_jax(jnp.asarray([0.25, -0.5, 1.0, -1.0]))
            ref_arr = (x_arr * scale_arr) + bias_arr
            bound: dict[str, SwitcherooTensor] = {
                "param_0": to_compiler_tensor(scale_arr),
                "param_1": to_compiler_tensor(bias_arr),
                "input_0": to_compiler_tensor(x_arr),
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
        proven = raise_on_zoo_err(
            upgrade_graph_to_fully_verified(graph, "mlp", "zero_jax")
        )
        contract = IrSemanticContract(
            workload="mlp",
            required_op_families=(frozenset({"Mul"}), frozenset({"Add"})),
            forbidden_op_patterns=(),
            min_input_arity=3,
            min_node_count=2,
            max_node_count=10,
            expected_output_shape=(4,),
        )
        verified = raise_on_zoo_validation(
            verify_ir_makes_sense(
                proven=proven,
                bound_inputs=bound,
                eager_ref=ref_arr,
                contract=contract,
                dialect="zero_jax",
            )
        )
        _COLUMNAR_IR_CACHE.append(verified)
    return _COLUMNAR_IR_CACHE[0]


def assert_domain_elementwise_aot_or_skip(
    backend: CompilerBackendName,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> None:
    """Execute 1-D domain-array (`sparse`/`awkward`/`pyarrow_compute`) AOT or skip.

    Args:
        backend: Domain-specialized compiler backend identifier.
        rtol: Relative floating-point tolerance.
        atol: Absolute floating-point tolerance.
    """
    verified_ir = get_cached_columnar_elementwise_ir()
    available, skip_reason = detect_backend_runtime_availability(backend)
    if not available:
        pytest.skip(skip_reason or f"Backend '{backend}' unavailable on this host.")
    report = raise_on_zoo_err(
        lower_and_verify_backend(
            verified_ir,
            backend,
            rtol=rtol,
            atol=atol,
        )
    )
    assert report.executed_aot is True
    assert report.skip_reason is None
    assert report.artifact_byte_length > 0
    assert report.verdict is not None
    assert report.verdict.matched is True
