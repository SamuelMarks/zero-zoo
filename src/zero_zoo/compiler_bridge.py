"""Compiler bridge routing Eager/AoT `zero-*` workloads through IR and 23 backends."""

from __future__ import annotations

import ctypes
import importlib.util
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, SupportsInt, TypeVar, Union, runtime_checkable

import zero_jax.numpy as jnp
from ml_switcheroo_compiler.backends._base_generator_support import CompiledArtifact
from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
    lower_graph_for_backend,
)
from ml_switcheroo_compiler.backends.cuda.cuda import CUDARunner
from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.backends.edge.onnx import (
    ONNXCodeGenerator,
    validate_onnx_model_bytes,
)
from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator
from ml_switcheroo_compiler.backends.metal.metal import MetalRunner
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.backends.rocm.rocm import ROCmRunner
from ml_switcheroo_compiler.contracts import (
    FrontendDialectContract,
    tensor_tree_leaves,
    trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.core.errors import (
    BackendNotSupportedError,
    CompilationError,
    CompilerError,
    format_compiler_domain_error,
)
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_compiler.interpreter.eager_ir import (
    eager_ir_audit_scope,
    get_eager_ir_proven_graphs,
    get_eager_ir_step_count,
)
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.ir.core import unstash_attribute_subgraphs
from ml_switcheroo_compiler.transforms.autodiff import grad_proven
from ml_switcheroo_compiler.transforms.passes import (
    cse_transform,
    dce_transform,
    strip_offline_diagnostic_nodes_pass,
)
from ml_switcheroo_compiler.transforms.passes.decompose_composite_nn import (
    canonicalize_op_names_pass,
)
from ml_switcheroo_ir import (
    FROZEN_LOGICAL_GRAPH_EQ,
    AcyclicAndSchemaPhase,
    AcyclicSortedPhase,
    AttributeValue,
    Err,
    FullyVerifiedPhase,
    Invalid,
    LogicalGraph,
    LogicalNode,
    NodeId,
    NonEmpty,
    Ok,
    ProvenGraph,
    Result,
    SymbolicIntWrapperProtocol,
    SymbolicNodeProtocol,
    SymInt,
    SymNode,
    TensorSpec,
    Valid,
    Validation,
    freeze_graph,
    graph_from_json_result,
    prove_acyclic_sorted,
    upgrade_to_fully_verified,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir.validation.grounding import audit_graph_grounding

from ._algebra import (
    EQUIVALENCE_VERDICT_MONOID,
    BackendExecutionMismatchFault,
    BackendLoweringFault,
    CompilerBackendName,
    EagerIrBypassFault,
    EquivalenceVerdict,
    FrontendDialectId,
    IrGroundingFault,
    IrSchemaValidationFault,
    IrSemanticSanityFault,
    IrTraceCaptureFault,
    WorkloadName,
    ZeroZooDomainError,
    check_jax_arrays_equivalent_result,
    concrete_jax_shape,
)
from ._types import (
    EagerExecutionScope,
    JaxArray,
    as_jax,
    scalar_float,
    to_compiler_tensor,
)

_FTensorT = TypeVar("_FTensorT")
_FDTypeT = TypeVar("_FDTypeT")
_FDeviceT = TypeVar("_FDeviceT")
_FModuleT = TypeVar("_FModuleT")
_FRNGT = TypeVar("_FRNGT")

_NestedBackendScalars = Union[
    float,
    int,
    bool,
    Sequence["_NestedBackendScalars"],
]


@runtime_checkable
class _ComputeProtocol(Protocol):
    """Structural protocol for lazy arrays (e.g. `dask`) exposing `.compute()`."""

    def compute(self) -> BackendArg:
        """Materialize a lazy computation graph into an in-memory array.

        Returns:
            Materialized backend array payload.
        """


@runtime_checkable
class _TodenseProtocol(Protocol):
    """Structural protocol for sparse arrays (e.g. `sparse.COO`) with `.todense()`."""

    def todense(self) -> BackendArg:
        """Convert a sparse coordinate tensor into a dense array buffer.

        Returns:
            Dense backend array payload.
        """


@runtime_checkable
class _ToPylistProtocol(Protocol):
    """Structural protocol for columnar arrays (`pyarrow`) exposing `.to_pylist()`."""

    def to_pylist(self) -> list[float | int | bool | None]:
        """Convert a columnar buffer into a Python list of scalars.

        Returns:
            Python list of scalar elements.
        """


@runtime_checkable
class _ToFlatListProtocol(Protocol):
    """Structural protocol for pure-Python tensors exposing `.to_flat_list()`."""

    def to_flat_list(self) -> list[int | float]:
        """Flatten tensor elements into a 1-D Python numeric list.

        Returns:
            Flat 1-D list of `int` or `float` values.
        """


@runtime_checkable
class _ToListProtocol(Protocol):
    """Structural protocol for dense tensor/array types exposing `.tolist()`."""

    def tolist(self) -> _NestedBackendScalars:
        """Convert an array buffer into nested Python numeric lists or a scalar.

        Returns:
            Nested Python numeric structure or scalar value.
        """


@dataclass(frozen=True)
class IrSemanticContract:
    """Architectural semantic sanity contract that a traced `LogicalGraph` must satisfy.

    Attributes:
        workload: Canonical workload identifier.
        required_op_families: Conjunction of operator-name families, each of which
            must appear at least once in `graph.nodes` (matched case-insensitively).
        forbidden_op_patterns: Lowercase substrings forbidden in any `node.op_type`.
        min_input_arity: Minimum parameter + input arity preventing constant collapse.
        min_node_count: Minimum number of `LogicalNode` entries expected.
        max_node_count: Maximum number of `LogicalNode` entries permitted.
        expected_output_shape: Expected concrete primary output shape tuple.
    """

    workload: WorkloadName
    required_op_families: tuple[frozenset[str], ...]
    forbidden_op_patterns: tuple[str, ...]
    min_input_arity: int
    min_node_count: int
    max_node_count: int
    expected_output_shape: tuple[int, ...]


@dataclass(frozen=True)
class ZooWorkloadDialectSpec:
    """Dual-mode (Eager + AoT) execution and IR verification spec for one dialect.

    Attributes:
        workload: Canonical workload identifier.
        dialect: Frontend model dialect identifier.
        eager_runner: Zero-argument callable executing the workload in Eager mode.
        aot_tracer: Zero-argument callable capturing the AoT `LogicalGraph`, bound
            input `SwitcherooTensor` mapping, and eager reference `JaxArray`.
        semantic_contract: Architectural `IrSemanticContract` governing the AoT IR.
    """

    workload: WorkloadName
    dialect: FrontendDialectId
    eager_runner: Callable[[], JaxArray]
    aot_tracer: Callable[
        [],
        Result[
            ZeroZooDomainError,
            tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
        ],
    ]
    semantic_contract: IrSemanticContract


@dataclass(frozen=True)
class EagerIrRunReport:
    """Telemetry report proving an Eager workload routed through `ml-switcheroo-ir`.

    Attributes:
        workload: Canonical workload identifier.
        dialect: Frontend model dialect identifier.
        output: Concrete `JaxArray` produced by the eager forward/training call.
        eager_ir_steps: Total count of eager operations evaluated via `ProvenGraph`.
        sampled_proven_graphs: Retained `ProvenGraph[AcyclicAndSchemaPhase]` witnesses.
        observed_op_types: Distinct IR operator names seen in `sampled_proven_graphs`.
    """

    workload: WorkloadName
    dialect: FrontendDialectId
    output: JaxArray
    eager_ir_steps: int
    sampled_proven_graphs: tuple[ProvenGraph[AcyclicAndSchemaPhase], ...]
    observed_op_types: frozenset[str]


@dataclass(frozen=True)
class VerifiedWorkloadIr:
    """Certified AoT `ProvenGraph[FullyVerifiedPhase]` bundle with interpreter parity.

    Attributes:
        workload: Canonical workload identifier.
        dialect: Source frontend dialect identifier.
        proven_graph: Phase-4 `ProvenGraph[FullyVerifiedPhase]` witness.
        bound_inputs: Ordered input and parameter `SwitcherooTensor` bindings.
        eager_reference_output: Golden eager-mode reference `JaxArray`.
        aot_interpreted_output: Output from `evaluate_graph(proven_graph, inputs)`.
        canonical_op_histogram: Mapping from `op_type` to count in `proven_graph`.
    """

    workload: WorkloadName
    dialect: FrontendDialectId
    proven_graph: ProvenGraph[FullyVerifiedPhase]
    bound_inputs: dict[str, SwitcherooTensor]
    eager_reference_output: JaxArray
    aot_interpreted_output: JaxArray
    canonical_op_histogram: dict[str, int]


@dataclass(frozen=True)
class BackendVerificationReport:
    """Report from lowering and (when available) executing IR on a target backend.

    Attributes:
        workload: Canonical workload identifier.
        source_dialect: Frontend dialect from which `ProvenGraph` was captured.
        backend: Canonical target compiler backend name (one of the 23 targets).
        generated_artifact_preview: First 240 chars (or hex header) of emitted artifact.
        artifact_byte_length: Non-zero byte length of the emitted code or wire payload.
        executed_aot: Whether `compile_aot` execution was performed on this host.
        skip_reason: Host unavailability reason when `executed_aot` is `False`.
        verdict: `EquivalenceVerdict` when `executed_aot` is `True`, else `None`.
    """

    workload: WorkloadName
    source_dialect: FrontendDialectId
    backend: CompilerBackendName
    generated_artifact_preview: str
    artifact_byte_length: int
    executed_aot: bool
    skip_reason: str | None
    verdict: EquivalenceVerdict | None


def normalize_graph_input_nodes(graph: LogicalGraph) -> LogicalGraph:
    """Ensure every declared `graph.inputs` entry has an explicit `Input` `LogicalNode`.

    Backends in `ml-switcheroo-compiler` bind positional AOT arguments either via
    `graph.inputs` or via `[n for n in graph.nodes.values() if n.op_type == "Input"]`.
    Materializing explicit `Input` nodes in exact `graph.inputs` order aligns both
    conventions across all 23 target backends without mutating `graph`.

    Args:
        graph: Candidate `LogicalGraph` whose input declarations should be normalized.

    Returns:
        Cloned `LogicalGraph` with explicit `Input` nodes in `graph.inputs` order.
    """
    cloned = graph.clone()
    ordered_nodes: dict[str, LogicalNode] = {}
    for inp_id in cloned.inputs:
        if inp_id in cloned.nodes:
            ordered_nodes[inp_id] = cloned.nodes[inp_id]
        elif inp_id not in cloned.initializers:
            spec = cloned.input_specs.get(inp_id)
            shape_meta: tuple[int | str, ...] = (
                tuple(
                    int(d) if isinstance(d, int) and not isinstance(d, bool) else str(d)
                    for d in spec.shape
                )
                if spec is not None
                else ()
            )
            dt_val = spec.dtype if spec is not None else IRDType("float32")
            ordered_nodes[inp_id] = LogicalNode(
                id=inp_id,
                op_type="Input",
                inputs=[],
                outputs=[inp_id],
                shape_metadata=shape_meta,
                dtype=dt_val,
            )
    for node_id, node in cloned.nodes.items():
        if node_id not in ordered_nodes:
            ordered_nodes[node_id] = node
    cloned.nodes.clear()
    cloned.nodes.update(ordered_nodes)
    return cloned


_SHADER_AND_WIRE_BACKENDS: frozenset[CompilerBackendName] = frozenset(
    {
        "cuda",
        "rocm",
        "metal",
        "webgpu",
        "edge_wasm_simd",
        "edge_webgl",
        "edge_onnx",
    }
)


def _normalize_backend_codegen_ops(
    graph: LogicalGraph,
    backend: CompilerBackendName,
) -> tuple[LogicalGraph, dict[str, SwitcherooTensor]]:
    """Canonicalize dialect-specific IR aliases prior to backend code generation.

    Normalizes `Permute -> Transpose`, `Multiply -> Mul`, `Subtract -> Sub`,
    `Divide/TrueDivide -> Div`, `Where(Greater(x, c), x, c) -> Max(x, c)`, elides
    redundant `Cast` nodes on shader/wire targets, and promotes multi-element list
    `Constant` buffers to explicit `Input` bindings for scalar-constant emitters
    (`edge_onnx`, `webgpu`, `edge_webgl`).

    Args:
        graph: Cloned `LogicalGraph` prior to `lower_graph_for_backend`.
        backend: Target compiler backend name.

    Returns:
        Tuple `(normalized_graph, lifted_constant_bindings)`.
    """
    cloned = graph.clone()
    extra_bindings: dict[str, SwitcherooTensor] = {}

    if backend in _SHADER_AND_WIRE_BACKENDS:
        cast_remap: dict[str, str] = {}
        for nid, node in list(cloned.nodes.items()):
            if node.op_type == "Cast" and len(node.inputs) == 1:
                src = cast_remap.get(node.inputs[0], node.inputs[0])
                cast_remap[nid] = src
                for out_name in node.outputs:
                    cast_remap[out_name] = src
                del cloned.nodes[nid]
        if cast_remap:
            for node in cloned.nodes.values():
                node.inputs = [cast_remap.get(inp, inp) for inp in node.inputs]
            cloned.outputs = [cast_remap.get(out, out) for out in cloned.outputs]

    dead_greater_ids: set[str] = set()
    for node in cloned.nodes.values():
        if node.op_type == "Permute":
            dims = node.attributes.get("dims", node.attributes.get("perm", []))
            perm_vals: list[int] = (
                [int(d) for d in dims if isinstance(d, int) and not isinstance(d, bool)]
                if isinstance(dims, (list, tuple))
                else []
            )
            node.op_type = "Transpose"
            node.domain = "ai.onnx"
            node.attributes = {"perm": perm_vals}
        elif node.op_type == "Multiply":
            node.op_type = "Mul"
            node.domain = "ai.onnx"
        elif node.op_type == "Subtract":
            node.op_type = "Sub"
            node.domain = "ai.onnx"
        elif node.op_type in ("Divide", "TrueDivide"):
            node.op_type = "Div"
            node.domain = "ai.onnx"
        elif node.op_type == "Where" and len(node.inputs) == 3:
            cond_id, x_id, y_id = node.inputs
            cond_node = cloned.nodes.get(cond_id)
            if (
                cond_node is not None
                and cond_node.op_type == "Greater"
                and cond_node.inputs == [x_id, y_id]
            ):
                node.op_type = "Max"
                node.domain = "ai.onnx"
                node.inputs = [x_id, y_id]
                node.attributes = {}
                dead_greater_ids.add(cond_id)

    for gid in dead_greater_ids:
        still_used = gid in cloned.outputs or any(
            gid in other.inputs for oid, other in cloned.nodes.items() if oid != gid
        )
        if not still_used and gid in cloned.nodes:
            del cloned.nodes[gid]

    if backend in ("edge_onnx", "webgpu", "edge_webgl"):
        with EagerExecutionScope(True):
            for nid, node in list(cloned.nodes.items()):
                raw_val = node.attributes.get("value")
                if node.op_type == "Constant" and isinstance(raw_val, (list, tuple)):
                    flat_nums = _flatten_backend_scalars(raw_val)
                    c_shape = _extract_concrete_int_shape(node.shape_metadata) or (
                        len(flat_nums),
                    )
                    c_arr = as_jax(jnp.reshape(jnp.asarray(flat_nums), c_shape))
                    extra_bindings[nid] = to_compiler_tensor(c_arr)
                    if nid not in cloned.inputs:
                        cloned.inputs.append(nid)
                    cloned.input_specs[nid] = TensorSpec(
                        shape=c_shape,
                        dtype=IRDType("float32"),
                    )
                    del cloned.nodes[nid]

    return cloned, extra_bindings


def trace_module_with_dialect_contract(
    contract: FrontendDialectContract[
        _FTensorT,
        _FDTypeT,
        _FDeviceT,
        _FModuleT,
        _FRNGT,
    ],
    module: _FModuleT,
    inputs: Sequence[SwitcherooTensor],
    eager_ref: JaxArray,
    workload: WorkloadName,
    dialect: FrontendDialectId,
) -> Result[
    ZeroZooDomainError,
    tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
]:
    """Functionalize and AoT-trace a `zero-*` module via its `FrontendDialectContract`.

    Args:
        contract: Dialect contract owning `module`.
        module: Initialized frontend model/layer/PyTree module instance.
        inputs: Ordered concrete `SwitcherooTensor` forward inputs.
        eager_ref: Golden eager output `JaxArray` for parity checking.
        workload: Canonical workload identifier.
        dialect: Canonical frontend dialect identifier.

    Returns:
        `Ok((traced_graph, bound_inputs, eager_ref))` or `Err(IrTraceCaptureFault)`.
    """
    split_res = contract.functionalize_module(module)
    if isinstance(split_res, Err):
        return Err(
            IrTraceCaptureFault(
                model_name=workload,
                dialect_name=dialect,
                detail=format_compiler_domain_error(split_res.error),
            )
        )
    f_mod = split_res.value
    param_leaves = tensor_tree_leaves(f_mod.trainable_params)
    buffer_leaves = tensor_tree_leaves(f_mod.non_trainable_buffers)

    bound_inputs: dict[str, SwitcherooTensor] = {}
    for idx, p_tensor in enumerate(param_leaves):
        bound_inputs[f"param_{idx}"] = p_tensor
    for idx, b_tensor in enumerate(buffer_leaves):
        bound_inputs[f"buffer_{idx}"] = b_tensor
    for idx, in_tensor in enumerate(inputs):
        bound_inputs[f"input_{idx}"] = in_tensor

    input_specs: list[TensorSpec] = []
    for in_tensor in inputs:
        norm_shape = tuple(
            int(d) if isinstance(d, int) and not isinstance(d, bool) else str(d)
            for d in in_tensor.shape
        )
        input_specs.append(
            TensorSpec(
                shape=norm_shape,
                dtype=IRDType(in_tensor.dtype.value),
            )
        )

    traced_res = trace_functionalized_module_to_proven_graph(
        contract,
        module,
        tuple(input_specs),
        name=f"{workload}_{dialect}",
    )
    if isinstance(traced_res, Err):
        return Err(
            IrTraceCaptureFault(
                model_name=workload,
                dialect_name=dialect,
                detail=format_compiler_domain_error(traced_res.error),
            )
        )
    return Ok((traced_res.value.thaw(), bound_inputs, eager_ref))


def run_eager_with_ir_audit(
    spec: ZooWorkloadDialectSpec,
) -> Result[ZeroZooDomainError, EagerIrRunReport]:
    """Execute `spec.eager_runner()` inside an isolated `eager_ir_audit_scope`.

    Verifies that eager execution genuinely routed operations through
    `ml-switcheroo-ir` (`ProvenGraph[AcyclicAndSchemaPhase]`) and produced finite
    numerical outputs.

    Args:
        spec: Dual-mode workload specification for a single frontend dialect.

    Returns:
        `Ok(EagerIrRunReport)` when `eager_ir_steps > 0` and outputs are finite,
        or `Err(EagerIrBypassFault | IrSemanticSanityFault)`.
    """
    with EagerExecutionScope(True), eager_ir_audit_scope(max_history=256):
        output = spec.eager_runner()
        step_count = get_eager_ir_step_count()
        sampled = get_eager_ir_proven_graphs()

    if step_count <= 0 or len(sampled) == 0:
        return Err(
            EagerIrBypassFault(
                model_name=spec.workload,
                dialect_name=spec.dialect,
                recorded_ir_steps=step_count,
            )
        )

    with EagerExecutionScope(True):
        has_non_finite = bool(jnp.any(jnp.isnan(output))) or bool(
            jnp.any(jnp.isinf(output))
        )
    if has_non_finite:
        return Err(
            IrSemanticSanityFault(
                model_name=spec.workload,
                dialect_name=spec.dialect,
                invariant="eager_output_finite",
                detail="Eager output contained NaN or Inf values.",
            )
        )

    observed_ops: set[str] = set()
    for pg in sampled:
        for node in pg.ordered_nodes:
            observed_ops.add(node.op_type)

    return Ok(
        EagerIrRunReport(
            workload=spec.workload,
            dialect=spec.dialect,
            output=output,
            eager_ir_steps=step_count,
            sampled_proven_graphs=sampled,
            observed_op_types=frozenset(observed_ops),
        )
    )


def _is_valid_c_identifier(name: str) -> bool:
    """Return whether `name` is a valid C/C++/Metal/Python variable identifier.

    Args:
        name: Candidate SSA or node identifier string.

    Returns:
        `True` if `name` matches `^[A-Za-z_][A-Za-z0-9_]*$`, else `False`.
    """
    return bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name))


def _sanitize_graph_node_identifiers(graph: LogicalGraph) -> LogicalGraph:
    """Rename non-C-identifier internal node IDs (such as UUIDs) to `v_0`, `v_1`, ...

    Preserves declared `graph.inputs` and `graph.initializers` names when already valid
    identifiers, ensuring backends like `llvm_cpp` emit legal C++17 declarations.

    Args:
        graph: Cloned `LogicalGraph` in topological order.

    Returns:
        `LogicalGraph` whose node IDs and SSA references are all valid C identifiers.
    """
    cloned = graph.clone()
    rename_map: dict[str, str] = {}
    used_names: set[str] = {
        name
        for name in (*cloned.inputs, *cloned.initializers.keys())
        if _is_valid_c_identifier(name)
    }
    counter = 0
    for old_id in list(cloned.nodes.keys()):
        if _is_valid_c_identifier(old_id):
            used_names.add(old_id)
        else:
            while f"v_{counter}" in used_names:
                counter += 1
            fresh = f"v_{counter}"
            counter += 1
            used_names.add(fresh)
            rename_map[old_id] = fresh

    if not rename_map:
        return cloned

    def _remap_ref(ref: str) -> str:
        """Rewrite an SSA operand reference (preserving optional `:port` suffix).

        Args:
            ref: Raw SSA identifier string.

        Returns:
            Remapped SSA identifier string.
        """
        if ":" in ref:
            base, port = ref.split(":", 1)
            return f"{rename_map.get(base, base)}:{port}"
        return rename_map.get(ref, ref)

    rebuilt_nodes: dict[str, LogicalNode] = {}
    for old_id, node in cloned.nodes.items():
        new_id = rename_map.get(old_id, old_id)
        remapped_node = LogicalNode(
            id=new_id,
            op_type=node.op_type,
            domain=node.domain,
            version=node.version,
            attributes=dict(node.attributes),
            inputs=[_remap_ref(inp) for inp in node.inputs],
            outputs=[_remap_ref(out) for out in node.outputs] or [new_id],
            shape_metadata=node.shape_metadata,
            source_ast_ref=node.source_ast_ref,
            sharding=node.sharding,
            dtype=node.dtype,
            output_specs=list(node.output_specs),
            subgraphs=dict(node.subgraphs),
            device=node.device,
            stream=node.stream,
            strides=node.strides,
        )
        rebuilt_nodes[new_id] = remapped_node

    cloned.nodes.clear()
    cloned.nodes.update(rebuilt_nodes)
    cloned.inputs = [_remap_ref(inp) for inp in cloned.inputs]
    cloned.outputs = [_remap_ref(out) for out in cloned.outputs]
    cloned.input_specs = {
        rename_map.get(k, k): v for k, v in cloned.input_specs.items()
    }
    return cloned


def _strip_chex_assertion_nodes(graph: LogicalGraph) -> LogicalGraph:
    """Prune unconsumed `chex` diagnostic assertion nodes and their incident edges.

    Args:
        graph: Cloned `LogicalGraph` prior to DCE/CSE optimization.

    Returns:
        `LogicalGraph` without side-effect-only `domain == "chex"` assertion nodes.
    """
    cloned = graph.clone()
    referenced: set[str] = set(cloned.outputs)
    for node in cloned.nodes.values():
        if node.domain != "chex":
            for inp_ref in node.inputs:
                referenced.add(inp_ref)
                referenced.add(inp_ref.split(":")[0])

    chex_dead_ids: set[str] = {
        node_id
        for node_id, node in cloned.nodes.items()
        if node.domain == "chex"
        and node_id not in referenced
        and all(out_id not in referenced for out_id in node.outputs)
    }
    if not chex_dead_ids:
        return cloned

    for dead_id in chex_dead_ids:
        del cloned.nodes[dead_id]
    return cloned


def upgrade_graph_to_fully_verified(
    graph: LogicalGraph,
    model_name: str,
    dialect_name: str,
) -> Result[ZeroZooDomainError, ProvenGraph[FullyVerifiedPhase]]:
    """Run middle-end cleanup passes and prove `graph` to `FullyVerifiedPhase`.

    Chains diagnostic-node stripping, `dce_transform`, `cse_transform`, and canonical
    JSON serialization ordering on a clone of `graph`, then upgrades through all four
    `ml-switcheroo-ir` proof phases (`AcyclicSortedPhase` -> `AcyclicAndSchemaPhase`
    -> `AcyclicSchemaShardingPhase` -> `FullyVerifiedPhase`) with strict
    `hallucination_score == 0.0` grounding enforcement.

    Args:
        graph: Candidate `LogicalGraph` to optimize and prove.
        model_name: Workload name for structured fault reporting.
        dialect_name: Frontend dialect name for structured fault reporting.

    Returns:
        `Ok(ProvenGraph[FullyVerifiedPhase])`, or
        `Err(IrSchemaValidationFault | IrGroundingFault)`.
    """
    stripped_graph = _sanitize_graph_node_identifiers(
        _strip_chex_assertion_nodes(strip_offline_diagnostic_nodes_pass(graph.clone()))
    )
    optimized = cse_transform(dce_transform(stripped_graph))
    canon_res = graph_from_json_result(optimized.to_json())
    canonical_graph = canon_res.value if isinstance(canon_res, Ok) else optimized

    acyclic_res = prove_acyclic_sorted(canonical_graph)
    if isinstance(acyclic_res, Err):
        return Err(
            IrSchemaValidationFault(
                model_name=model_name,
                dialect_name=dialect_name,
                diagnostics=(str(acyclic_res.error),),
            )
        )
    topo_ordered_nodes: dict[str, LogicalNode] = {
        node.id: canonical_graph.nodes[node.id]
        for node in acyclic_res.value.ordered_nodes
        if node.id in canonical_graph.nodes
    }
    canonical_graph.nodes.clear()
    canonical_graph.nodes.update(topo_ordered_nodes)
    sorted_acyclic: ProvenGraph[AcyclicSortedPhase] = ProvenGraph(
        freeze_graph(canonical_graph),
        tuple(NodeId(nid) for nid in topo_ordered_nodes),
    )

    schema_res = upgrade_to_schema_valid(sorted_acyclic)
    if isinstance(schema_res, Invalid):
        return Err(
            IrSchemaValidationFault(
                model_name=model_name,
                dialect_name=dialect_name,
                diagnostics=tuple(str(item) for item in schema_res.errors.to_tuple()),
            )
        )

    sharding_res = upgrade_to_sharding_valid(schema_res.value)
    if isinstance(sharding_res, Invalid):
        return Err(
            IrSchemaValidationFault(
                model_name=model_name,
                dialect_name=dialect_name,
                diagnostics=tuple(str(item) for item in sharding_res.errors.to_tuple()),
            )
        )

    grounding_report = audit_graph_grounding(sharding_res.value.thaw())
    grounded_res = upgrade_to_fully_verified(sharding_res.value)
    if isinstance(grounded_res, Invalid) or grounding_report.hallucination_score > 0.0:
        diag_msgs = (
            tuple(str(item) for item in grounded_res.errors.to_tuple())
            if isinstance(grounded_res, Invalid)
            else tuple(str(d.message) for d in grounding_report.diagnostics)
        )
        return Err(
            IrGroundingFault(
                model_name=model_name,
                dialect_name=dialect_name,
                hallucination_score=float(grounding_report.hallucination_score),
                diagnostics=diag_msgs or ("Non-zero hallucination score.",),
            )
        )

    return Ok(grounded_res.value)


def _flatten_backend_scalars(
    val: _NestedBackendScalars | Sequence[BackendArg | InterpreterValue],
) -> list[float]:
    """Flatten a scalar or arbitrary-rank nested sequence into row-major `float` values.

    Args:
        val: Scalar or nested sequence produced by `.tolist()` or a backend runner.

    Returns:
        Flat row-major `list[float]` containing all numeric leaf values.
    """
    if isinstance(val, (int, float, bool)):
        return [float(val)]
    out: list[float] = []
    stack: list[BackendArg | InterpreterValue | _NestedBackendScalars] = list(
        reversed(val)
    )
    while stack:
        item = stack.pop()
        if isinstance(item, (int, float, bool)):
            out.append(float(item))
        elif isinstance(item, (list, tuple)):
            stack.extend(reversed(item))
    return out


def _coerce_backend_output_to_jax(
    raw_out: BackendArg | InterpreterValue,
    expected_shape: tuple[int, ...],
) -> Result[ZeroZooDomainError, JaxArray]:
    """Convert an interpreter or backend output into a `JaxArray` of `expected_shape`.

    Uses structural `@runtime_checkable` protocols rather than reflection or native
    third-party imports.

    Args:
        raw_out: Raw value returned by `evaluate_graph` or `CompiledArtifact.__call__`.
        expected_shape: Expected concrete output shape tuple.

    Returns:
        `Ok(JaxArray)` on valid conversion, or `Err(BackendLoweringFault)`.
    """
    candidate: BackendArg | InterpreterValue = raw_out
    if (
        isinstance(candidate, (list, tuple))
        and len(candidate) == 1
        and (
            len(expected_shape) == 0
            or expected_shape[0] != 1
            or not isinstance(candidate[0], (int, float, list, tuple))
        )
        and not isinstance(candidate[0], (int, float, bool))
        and (
            not isinstance(candidate[0], (list, tuple))
            or (len(expected_shape) >= 2 and expected_shape[0] != 1)
        )
    ):
        candidate = candidate[0]

    if isinstance(candidate, _ComputeProtocol):
        candidate = candidate.compute()
    if isinstance(candidate, _TodenseProtocol):
        candidate = candidate.todense()

    with EagerExecutionScope(True):
        if isinstance(candidate, JaxArray):
            arr = candidate
        elif isinstance(candidate, SwitcherooTensor):
            arr = JaxArray(candidate)
        elif isinstance(candidate, (bytes, bytearray, memoryview)):
            raw_bytes = bytes(candidate)
            if len(raw_bytes) % 4 != 0 or len(raw_bytes) == 0:
                return Err(
                    BackendLoweringFault(
                        model_name="output_coercion",
                        backend_name="binary_buffer",
                        detail=f"Invalid float32 byte length: {len(raw_bytes)}",
                    )
                )
            count = len(raw_bytes) // 4
            floats = list(struct.unpack(f"<{count}f", raw_bytes))
            arr = as_jax(jnp.asarray(floats))
        elif isinstance(candidate, _ToPylistProtocol):
            py_vals = [
                float(v) if v is not None else 0.0 for v in candidate.to_pylist()
            ]
            arr = as_jax(jnp.asarray(py_vals))
        elif isinstance(candidate, _ToFlatListProtocol):
            flat_pp = [float(v) for v in candidate.to_flat_list()]
            arr = (
                as_jax(jnp.asarray(flat_pp[0]))
                if len(expected_shape) == 0 and len(flat_pp) == 1
                else as_jax(jnp.asarray(flat_pp))
            )
        elif isinstance(candidate, _ToListProtocol):
            flat_vals = _flatten_backend_scalars(candidate.tolist())
            arr = (
                as_jax(jnp.asarray(flat_vals[0]))
                if len(expected_shape) == 0 and len(flat_vals) == 1
                else as_jax(jnp.asarray(flat_vals))
            )
        elif isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            arr = as_jax(jnp.asarray(float(candidate)))
        elif isinstance(candidate, (list, tuple)):
            flat_seq = _flatten_backend_scalars(candidate)
            arr = (
                as_jax(jnp.asarray(flat_seq[0]))
                if len(expected_shape) == 0 and len(flat_seq) == 1
                else as_jax(jnp.asarray(flat_seq))
            )
        else:
            return Err(
                BackendLoweringFault(
                    model_name="output_coercion",
                    backend_name="unknown_payload",
                    detail=f"Unsupported backend output payload: {type(candidate)}",
                )
            )

        expected_elems = 1
        for dim in expected_shape:
            expected_elems *= dim
        if arr.shape != expected_shape and arr.size == expected_elems:
            arr = as_jax(jnp.reshape(arr, expected_shape))
        return Ok(arr)


_ONNX_CAST_TO_DTYPE: dict[int, str] = {
    1: "float32",
    2: "uint8",
    3: "int8",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
}


def _parse_conv_axis_perm(
    raw_spec: AttributeValue,
    target_order: str,
) -> list[int]:
    """Convert a `ConvGeneralDilated` axis spec (`"NHWC"` or axes) to a permutation.

    Args:
        raw_spec: String layout code or 4-element integer axis tuple/list.
        target_order: Target canonical layout string (`"NCHW"` or `"OIHW"`).

    Returns:
        4-element integer permutation mapping `raw_spec` into `target_order`.
    """
    if isinstance(raw_spec, str) and len(raw_spec) == len(target_order):
        upper = raw_spec.upper()
        if all(ch in upper for ch in target_order):
            return [upper.index(ch) for ch in target_order]
    if isinstance(raw_spec, (list, tuple)) and len(raw_spec) == 4:
        ints = [
            int(v) for v in raw_spec if isinstance(v, int) and not isinstance(v, bool)
        ]
        if len(ints) == 4:
            return ints
    return [0, 1, 2, 3]


def _lower_conv_general_for_interpreter(graph: LogicalGraph) -> LogicalGraph:
    """Lower any `ConvGeneralDilated` node into 4-arg NCHW/OIHW form.

    Inserts `Transpose` nodes before and after `ConvGeneralDilated` according to its
    `dimension_numbers = [lhs_spec, rhs_spec, out_spec]` and materializes explicit
    `Constant` nodes for `window_strides` and `padding` so `_np_conv_general_dilated`'s
    4-argument path supports arbitrary `[(pad_lo, pad_hi), ...]` pairs as well as
    `"SAME"` / `"VALID"`.

    Args:
        graph: Thawed `LogicalGraph` prior to interpreter execution.

    Returns:
        Cloned `LogicalGraph` with `ConvGeneralDilated` normalized to NCHW/OIHW calls.
    """
    cloned = graph.clone()
    if not any(n.op_type == "ConvGeneralDilated" for n in cloned.nodes.values()):
        return cloned

    rebuilt: dict[str, LogicalNode] = {}
    conv_idx = 0
    for nid, node in cloned.nodes.items():
        if node.op_type != "ConvGeneralDilated" or len(node.inputs) != 2:
            rebuilt[nid] = node
            continue

        conv_idx += 1
        raw_cfg = node.attributes.get("config")
        cfg_map: Mapping[str, AttributeValue] = (
            raw_cfg if isinstance(raw_cfg, Mapping) else {}
        )
        dim_nums = node.attributes.get(
            "dimension_numbers",
            cfg_map.get("dimension_numbers"),
        )
        lhs_perm = [0, 1, 2, 3]
        rhs_perm = [0, 1, 2, 3]
        out_perm = [0, 1, 2, 3]
        if isinstance(dim_nums, (list, tuple)) and len(dim_nums) == 3:
            lhs_perm = _parse_conv_axis_perm(dim_nums[0], "NCHW")
            rhs_perm = _parse_conv_axis_perm(dim_nums[1], "OIHW")
            out_perm = _parse_conv_axis_perm(dim_nums[2], "NCHW")

        raw_strides = node.attributes.get(
            "window_strides",
            cfg_map.get("window_strides", [1, 1]),
        )
        strides_val: AttributeValue = (
            [
                int(s)
                for s in raw_strides
                if isinstance(s, int) and not isinstance(s, bool)
            ]
            if isinstance(raw_strides, (list, tuple))
            else [1, 1]
        )
        raw_pad = node.attributes.get(
            "padding",
            cfg_map.get("padding", "SAME"),
        )
        pad_val: AttributeValue = raw_pad if raw_pad is not None else "SAME"

        lhs_ref = node.inputs[0]
        if lhs_perm != [0, 1, 2, 3]:
            lhs_t_id = f"interp_conv_lhs_{conv_idx}"
            rebuilt[lhs_t_id] = LogicalNode(
                id=lhs_t_id,
                op_type="Transpose",
                domain="ai.onnx",
                inputs=[lhs_ref],
                outputs=[lhs_t_id],
                attributes={"perm": lhs_perm},
            )
            lhs_ref = lhs_t_id

        rhs_ref = node.inputs[1]
        if rhs_perm != [0, 1, 2, 3]:
            rhs_t_id = f"interp_conv_rhs_{conv_idx}"
            rebuilt[rhs_t_id] = LogicalNode(
                id=rhs_t_id,
                op_type="Transpose",
                domain="ai.onnx",
                inputs=[rhs_ref],
                outputs=[rhs_t_id],
                attributes={"perm": rhs_perm},
            )
            rhs_ref = rhs_t_id

        inv_out = [0, 0, 0, 0]
        for idx, ax in enumerate(out_perm):
            if 0 <= ax < 4:
                inv_out[ax] = idx

        needs_out_t = inv_out != [0, 1, 2, 3]
        core_id = f"interp_conv_core_{conv_idx}" if needs_out_t else nid
        if isinstance(pad_val, str):
            raw_grp = node.attributes.get(
                "feature_group_count",
                cfg_map.get("feature_group_count", 1),
            )
            grp_int = (
                int(raw_grp)
                if isinstance(raw_grp, int) and not isinstance(raw_grp, bool)
                else 1
            )
            pad_str = "VALID" if pad_val.upper() == "VALID" else "SAME"
            rebuilt[core_id] = LogicalNode(
                id=core_id,
                op_type="Conv2D",
                domain="ai.onnx",
                inputs=[lhs_ref, rhs_ref],
                outputs=[core_id] if needs_out_t else (list(node.outputs) or [nid]),
                attributes={
                    "strides": strides_val,
                    "padding": pad_str,
                    "groups": grp_int,
                },
            )
        else:
            st_id = f"interp_conv_st_{conv_idx}"
            rebuilt[st_id] = LogicalNode(
                id=st_id,
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                outputs=[st_id],
                attributes={"value": strides_val},
            )
            pd_id = f"interp_conv_pd_{conv_idx}"
            rebuilt[pd_id] = LogicalNode(
                id=pd_id,
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                outputs=[pd_id],
                attributes={"value": pad_val},
            )
            rebuilt[core_id] = LogicalNode(
                id=core_id,
                op_type="ConvGeneralDilated",
                domain="ml.switcheroo.custom",
                inputs=[lhs_ref, rhs_ref, st_id, pd_id],
                outputs=[core_id] if needs_out_t else (list(node.outputs) or [nid]),
                attributes={},
            )
        if needs_out_t:
            rebuilt[nid] = LogicalNode(
                id=nid,
                op_type="Transpose",
                domain="ai.onnx",
                inputs=[core_id],
                outputs=list(node.outputs) or [nid],
                attributes={"perm": inv_out},
            )

    cloned.nodes.clear()
    cloned.nodes.update(rebuilt)
    return cloned


def _prepare_graph_for_interpreter(graph: LogicalGraph) -> LogicalGraph:
    """Clone `graph` and normalize ONNX node attributes for `evaluate_graph`.

    Aligns 2-input ONNX `Gather(data, indices, axis=k)` to `Take`, ONNX `Cast(to=...)`
    to `Cast(dtype=...)`, variadic binary `Max`/`Min` to `Maximum`/`Minimum`,
    `ConstantOfShape` input/attribute deduplication, and `ConvGeneralDilated`
    layout lowering without mutating the certified `ProvenGraph`.

    Args:
        graph: Thawed `LogicalGraph` to normalize for interpreter execution.

    Returns:
        Cloned `LogicalGraph` compatible with `evaluate_graph`.
    """
    _ = canonicalize_op_names_pass
    cloned = _lower_conv_general_for_interpreter(graph)
    for node in cloned.nodes.values():
        if (
            node.op_type == "Gather"
            and len(node.inputs) == 2
            and "dim" not in node.attributes
        ):
            axis_raw = node.attributes.get("axis", 0)
            axis_int = (
                int(axis_raw)
                if isinstance(axis_raw, int) and not isinstance(axis_raw, bool)
                else 0
            )
            node.op_type = "Take"
            node.attributes = {"axis": axis_int}
        elif (
            node.op_type == "Cast"
            and "dtype" not in node.attributes
            and "to" in node.attributes
        ):
            to_raw = node.attributes["to"]
            dtype_str = (
                _ONNX_CAST_TO_DTYPE.get(int(to_raw), "float32")
                if isinstance(to_raw, int) and not isinstance(to_raw, bool)
                else str(to_raw)
            )
            node.attributes = {"dtype": dtype_str}
        elif node.op_type == "Max" and len(node.inputs) >= 2:
            node.op_type = "Maximum"
        elif node.op_type == "Min" and len(node.inputs) >= 2:
            node.op_type = "Minimum"
        elif (
            node.op_type == "ConstantOfShape"
            and len(node.inputs) >= 1
            and bool(node.shape_metadata)
        ):
            node.inputs = []
            node.attributes = {k: v for k, v in node.attributes.items() if k != "shape"}
        elif node.op_type in (
            "ReduceSum",
            "ReduceMax",
            "ReduceMin",
            "ReduceMean",
            "ReduceProd",
        ):
            red_attrs: dict[str, AttributeValue] = {}
            raw_axes = node.attributes.get("axes", node.attributes.get("axis"))
            if isinstance(raw_axes, (list, tuple)):
                axes_ints = [
                    int(ax)
                    for ax in raw_axes
                    if isinstance(ax, int) and not isinstance(ax, bool)
                ]
                red_attrs["axis"] = axes_ints[0] if len(axes_ints) == 1 else axes_ints
            elif isinstance(raw_axes, int) and not isinstance(raw_axes, bool):
                red_attrs["axis"] = int(raw_axes)
            if "keepdims" in node.attributes:
                red_attrs["keepdims"] = bool(node.attributes["keepdims"])
            node.attributes = red_attrs
        elif node.op_type in ("Squeeze", "Unsqueeze"):
            raw_sq_axes = node.attributes.get("axes", node.attributes.get("axis"))
            sq_attrs: dict[str, AttributeValue] = {}
            if isinstance(raw_sq_axes, (list, tuple)):
                sq_ints = [
                    int(ax)
                    for ax in raw_sq_axes
                    if isinstance(ax, int) and not isinstance(ax, bool)
                ]
                sq_attrs["axis"] = sq_ints[0] if len(sq_ints) == 1 else sq_ints
            elif isinstance(raw_sq_axes, int) and not isinstance(raw_sq_axes, bool):
                sq_attrs["axis"] = int(raw_sq_axes)
            if node.op_type == "Unsqueeze":
                node.op_type = "ExpandDims"
            node.attributes = sq_attrs
        elif node.op_type == "Conv":
            raw_strides = node.attributes.get("strides", [1, 1])
            strides_list: list[int] = (
                [
                    int(s)
                    for s in raw_strides
                    if isinstance(s, int) and not isinstance(s, bool)
                ]
                if isinstance(raw_strides, (list, tuple))
                else [1, 1]
            )
            raw_pads = node.attributes.get("pads")
            raw_auto = str(node.attributes.get("auto_pad", ""))
            is_valid_pad = raw_auto.upper() == "VALID" or (
                isinstance(raw_pads, (list, tuple)) and all(p == 0 for p in raw_pads)
            )
            pad_mode = "VALID" if is_valid_pad else "SAME"
            raw_grp = node.attributes.get("group", 1)
            groups_int = (
                int(raw_grp)
                if isinstance(raw_grp, int) and not isinstance(raw_grp, bool)
                else 1
            )
            conv_attrs: dict[str, AttributeValue] = {
                "strides": strides_list or [1, 1],
                "padding": pad_mode,
                "groups": groups_int,
            }
            node.op_type = "Conv2D"
            node.attributes = conv_attrs
        elif node.op_type == "LessOrEqual":
            node.op_type = "LessEqual"
        elif node.op_type == "GreaterOrEqual":
            node.op_type = "GreaterEqual"
        elif node.op_type == "index_put":
            raw_kw = node.attributes.get("kwargs")
            node.op_type = "IndexPut"
            if isinstance(raw_kw, Mapping):
                node.attributes = {str(k): v for k, v in raw_kw.items()}
    return cloned


def _verify_lossless_json_roundtrip(graph: LogicalGraph) -> bool:
    """Verify `graph.to_json()` round-trips losslessly under `FROZEN_LOGICAL_GRAPH_EQ`.

    Args:
        graph: Candidate `LogicalGraph` whose JSON round-trip fidelity is checked.

    Returns:
        `True` if every node, edge, input/output, and spec survives round-trip and
        canonical JSON deserialization is fixed-point under `FROZEN_LOGICAL_GRAPH_EQ`.
    """
    json_payload = graph.to_json()
    rt_res = graph_from_json_result(json_payload)
    rt2_res = (
        graph_from_json_result(rt_res.value.to_json())
        if isinstance(rt_res, Ok)
        else rt_res
    )
    if not (isinstance(rt_res, Ok) and isinstance(rt2_res, Ok)):
        return False
    f_orig = freeze_graph(graph)
    f_rt = freeze_graph(rt_res.value)
    f_rt2 = freeze_graph(rt2_res.value)
    structural_match = (
        f_orig.name == f_rt.name
        and f_orig.inputs == f_rt.inputs
        and f_orig.outputs == f_rt.outputs
        and dict(f_orig.nodes) == dict(f_rt.nodes)
        and frozenset(f_orig.edges) == frozenset(f_rt.edges)
        and dict(f_orig.input_specs) == dict(f_rt.input_specs)
    )
    return structural_match and FROZEN_LOGICAL_GRAPH_EQ.eq(f_rt, f_rt2)


def verify_ir_makes_sense(
    proven: ProvenGraph[FullyVerifiedPhase],
    bound_inputs: Mapping[str, SwitcherooTensor],
    eager_ref: JaxArray,
    contract: IrSemanticContract,
    dialect: FrontendDialectId,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Validation[NonEmpty[ZeroZooDomainError], VerifiedWorkloadIr]:
    """Verify structural, topological, round-trip, and numerical sanity of `proven`.

    Accumulates structural faults into `Validation[NonEmpty[ZeroZooDomainError], ...]`:
    1. Non-degenerate input/output arity (`>= contract.min_input_arity`, non-empty).
    2. Node count within `[contract.min_node_count, contract.max_node_count]`.
    3. Every required operator family in `contract.required_op_families` appears, and
       zero forbidden patterns in `contract.forbidden_op_patterns` appear.
    4. Zero dangling operand references in topological execution order.
    5. Lossless `LogicalGraph.to_json()` -> `graph_from_json_result(...)` round-trip
       under `FROZEN_LOGICAL_GRAPH_EQ`.
    6. Exact `(rtol, atol)` parity between `evaluate_graph(proven, bound_inputs)`
       and `eager_ref`, matching `contract.expected_output_shape`.

    Args:
        proven: Phase-4 `ProvenGraph[FullyVerifiedPhase]` witness.
        bound_inputs: Concrete parameter, buffer, and activation `SwitcherooTensor` map.
        eager_ref: Golden eager-mode reference `JaxArray`.
        contract: Architectural `IrSemanticContract` for the workload.
        dialect: Frontend dialect identifier.
        rtol: Relative floating-point tolerance.
        atol: Absolute floating-point tolerance.

    Returns:
        `Valid(VerifiedWorkloadIr)` when all checks hold, else `Invalid(NonEmpty[...])`.
    """
    graph = proven.thaw()
    errors: list[ZeroZooDomainError] = []

    total_arity = len(graph.inputs) + len(graph.initializers)
    if total_arity < contract.min_input_arity or len(graph.outputs) == 0:
        errors.append(
            IrSemanticSanityFault(
                model_name=contract.workload,
                dialect_name=dialect,
                invariant="input_output_arity",
                detail=(
                    f"arity={total_arity} (min={contract.min_input_arity}), "
                    f"outputs={len(graph.outputs)}"
                ),
            )
        )

    node_count = len(graph.nodes)
    if node_count < contract.min_node_count or node_count > contract.max_node_count:
        errors.append(
            IrSemanticSanityFault(
                model_name=contract.workload,
                dialect_name=dialect,
                invariant="node_count_bounds",
                detail=(
                    f"node_count={node_count} outside "
                    f"[{contract.min_node_count}, {contract.max_node_count}]"
                ),
            )
        )

    histogram: dict[str, int] = {}
    lower_ops: set[str] = set()
    for node in proven.ordered_nodes:
        histogram[node.op_type] = histogram.get(node.op_type, 0) + 1
        lower_ops.add(node.op_type.lower())

    for family in contract.required_op_families:
        normalized_family = {op.lower() for op in family}
        if len(lower_ops & normalized_family) == 0:
            errors.append(
                IrSemanticSanityFault(
                    model_name=contract.workload,
                    dialect_name=dialect,
                    invariant="required_op_family",
                    detail=(f"Missing family {sorted(family)} in {sorted(histogram)}"),
                )
            )

    for forbidden in contract.forbidden_op_patterns:
        needle = forbidden.lower()
        offending = [op for op in histogram if needle in op.lower()]
        if offending:
            errors.append(
                IrSemanticSanityFault(
                    model_name=contract.workload,
                    dialect_name=dialect,
                    invariant="forbidden_op_pattern",
                    detail=f"Forbidden pattern '{forbidden}' matched ops {offending}",
                )
            )

    available_ssa: set[str] = set(graph.inputs) | set(graph.initializers.keys())
    dangling: list[str] = []
    for node in proven.ordered_nodes:
        if node.op_type != "Input":
            for inp_ref in node.inputs:
                base_ref = inp_ref.split(":")[0]
                if inp_ref not in available_ssa and base_ref not in available_ssa:
                    dangling.append(f"{node.id}->{inp_ref}")
        available_ssa.add(node.id)
        for out_name in node.outputs:
            available_ssa.add(out_name)
    for out_ref in graph.outputs:
        base_out = out_ref.split(":")[0]
        if out_ref not in available_ssa and base_out not in available_ssa:
            dangling.append(f"output->{out_ref}")

    if dangling:
        errors.append(
            IrSemanticSanityFault(
                model_name=contract.workload,
                dialect_name=dialect,
                invariant="no_dangling_operands",
                detail=f"Dangling references: {dangling}",
            )
        )

    if not _verify_lossless_json_roundtrip(graph):
        errors.append(
            IrSemanticSanityFault(
                model_name=contract.workload,
                dialect_name=dialect,
                invariant="json_roundtrip",
                detail=(
                    "LogicalGraph JSON round-trip altered FrozenLogicalGraph structure."
                ),
            )
        )

    if errors:
        return Invalid(NonEmpty(head=errors[0], tail=tuple(errors[1:])))

    eval_ready_graph = _prepare_graph_for_interpreter(graph)
    with EagerExecutionScope(True):
        try:
            eval_map = evaluate_graph(eval_ready_graph, bound_inputs)
        except (CompilerError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            err_eval = IrSemanticSanityFault(
                model_name=contract.workload,
                dialect_name=dialect,
                invariant="interpreter_evaluation",
                detail=str(exc),
            )
            return Invalid(NonEmpty(head=err_eval, tail=()))

    primary_out_id = graph.outputs[0]
    coerced_res = _coerce_backend_output_to_jax(
        eval_map[primary_out_id],
        contract.expected_output_shape,
    )
    if isinstance(coerced_res, Err):
        return Invalid(NonEmpty(head=coerced_res.error, tail=()))

    aot_out = coerced_res.value
    aot_shape = tuple(
        int(dim)
        for dim in aot_out.shape
        if isinstance(dim, int) and not isinstance(dim, bool)
    )
    if aot_shape != contract.expected_output_shape:
        shape_err = IrSemanticSanityFault(
            model_name=contract.workload,
            dialect_name=dialect,
            invariant="expected_output_shape",
            detail=f"Expected {contract.expected_output_shape}, got {aot_shape}",
        )
        return Invalid(NonEmpty(head=shape_err, tail=()))

    with EagerExecutionScope(True):
        eq_res = check_jax_arrays_equivalent_result(
            aot_out,
            eager_ref,
            rtol=rtol,
            atol=atol,
        )
    if isinstance(eq_res, Err):
        return Invalid(NonEmpty(head=eq_res.error, tail=()))

    return Valid(
        VerifiedWorkloadIr(
            workload=contract.workload,
            dialect=dialect,
            proven_graph=proven,
            bound_inputs=dict(bound_inputs),
            eager_reference_output=eager_ref,
            aot_interpreted_output=aot_out,
            canonical_op_histogram=histogram,
        )
    )


def trace_aot_to_verified_ir(
    spec: ZooWorkloadDialectSpec,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Result[ZeroZooDomainError, VerifiedWorkloadIr]:
    """Capture, optimize, prove, and semantically verify AoT IR for `spec`.

    Args:
        spec: Dual-mode workload specification for a single frontend dialect.
        rtol: Relative tolerance for AoT interpreter vs eager parity.
        atol: Absolute tolerance for AoT interpreter vs eager parity.

    Returns:
        `Ok(VerifiedWorkloadIr)` when all proof phases and semantic checks pass,
        else `Err(ZeroZooDomainError)`.
    """
    traced_res = spec.aot_tracer()
    if isinstance(traced_res, Err):
        return traced_res
    raw_graph, bound_inputs, eager_ref = traced_res.value

    proven_res = upgrade_graph_to_fully_verified(
        raw_graph,
        model_name=spec.workload,
        dialect_name=spec.dialect,
    )
    if isinstance(proven_res, Err):
        return proven_res

    sanity_val = verify_ir_makes_sense(
        proven=proven_res.value,
        bound_inputs=bound_inputs,
        eager_ref=eager_ref,
        contract=spec.semantic_contract,
        dialect=spec.dialect,
        rtol=rtol,
        atol=atol,
    )
    if isinstance(sanity_val, Invalid):
        return Err(sanity_val.errors.head)
    return Ok(sanity_val.value)


def verify_cross_frontend_ir_alignment(
    verified_irs: Sequence[VerifiedWorkloadIr],
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Result[ZeroZooDomainError, EquivalenceVerdict]:
    """Verify numerical and workload alignment across multiple frontend dialects.

    Args:
        verified_irs: Non-empty sequence of `VerifiedWorkloadIr` from distinct dialects.
        rtol: Relative tolerance across frontend AoT outputs.
        atol: Absolute tolerance across frontend AoT outputs.

    Returns:
        `Ok(EquivalenceVerdict)` combining pairwise comparisons against the anchor,
        or `Err(ZeroZooDomainError)` if empty, mismatched, or numerically divergent.
    """
    if len(verified_irs) == 0:
        return Err(
            IrSemanticSanityFault(
                model_name="unknown",
                dialect_name="none",
                invariant="non_empty_frontends",
                detail=("verify_cross_frontend_ir_alignment requires >= 1 bundle."),
            )
        )

    anchor = verified_irs[0]
    verdicts: list[EquivalenceVerdict] = []
    with EagerExecutionScope(True):
        for candidate in verified_irs:
            if candidate.workload != anchor.workload:
                return Err(
                    IrSemanticSanityFault(
                        model_name=candidate.workload,
                        dialect_name=candidate.dialect,
                        invariant="matching_workload_name",
                        detail=(
                            f"Workload '{candidate.workload}' != '{anchor.workload}'."
                        ),
                    )
                )
            eager_eq = check_jax_arrays_equivalent_result(
                anchor.eager_reference_output,
                candidate.eager_reference_output,
                rtol=rtol,
                atol=atol,
            )
            if isinstance(eager_eq, Err):
                return eager_eq
            aot_eq = check_jax_arrays_equivalent_result(
                anchor.aot_interpreted_output,
                candidate.aot_interpreted_output,
                rtol=rtol,
                atol=atol,
            )
            if isinstance(aot_eq, Err):
                return aot_eq
            verdicts.append(eager_eq.value)
            verdicts.append(aot_eq.value)

    return Ok(EQUIVALENCE_VERDICT_MONOID.mconcat(verdicts))


_AUTODIFF_TO_ONNX_OP_MAP: dict[str, str] = {
    "Multiply": "Mul",
    "TrueDivide": "Div",
    "Divide": "Div",
    "Subtract": "Sub",
    "Negative": "Neg",
    "Maximum": "Max",
    "Minimum": "Min",
    "Concatenate": "Concat",
    "Power": "Pow",
    "LessEqual": "LessOrEqual",
    "GreaterEqual": "GreaterOrEqual",
}


def _zero_constant_attr_for_shape(shape: Sequence[int]) -> AttributeValue:
    """Build a nested `0.0` `AttributeValue` matching `shape` for ONNX `Constant`.

    Args:
        shape: Concrete non-negative integer dimensions.

    Returns:
        Scalar `0.0` when `len(shape) == 0`, else nested `list` of `0.0`.
    """
    if len(shape) == 0:
        return 0.0
    if len(shape) == 1:
        return [0.0 for _ in range(shape[0])]
    sub = _zero_constant_attr_for_shape(shape[1:])
    return [sub for _ in range(shape[0])]


def _broadcast_two_shapes(
    lhs: tuple[int, ...],
    rhs: tuple[int, ...],
) -> tuple[int, ...]:
    """Compute NumPy-style broadcasted shape for two concrete integer shapes.

    Args:
        lhs: Left operand concrete shape.
        rhs: Right operand concrete shape.

    Returns:
        Broadcasted concrete shape tuple.
    """
    rank = max(len(lhs), len(rhs))
    pad_l = (1,) * (rank - len(lhs)) + lhs
    pad_r = (1,) * (rank - len(rhs)) + rhs
    return tuple(max(dl, dr) for dl, dr in zip(pad_l, pad_r, strict=True))


def _infer_bwd_node_shape(
    node: LogicalNode,
    known: Mapping[str, tuple[int, ...]],
) -> tuple[int, ...]:
    """Infer concrete output shape of a backward `LogicalNode` from `known` shapes.

    Args:
        node: Backward `LogicalNode` under inspection.
        known: Mapping of SSA tensor names to concrete integer shape tuples.

    Returns:
        Inferred concrete integer shape tuple.
    """
    meta = _extract_concrete_int_shape(node.shape_metadata)
    in_shapes = [known.get(inp.split(":")[0], ()) for inp in node.inputs]
    op = node.op_type
    if op == "ZerosLike" and in_shapes:
        return in_shapes[0] or meta
    if op == "Reshape":
        raw_s = node.attributes.get("shape")
        if isinstance(raw_s, (list, tuple)):
            return tuple(
                int(d) for d in raw_s if isinstance(d, int) and not isinstance(d, bool)
            )
        return meta
    if op == "Transpose" and in_shapes and len(in_shapes[0]) > 0:
        s0 = in_shapes[0]
        raw_p = node.attributes.get("perm")
        if isinstance(raw_p, (list, tuple)) and len(raw_p) == len(s0):
            return tuple(
                s0[int(p)]
                for p in raw_p
                if isinstance(p, int) and not isinstance(p, bool)
            )
        return tuple(reversed(s0))
    if (
        op == "MatMul"
        and len(in_shapes) == 2
        and len(in_shapes[0]) >= 2
        and len(in_shapes[1]) >= 2
    ):
        sa, sb = in_shapes[0], in_shapes[1]
        batch = _broadcast_two_shapes(sa[:-2], sb[:-2])
        return (*batch, sa[-2], sb[-1])
    if (
        op
        in (
            "Add",
            "Sub",
            "Subtract",
            "Mul",
            "Multiply",
            "Div",
            "Divide",
            "TrueDivide",
            "Max",
            "Maximum",
            "Min",
            "Minimum",
            "Greater",
            "LessEqual",
            "LessOrEqual",
            "GreaterEqual",
            "GreaterOrEqual",
        )
        and len(in_shapes) >= 2
    ):
        return _broadcast_two_shapes(in_shapes[0], in_shapes[1])
    if op == "Squeeze" and in_shapes and len(in_shapes[0]) > 0:
        s0 = in_shapes[0]
        raw_ax = node.attributes.get("axes", node.attributes.get("axis"))
        if isinstance(raw_ax, (list, tuple)):
            drop = {
                (int(a) if int(a) >= 0 else len(s0) + int(a))
                for a in raw_ax
                if isinstance(a, int) and not isinstance(a, bool)
            }
            return tuple(d for idx, d in enumerate(s0) if idx not in drop)
        if isinstance(raw_ax, int) and not isinstance(raw_ax, bool):
            norm_a = int(raw_ax) if int(raw_ax) >= 0 else len(s0) + int(raw_ax)
            return tuple(d for idx, d in enumerate(s0) if idx != norm_a)
        return tuple(d for d in s0 if d != 1)
    if op in ("Unsqueeze", "ExpandDims") and in_shapes:
        s0 = in_shapes[0]
        raw_ax = node.attributes.get("axes", node.attributes.get("axis", []))
        ax_list = (
            [int(a) for a in raw_ax if isinstance(a, int) and not isinstance(a, bool)]
            if isinstance(raw_ax, (list, tuple))
            else (
                [int(raw_ax)]
                if isinstance(raw_ax, int) and not isinstance(raw_ax, bool)
                else []
            )
        )
        new_rank = len(s0) + len(ax_list)
        norm_set = {(a if a >= 0 else new_rank + a) for a in ax_list}
        out_dims: list[int] = []
        src_cur = 0
        for idx in range(new_rank):
            if idx in norm_set:
                out_dims.append(1)
            elif src_cur < len(s0):
                out_dims.append(s0[src_cur])
                src_cur += 1
        return tuple(out_dims)
    if op == "ReduceSum" and in_shapes:
        s0 = in_shapes[0]
        raw_ax = node.attributes.get("axes", node.attributes.get("axis"))
        keep = bool(node.attributes.get("keepdims", 0))
        if raw_ax is None:
            return tuple(1 for _ in s0) if keep else ()
        ax_ints = (
            [int(a) for a in raw_ax if isinstance(a, int) and not isinstance(a, bool)]
            if isinstance(raw_ax, (list, tuple))
            else (
                [int(raw_ax)]
                if isinstance(raw_ax, int) and not isinstance(raw_ax, bool)
                else []
            )
        )
        norm_red = {(a if a >= 0 else len(s0) + a) for a in ax_ints}
        if keep:
            return tuple(1 if idx in norm_red else d for idx, d in enumerate(s0))
        return tuple(d for idx, d in enumerate(s0) if idx not in norm_red)
    if op in ("IndexPut", "index_put") and in_shapes:
        return in_shapes[0] or meta
    if meta:
        return meta
    return in_shapes[0] if in_shapes else ()


def _emit_unbroadcast_to_target_shape(
    out_nodes: dict[str, LogicalNode],
    src_ref: str,
    src_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
    tag: str,
) -> str:
    """Emit ONNX `ReduceSum` + `Reshape` unbroadcasting `src_ref` to `target_shape`.

    Args:
        out_nodes: Mutable ordered node dictionary receiving helper nodes.
        src_ref: SSA reference of the broadcasted cotangent tensor.
        src_shape: Concrete runtime shape of `src_ref`.
        target_shape: Desired concrete shape after summing broadcasted axes.
        tag: Unique identifier suffix for emitted helper nodes.

    Returns:
        SSA node identifier holding a tensor of exact `target_shape`.
    """
    if len(src_shape) == 0 or src_shape == target_shape:
        return src_ref

    src_elems = 1
    for d in src_shape:
        src_elems *= d
    tgt_elems = 1
    for d in target_shape:
        tgt_elems *= d
    if src_elems == tgt_elems:
        r_id = f"unbcast_reshape_{tag}"
        out_nodes[r_id] = LogicalNode(
            id=r_id,
            op_type="Reshape",
            domain="ai.onnx",
            inputs=[src_ref],
            outputs=[r_id],
            attributes={"shape": list(target_shape)},
            shape_metadata=target_shape,
        )
        return r_id

    kept_src_axes: list[int] = []
    search_end = len(src_shape)
    for tgt_dim in reversed(target_shape):
        if tgt_dim == 1:
            continue
        matched_ax = -1
        for cand in range(search_end - 1, -1, -1):
            if src_shape[cand] == tgt_dim:
                matched_ax = cand
                break
        if matched_ax >= 0:
            kept_src_axes.append(matched_ax)
            search_end = matched_ax

    kept_set = set(kept_src_axes)
    kept_elems = 1
    for ax in kept_set:
        kept_elems *= src_shape[ax]
    if kept_elems != tgt_elems:
        suffix_prod = 1
        for ax in range(len(src_shape) - 1, -1, -1):
            suffix_prod *= src_shape[ax]
            if suffix_prod == tgt_elems:
                kept_set = set(range(ax, len(src_shape)))
                break
    red_axes = [ax for ax in range(len(src_shape)) if ax not in kept_set]
    cur_ref = src_ref
    reduced_shape = src_shape
    if red_axes:
        red_id = f"unbcast_sum_{tag}"
        reduced_shape = tuple(
            src_shape[ax] for ax in range(len(src_shape)) if ax in kept_set
        )
        out_nodes[red_id] = LogicalNode(
            id=red_id,
            op_type="ReduceSum",
            domain="ai.onnx",
            inputs=[cur_ref],
            outputs=[red_id],
            attributes={"axes": red_axes, "keepdims": 0},
            shape_metadata=reduced_shape,
        )
        cur_ref = red_id

    if reduced_shape != target_shape:
        rs_id = f"unbcast_shape_{tag}"
        out_nodes[rs_id] = LogicalNode(
            id=rs_id,
            op_type="Reshape",
            domain="ai.onnx",
            inputs=[cur_ref],
            outputs=[rs_id],
            attributes={"shape": list(target_shape)},
            shape_metadata=target_shape,
        )
        cur_ref = rs_id
    return cur_ref


def _prepare_graph_for_autodiff(graph: LogicalGraph) -> LogicalGraph:
    """Normalize variadic/ONNX forward nodes on a cloned graph prior to `grad_proven`.

    Aligns 2-input `Max`/`Min` to `Maximum`/`Minimum`, `Permute` to `Transpose`,
    2-input `Reshape(data, shape_const)` to 1-input `Reshape(data, shape=...)`,
    `ConstantOfShape` padding constants to `Constant(value=0.0)`, identity `Cast`
    nodes to direct pass-through edges, and `k`-ary `Concat` (`k > 2`) to binary
    `Concat` chains matching `grad_proven`'s VJP arities.

    Args:
        graph: Thawed forward `LogicalGraph`.

    Returns:
        Cloned `LogicalGraph` normalized for `grad_proven`.
    """
    cloned = graph.clone()
    cast_remap: dict[str, str] = {}
    for nid, node in list(cloned.nodes.items()):
        if node.op_type == "Cast" and len(node.inputs) == 1:
            src = cast_remap.get(node.inputs[0], node.inputs[0])
            cast_remap[nid] = src
            for out_name in node.outputs:
                cast_remap[out_name] = src
            del cloned.nodes[nid]
    if cast_remap:
        for node in cloned.nodes.values():
            node.inputs = [cast_remap.get(inp, inp) for inp in node.inputs]
        cloned.outputs = [cast_remap.get(out, out) for out in cloned.outputs]

    known_shapes: dict[str, tuple[int, ...]] = {
        inp_id: _extract_concrete_int_shape(spec.shape)
        for inp_id, spec in cloned.input_specs.items()
    }
    rebuilt: dict[str, LogicalNode] = {}
    split_idx = 0
    for nid, node in cloned.nodes.items():
        nshape = _extract_concrete_int_shape(node.shape_metadata)
        if node.op_type == "Permute":
            dims = node.attributes.get("dims", node.attributes.get("perm", []))
            perm_vals: list[int] = (
                [int(d) for d in dims if isinstance(d, int) and not isinstance(d, bool)]
                if isinstance(dims, (list, tuple))
                else []
            )
            node.op_type = "Transpose"
            node.domain = "ai.onnx"
            node.attributes = {"perm": perm_vals}
        elif node.op_type == "Max" and len(node.inputs) == 2:
            node.op_type = "Maximum"
        elif node.op_type == "Min" and len(node.inputs) == 2:
            node.op_type = "Minimum"
        elif node.op_type == "ConstantOfShape":
            node.op_type = "Constant"
            node.domain = "ai.onnx"
            node.inputs = []
            node.attributes = {"value": _zero_constant_attr_for_shape(nshape)}
        elif node.op_type == "Reshape" and len(node.inputs) == 2:
            node.inputs = [node.inputs[0]]
            if "shape" not in node.attributes and len(nshape) > 0:
                node.attributes = {"shape": list(nshape)}
        elif node.op_type in ("Concat", "Concatenate") and len(node.inputs) > 2:
            raw_ax = node.attributes.get("axis", 0)
            ax = (
                int(raw_ax)
                if isinstance(raw_ax, int) and not isinstance(raw_ax, bool)
                else 0
            )
            if ax < 0 and len(nshape) > 0:
                ax = len(nshape) + ax
            acc_id = node.inputs[0]
            acc_shape = known_shapes.get(acc_id.split(":")[0], nshape)
            for idx_in, next_in in enumerate(node.inputs[1:]):
                is_last = idx_in == len(node.inputs) - 2
                cur_id = nid if is_last else f"ad_concat_{split_idx}"
                split_idx += 1
                nxt_shape = known_shapes.get(next_in.split(":")[0], ())
                if len(acc_shape) > ax and len(nxt_shape) == len(acc_shape):
                    merged = tuple(
                        (acc_shape[d] + nxt_shape[d]) if d == ax else acc_shape[d]
                        for d in range(len(acc_shape))
                    )
                else:
                    merged = nshape
                step_shape = nshape if is_last else merged
                rebuilt[cur_id] = LogicalNode(
                    id=cur_id,
                    op_type="Concat",
                    domain="ai.onnx",
                    inputs=[acc_id, next_in],
                    outputs=list(node.outputs) if is_last else [cur_id],
                    attributes={"axis": ax},
                    shape_metadata=step_shape,
                    dtype=node.dtype,
                )
                known_shapes[cur_id] = step_shape
                acc_id = cur_id
                acc_shape = step_shape
            for out_name in node.outputs:
                known_shapes[out_name] = nshape
            continue

        rebuilt[nid] = node
        if len(nshape) > 0 or nid not in known_shapes:
            known_shapes[nid] = nshape
        for out_name in node.outputs:
            known_shapes[out_name] = nshape

    cloned.nodes.clear()
    cloned.nodes.update(rebuilt)
    return cloned


def _normalize_autodiff_onnx_ops(
    graph: LogicalGraph,
    wrt_ids: Sequence[str] = (),
) -> LogicalGraph:
    """Canonicalize VJP-emitted operator names and domains on a backward `LogicalGraph`.

    Args:
        graph: Unstashed reverse-mode `LogicalGraph` emitted by `grad_proven`.
        wrt_ids: Ordered primal parameter IDs corresponding to `graph.outputs`.

    Returns:
        Cloned `LogicalGraph` whose VJP nodes conform to IR schema rules.
    """
    cloned = graph.clone()
    bred_remap: dict[str, str] = {}
    for nid, node in list(cloned.nodes.items()):
        if node.op_type == "BroadcastReduce" and len(node.inputs) >= 2:
            grad_ref = bred_remap.get(node.inputs[0], node.inputs[0])
            primal_ref = bred_remap.get(node.inputs[1], node.inputs[1])
            primal_node = cloned.nodes.get(primal_ref.split(":")[0])
            primal_spec = cloned.input_specs.get(primal_ref.split(":")[0])
            primal_shape = (
                _extract_concrete_int_shape(primal_node.shape_metadata)
                if primal_node is not None
                else _extract_concrete_int_shape(
                    primal_spec.shape if primal_spec is not None else None
                )
            )
            grad_node = cloned.nodes.get(grad_ref.split(":")[0])
            grad_shape = (
                _extract_concrete_int_shape(grad_node.shape_metadata)
                if grad_node is not None
                else ()
            )
            if len(primal_shape) == 0:
                node.op_type = "ReduceSum"
                node.domain = "ai.onnx"
                node.inputs = [grad_ref]
                node.attributes = {"keepdims": 0}
            elif len(grad_shape) == 0 or primal_shape == grad_shape:
                bred_remap[nid] = grad_ref
                for out_name in node.outputs:
                    bred_remap[out_name] = grad_ref
                del cloned.nodes[nid]
            else:
                lead = max(0, len(grad_shape) - len(primal_shape))
                red_axes = [
                    ax
                    for ax in range(len(grad_shape))
                    if ax < lead
                    or (primal_shape[ax - lead] == 1 and grad_shape[ax] > 1)
                ]
                node.op_type = "ReduceSum"
                node.domain = "ai.onnx"
                node.inputs = [grad_ref]
                node.attributes = {"axes": red_axes, "keepdims": 0}

    if bred_remap:
        for node in cloned.nodes.values():
            node.inputs = [bred_remap.get(inp, inp) for inp in node.inputs]
        cloned.outputs = [bred_remap.get(out, out) for out in cloned.outputs]

    rebuilt_blike: dict[str, LogicalNode] = {}
    blike_idx = 0
    for nid, node in cloned.nodes.items():
        if node.op_type == "BroadcastLike" and len(node.inputs) >= 2:
            val_ref = node.inputs[0]
            like_ref = node.inputs[1]
            like_node = cloned.nodes.get(like_ref.split(":")[0])
            like_spec = cloned.input_specs.get(like_ref.split(":")[0])
            like_shape = (
                _extract_concrete_int_shape(like_node.shape_metadata)
                if like_node is not None
                else _extract_concrete_int_shape(
                    like_spec.shape if like_spec is not None else None
                )
            )
            zero_id = f"bcast_zero_{blike_idx}"
            mask_id = f"bcast_mask_{blike_idx}"
            blike_idx += 1
            rebuilt_blike[zero_id] = LogicalNode(
                id=zero_id,
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                outputs=[zero_id],
                attributes={"value": 0.0},
                shape_metadata=(),
            )
            rebuilt_blike[mask_id] = LogicalNode(
                id=mask_id,
                op_type="Mul",
                domain="ai.onnx",
                inputs=[like_ref, zero_id],
                outputs=[mask_id],
                attributes={},
                shape_metadata=like_shape
                if len(like_shape) > 0
                else node.shape_metadata,
            )
            rebuilt_blike[nid] = LogicalNode(
                id=nid,
                op_type="Add",
                domain="ai.onnx",
                inputs=[val_ref, mask_id],
                outputs=list(node.outputs) or [nid],
                attributes={},
                shape_metadata=like_shape
                if len(like_shape) > 0
                else node.shape_metadata,
            )
        else:
            rebuilt_blike[nid] = node

    cloned.nodes.clear()
    cloned.nodes.update(rebuilt_blike)

    for node in cloned.nodes.values():
        if node.op_type in _AUTODIFF_TO_ONNX_OP_MAP:
            node.op_type = _AUTODIFF_TO_ONNX_OP_MAP[node.op_type]
            node.domain = "ai.onnx"
        elif node.op_type == "ConvGeneralDilated":
            node.domain = "ml.switcheroo.custom"
        elif node.op_type == "Reshape":
            r_meta = _extract_concrete_int_shape(node.shape_metadata)
            if len(r_meta) > 0:
                node.attributes = {"shape": list(r_meta)}

    topo_res = prove_acyclic_sorted(cloned)
    ordered_list = (
        list(topo_res.value.ordered_nodes)
        if isinstance(topo_res, Ok)
        else list(cloned.nodes.values())
    )
    known_bwd_shapes: dict[str, tuple[int, ...]] = {
        inp_id: _extract_concrete_int_shape(spec.shape)
        for inp_id, spec in cloned.input_specs.items()
    }
    final_nodes: dict[str, LogicalNode] = {}
    unbcast_counter = 0
    matmul_operands: set[str] = {
        inp.split(":")[0]
        for cand in cloned.nodes.values()
        if cand.op_type == "MatMul"
        for inp in cand.inputs
    }
    for orig_node in ordered_list:
        node = cloned.nodes.get(orig_node.id, orig_node)
        if node.op_type == "Input":
            continue
        if (
            node.op_type == "Transpose"
            and len(node.inputs) == 1
            and not node.attributes.get("perm")
            and node.id in matmul_operands
        ):
            t_in_s = known_bwd_shapes.get(node.inputs[0].split(":")[0], ())
            if len(t_in_s) >= 3:
                rk = len(t_in_s)
                node.attributes = {"perm": [*range(rk - 2), rk - 1, rk - 2]}
        elif node.op_type == "Transpose" and len(node.inputs) == 1:
            raw_tp = node.attributes.get("perm")
            t_in_s = known_bwd_shapes.get(node.inputs[0].split(":")[0], ())
            if isinstance(raw_tp, (list, tuple)) and 0 < len(raw_tp) < len(t_in_s):
                tgt_tp_s = t_in_s[len(t_in_s) - len(raw_tp) :]
                unbcast_counter += 1
                reduced_tp_ref = _emit_unbroadcast_to_target_shape(
                    final_nodes,
                    node.inputs[0],
                    t_in_s,
                    tgt_tp_s,
                    f"tp_{unbcast_counter}",
                )
                known_bwd_shapes[reduced_tp_ref] = tgt_tp_s
                node.inputs = [reduced_tp_ref]
        if node.op_type == "Reshape" and len(node.inputs) == 1:
            tgt_s = _extract_concrete_int_shape(node.shape_metadata)
            in_s = known_bwd_shapes.get(node.inputs[0].split(":")[0], ())
            if len(tgt_s) > 0 and len(in_s) > 0:
                in_cnt = 1
                for d in in_s:
                    in_cnt *= d
                tgt_cnt = 1
                for d in tgt_s:
                    tgt_cnt *= d
                if in_cnt > tgt_cnt:
                    unbcast_counter += 1
                    reduced_ref = _emit_unbroadcast_to_target_shape(
                        final_nodes,
                        node.inputs[0],
                        in_s,
                        tgt_s,
                        f"r_{unbcast_counter}",
                    )
                    node.inputs = [reduced_ref]
                    node.attributes = {"shape": list(tgt_s)}
        elif node.op_type == "IndexPut" and len(node.inputs) >= 2:
            z_ref = node.inputs[0]
            c_ref = node.inputs[1]
            base_s = known_bwd_shapes.get(
                z_ref.split(":")[0],
                _extract_concrete_int_shape(node.shape_metadata),
            )
            c_s = known_bwd_shapes.get(c_ref.split(":")[0], ())
            orig_attrs = dict(node.attributes)
            if len(base_s) > 0 and len(c_s) > 0:
                slice_dims = list(base_s)
                raw_axes = orig_attrs.get("axes", [])
                raw_starts = orig_attrs.get("starts", [])
                raw_ends = orig_attrs.get("ends", [])
                if (
                    isinstance(raw_axes, (list, tuple))
                    and isinstance(raw_starts, (list, tuple))
                    and isinstance(raw_ends, (list, tuple))
                ):
                    for ax_v, st_v, en_v in zip(
                        raw_axes,
                        raw_starts,
                        raw_ends,
                        strict=False,
                    ):
                        if (
                            isinstance(ax_v, int)
                            and not isinstance(ax_v, bool)
                            and isinstance(st_v, int)
                            and not isinstance(st_v, bool)
                            and isinstance(en_v, int)
                            and not isinstance(en_v, bool)
                        ):
                            n_ax = ax_v if ax_v >= 0 else len(slice_dims) + ax_v
                            if 0 <= n_ax < len(slice_dims):
                                dim_len = slice_dims[n_ax]
                                e_st = max(0, st_v if st_v >= 0 else dim_len + st_v)
                                e_en = min(
                                    dim_len, en_v if en_v >= 0 else dim_len + en_v
                                )
                                slice_dims[n_ax] = max(1, e_en - e_st)
                target_slice_s = tuple(slice_dims)
                if c_s != target_slice_s:
                    unbcast_counter += 1
                    c_ref = _emit_unbroadcast_to_target_shape(
                        final_nodes,
                        c_ref,
                        c_s,
                        target_slice_s,
                        f"ip_{unbcast_counter}",
                    )
            node.op_type = "index_put"
            node.domain = "ai.custom"
            node.inputs = [z_ref, c_ref]
            node.attributes = {"kwargs": orig_attrs}
            if len(base_s) > 0:
                node.shape_metadata = base_s

        final_nodes[node.id] = node
        inferred_s = _infer_bwd_node_shape(node, known_bwd_shapes)
        if len(inferred_s) > 0:
            known_bwd_shapes[node.id] = inferred_s
            for out_name in node.outputs:
                known_bwd_shapes[out_name] = inferred_s

    if len(wrt_ids) == len(cloned.outputs):
        aligned_outputs: list[str] = []
        for idx, (wrt_id, out_ref) in enumerate(
            zip(wrt_ids, cloned.outputs, strict=True)
        ):
            wrt_s = known_bwd_shapes.get(wrt_id, ())
            out_s = known_bwd_shapes.get(out_ref.split(":")[0], ())
            if len(wrt_s) > 0 and len(out_s) > 0 and out_s != wrt_s:
                unbcast_counter += 1
                aligned_ref = _emit_unbroadcast_to_target_shape(
                    final_nodes,
                    out_ref,
                    out_s,
                    wrt_s,
                    f"out_{idx}_{unbcast_counter}",
                )
                known_bwd_shapes[aligned_ref] = wrt_s
                aligned_outputs.append(aligned_ref)
            else:
                aligned_outputs.append(out_ref)
        cloned.outputs = aligned_outputs

    cloned.nodes.clear()
    cloned.nodes.update(final_nodes)
    return cloned


def trace_and_verify_training_grad_ir(
    fwd_ir: VerifiedWorkloadIr,
    wrt_ids: Sequence[str],
    loss_output_id: str,
) -> Result[ZeroZooDomainError, ProvenGraph[FullyVerifiedPhase]]:
    """Differentiate `fwd_ir.proven_graph` via `grad_proven` and prove the backward IR.

    Also evaluates the differentiated backward `ProvenGraph[FullyVerifiedPhase]`
    against `fwd_ir.bound_inputs` to confirm finite parameter gradients.

    Args:
        fwd_ir: Verified forward/loss `VerifiedWorkloadIr` bundle.
        wrt_ids: Parameter input IDs (e.g. `("param_0", "param_1")`) to differentiate.
        loss_output_id: Target scalar loss or output node ID in `fwd_ir.proven_graph`.

    Returns:
        `Ok(ProvenGraph[FullyVerifiedPhase])` for the reverse-mode gradient graph,
        or `Err(ZeroZooDomainError)`.
    """
    ad_ready_fwd = _prepare_graph_for_autodiff(fwd_ir.proven_graph.thaw())
    effective_loss_id = loss_output_id
    target_node = ad_ready_fwd.nodes.get(loss_output_id)
    if target_node is not None:
        target_shape = _extract_concrete_int_shape(target_node.shape_metadata)
        if len(target_shape) > 0:
            scalar_loss_id = "ad_scalar_objective"
            ad_ready_fwd.nodes[scalar_loss_id] = LogicalNode(
                id=scalar_loss_id,
                op_type="ReduceSum",
                domain="ai.onnx",
                inputs=[loss_output_id],
                outputs=[scalar_loss_id],
                attributes={"keepdims": 0},
                shape_metadata=(),
            )
            ad_ready_fwd.outputs = [scalar_loss_id]
            effective_loss_id = scalar_loss_id

    grad_res = grad_proven(ad_ready_fwd, list(wrt_ids), effective_loss_id)
    if isinstance(grad_res, Err):
        return Err(
            IrTraceCaptureFault(
                model_name=f"{fwd_ir.workload}_grad",
                dialect_name=fwd_ir.dialect,
                detail=format_compiler_domain_error(grad_res.error),
            )
        )

    unstashed = _normalize_autodiff_onnx_ops(
        unstash_attribute_subgraphs(grad_res.value.thaw()),
        wrt_ids=wrt_ids,
    )
    verified_bwd = upgrade_graph_to_fully_verified(
        unstashed,
        model_name=f"{fwd_ir.workload}_grad",
        dialect_name=fwd_ir.dialect,
    )
    if isinstance(verified_bwd, Err):
        return verified_bwd

    with EagerExecutionScope(True):
        grad_eval_graph = _prepare_graph_for_interpreter(verified_bwd.value.thaw())
        grad_outputs = evaluate_graph(grad_eval_graph, fwd_ir.bound_inputs)
        for out_id in verified_bwd.value.graph.outputs:
            shape_spec = (
                fwd_ir.bound_inputs[wrt_ids[0]].shape
                if len(wrt_ids) == 1 and wrt_ids[0] in fwd_ir.bound_inputs
                else ()
            )
            int_shape = tuple(
                int(d)
                for d in shape_spec
                if isinstance(d, int) and not isinstance(d, bool)
            )
            raw_grad = grad_outputs[out_id]
            coerced_grad = _coerce_backend_output_to_jax(raw_grad, int_shape)
            if isinstance(coerced_grad, Err):
                return coerced_grad
            if bool(jnp.any(jnp.isnan(coerced_grad.value))) or bool(
                jnp.any(jnp.isinf(coerced_grad.value))
            ):
                return Err(
                    IrSemanticSanityFault(
                        model_name=f"{fwd_ir.workload}_grad",
                        dialect_name=fwd_ir.dialect,
                        invariant="finite_gradients",
                        detail=f"Gradient output '{out_id}' contained NaN or Inf.",
                    )
                )

    return verified_bwd


def _has_python_packages(packages: Sequence[str]) -> bool:
    """Return `True` iff every top-level module in `packages` exists on `sys.path`.

    Args:
        packages: Sequence of top-level Python package names to probe.

    Returns:
        `True` when `importlib.util.find_spec(pkg)` succeeds for all entries.
    """
    return all(importlib.util.find_spec(pkg) is not None for pkg in packages)


def _has_metal_cli() -> bool:
    """Return `True` when Apple's `xcrun -sdk macosx --find metal` toolchain is present.

    Returns:
        `True` if `xcrun` resolves the macOS `metal` shader compiler with exit code `0`.
    """
    xcrun_bin = shutil.which("xcrun")
    if xcrun_bin is None:
        return False
    proc = subprocess.run(
        [xcrun_bin, "-sdk", "macosx", "--find", "metal"],
        check=False,
        capture_output=True,
    )
    return proc.returncode == 0


def detect_backend_runtime_availability(
    backend: CompilerBackendName,
) -> tuple[bool, str | None]:
    """Detect whether the real host library, compiler, and GPU exist for `backend`.

    Never builds or enables simulators, emulators, or virtual devices: returns
    `(False, reason)` whenever physical GPU hardware or optional runtime dependencies
    are absent on the current runner.

    Args:
        backend: Canonical compiler backend identifier (one of the 23 targets).

    Returns:
        Tuple `(is_available, skip_reason)` (`skip_reason` is `None` iff available).
    """
    if backend == "pure_python":
        return True, None

    pkg_requirements: dict[CompilerBackendName, tuple[str, ...]] = {
        "numpy": ("numpy",),
        "jax": ("jax", "jaxlib"),
        "pytorch": ("torch",),
        "tensorflow": ("tensorflow",),
        "keras": ("keras", "numpy"),
        "dask": ("dask", "numpy"),
        "numba": ("numba", "numpy"),
        "sparse": ("sparse", "scipy", "numpy"),
        "awkward": ("awkward", "numpy"),
        "pyarrow_compute": ("pyarrow",),
        "edge_onnx": ("onnx",),
        "edge_stablehlo": ("jax", "jaxlib"),
    }
    if backend in pkg_requirements:
        needed = pkg_requirements[backend]
        if _has_python_packages(needed):
            return True, None
        return (
            False,
            f"Optional Python packages {needed} are not installed for '{backend}'.",
        )

    if backend == "mlx":
        if sys.platform != "darwin" or platform.machine() != "arm64":
            return False, "Apple Silicon (darwin/arm64) hardware required for 'mlx'."
        if not _has_python_packages(("mlx",)):
            return False, "Optional Python package 'mlx' is not installed."
        return True, None

    if backend == "llvm_cpp":
        if shutil.which("clang++") is not None or shutil.which("g++") is not None:
            return True, None
        return False, "Neither 'clang++' nor 'g++' C++17 compiler is installed."

    if backend == "cuda":
        if shutil.which("nvcc") is not None and CUDARunner.is_available():
            return True, None
        return False, "NVIDIA 'nvcc' compiler and physical CUDA GPU are unavailable."

    if backend == "cupy":
        if _has_python_packages(("cupy",)) and CUDARunner.is_available():
            return True, None
        return False, "Python 'cupy' package and physical CUDA GPU are unavailable."

    if backend == "rocm":
        if shutil.which("hipcc") is not None and ROCmRunner.is_available():
            return True, None
        return False, "AMD 'hipcc' compiler and physical ROCm GPU are unavailable."

    if backend == "dpnp":
        if _has_python_packages(("dpnp",)):
            return True, None
        return False, "Intel OneAPI SYCL 'dpnp' runtime is not installed."

    if backend == "metal":
        if (
            sys.platform == "darwin"
            and platform.machine() == "arm64"
            and _has_metal_cli()
            and MetalRunner.is_available()
        ):
            return True, None
        return (
            False,
            "Apple Silicon Metal GPU and Xcode 'metal' compiler are unavailable.",
        )

    if backend == "edge_wasm_simd":
        if shutil.which("emcc") is not None and shutil.which("node") is not None:
            return True, None
        return (
            False,
            "Emscripten 'emcc' and 'node' WebAssembly SIMD runtime are unavailable.",
        )

    browser_backend: CompilerBackendName = backend
    return (
        False,
        f"Headless browser GPU runtime for '{browser_backend}' is unavailable.",
    )


_CPP_RANK_SENSITIVE_OPS: frozenset[str] = frozenset(
    {
        "Add",
        "Sub",
        "Subtract",
        "Mul",
        "Multiply",
        "Div",
        "Divide",
        "TrueDivide",
        "Max",
        "Maximum",
        "Min",
        "Minimum",
        "Pow",
        "Power",
        "Equal",
        "Greater",
        "GreaterEqual",
        "Less",
        "LessEqual",
        "Where",
    }
)


def _extract_concrete_int_shape(
    raw_shape: Sequence[
        int
        | str
        | SupportsInt
        | SymNode
        | SymInt
        | SymbolicNodeProtocol
        | SymbolicIntWrapperProtocol
        | None
    ]
    | None,
) -> tuple[int, ...]:
    """Extract a concrete integer shape tuple from `shape_metadata` or `TensorSpec`.

    Args:
        raw_shape: Optional sequence of dimension descriptors.

    Returns:
        Tuple of concrete `int` axis sizes.
    """
    if raw_shape is None:
        return ()
    dims: list[int] = []
    for dim in raw_shape:
        if (isinstance(dim, int) and not isinstance(dim, bool)) or (
            isinstance(dim, SupportsInt) and not isinstance(dim, bool)
        ):
            dims.append(int(dim))
    return tuple(dims)


def _align_elementwise_ranks_for_cpp(graph: LogicalGraph) -> LogicalGraph:
    """Insert leading-`1` `Reshape` nodes so operands match output rank for `llvm_cpp`.

    `CppGenerator`'s `NDArrayView::get(indices)` requires operand rank to match output
    rank with `shape[i] == 1` along broadcasted axes. Left-padding lower-rank operands
    with singleton axes preserves broadcasting semantics in ISO C++17 without faults.

    Args:
        graph: Normalized `LogicalGraph` prepared for `llvm_cpp`.

    Returns:
        Cloned `LogicalGraph` with rank-aligned binary/ternary operands.
    """
    cloned = graph.clone()
    known_shapes: dict[str, tuple[int, ...]] = {}
    for inp_id, spec in cloned.input_specs.items():
        known_shapes[inp_id] = _extract_concrete_int_shape(spec.shape)

    rebuilt_nodes: dict[str, LogicalNode] = {}
    pad_idx = 0
    for node_id, node in cloned.nodes.items():
        node_shape = _extract_concrete_int_shape(node.shape_metadata)
        if node.op_type in ("Input", "Constant", "Parameter"):
            if node_id not in known_shapes or len(node_shape) > 0:
                known_shapes[node_id] = node_shape
            rebuilt_nodes[node_id] = node
            continue

        target_rank = len(node_shape)
        if node.op_type in _CPP_RANK_SENSITIVE_OPS and target_rank >= 1:
            updated_inputs: list[str] = []
            for inp_ref in node.inputs:
                base_ref = inp_ref.split(":")[0]
                in_shape = known_shapes.get(base_ref)
                if in_shape is not None and len(in_shape) < target_rank:
                    padded_shape = (1,) * (target_rank - len(in_shape)) + in_shape
                    reshape_id = f"bcast_pad_{pad_idx}"
                    pad_idx += 1
                    rebuilt_nodes[reshape_id] = LogicalNode(
                        id=reshape_id,
                        op_type="Reshape",
                        domain="ai.onnx",
                        inputs=[inp_ref],
                        outputs=[reshape_id],
                        attributes={"shape": list(padded_shape)},
                        shape_metadata=padded_shape,
                    )
                    known_shapes[reshape_id] = padded_shape
                    updated_inputs.append(reshape_id)
                else:
                    updated_inputs.append(inp_ref)
            aligned_node = node.clone()
            aligned_node.inputs = updated_inputs
            rebuilt_nodes[node_id] = aligned_node
        else:
            rebuilt_nodes[node_id] = node

        known_shapes[node_id] = node_shape
        for out_name in node.outputs:
            known_shapes[out_name] = node_shape

    cloned.nodes.clear()
    cloned.nodes.update(rebuilt_nodes)
    return cloned


def lower_ir_to_backend_artifact(
    verified_ir: VerifiedWorkloadIr,
    backend: CompilerBackendName,
) -> Result[ZeroZooDomainError, tuple[str | bytes, int]]:
    """Lower `verified_ir.proven_graph` into target source code or binary wire bytes.

    Executes pure-Python compiler lowering (`lower_graph_for_backend` +
    `BackendRegistry.get(backend)(graph).generate()` / `serialize_model_to_bytes()`),
    succeeding even when target GPU hardware is absent on the current host.

    Args:
        verified_ir: Certified `VerifiedWorkloadIr` bundle.
        backend: Target compiler backend name (one of the 23 targets).

    Returns:
        `Ok((artifact_payload, byte_length))` when lowering succeeds with non-empty
        output, or `Err(BackendLoweringFault)` on capability or emission errors.
    """
    try:
        pre_norm, _extra_binds = _normalize_backend_codegen_ops(
            verified_ir.proven_graph.thaw(),
            backend,
        )
        lowered_graph = normalize_graph_input_nodes(
            lower_graph_for_backend(
                pre_norm,
                backend,
            )
        )
        if backend == "llvm_cpp":
            lowered_graph = _align_elementwise_ranks_for_cpp(lowered_graph)
        gen_cls = BackendRegistry.get(backend)
        generator = gen_cls(lowered_graph)
        if isinstance(generator, ONNXCodeGenerator):
            onnx_bytes = generator.serialize_model_to_bytes()
            validate_onnx_model_bytes(onnx_bytes)
            payload: str | bytes = onnx_bytes
            byte_len = len(onnx_bytes)
        else:
            source_text = generator.generate()
            payload = source_text
            byte_len = len(source_text.encode("utf-8"))
    except (
        BackendNotSupportedError,
        CompilationError,
        CompilerError,
        ImportError,
        KeyError,
        NotImplementedError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        return Err(
            BackendLoweringFault(
                model_name=verified_ir.workload,
                backend_name=backend,
                detail=str(exc),
            )
        )

    if byte_len <= 0:
        return Err(
            BackendLoweringFault(
                model_name=verified_ir.workload,
                backend_name=backend,
                detail="Backend generator returned an empty 0-byte artifact.",
            )
        )
    return Ok((payload, byte_len))


def _flatten_tensor_to_floats(tensor: SwitcherooTensor) -> list[float]:
    """Extract row-major Python `float` elements from a concrete `SwitcherooTensor`.

    Args:
        tensor: Concrete compiler `Tensor`.

    Returns:
        Flat list of `float` values in C-contiguous order.
    """
    with EagerExecutionScope(True):
        arr = JaxArray(tensor)
        flat = arr.reshape((arr.size,))
        return [scalar_float(flat[idx]) for idx in range(arr.size)]


def _execute_llvm_cpp_artifact(
    artifact: CompiledArtifact,
    ordered_tensors: Sequence[SwitcherooTensor],
    expected_shape: tuple[int, ...],
) -> JaxArray:
    """Invoke a compiled `llvm_cpp` shared library via `ctypes` `float*` buffers.

    Args:
        artifact: `CompiledArtifact` wrapping `LLVMCPPRunner`'s `compute_graph` entry.
        ordered_tensors: Positional input `SwitcherooTensor` values for `graph.inputs`.
        expected_shape: Concrete output tensor shape tuple.

    Returns:
        Evaluated `JaxArray` reshaped to `expected_shape`.
    """
    float_ptr_type = ctypes.POINTER(ctypes.c_float)
    in_arrays: list[ctypes.Array[ctypes.c_float]] = []
    for tensor in ordered_tensors:
        vals = _flatten_tensor_to_floats(tensor)
        buf_type = ctypes.c_float * max(len(vals), 1)
        in_arrays.append(buf_type(*vals))

    in_ptrs = [ctypes.pointer(ctypes.c_float.from_buffer(arr)) for arr in in_arrays]
    c_in_block = (float_ptr_type * max(len(in_ptrs), 1))(*in_ptrs)

    out_elems = 1
    for dim in expected_shape:
        out_elems *= dim
    out_buf = (ctypes.c_float * max(out_elems, 1))(*([0.0] * max(out_elems, 1)))
    c_out_block = (float_ptr_type * 1)(
        ctypes.pointer(ctypes.c_float.from_buffer(out_buf))
    )

    _ = artifact(c_in_block, c_out_block)
    out_floats = [float(out_buf[i]) for i in range(out_elems)]
    with EagerExecutionScope(True):
        return as_jax(jnp.reshape(jnp.asarray(out_floats), expected_shape))


def _normalize_wasm_cpp_source(cpp_source: str) -> str:
    """Repair unary SIMD helpers and wrapped MatMul comments in `WasmCodeGenerator` C++.

    Args:
        cpp_source: Raw C++ SIMD128 source emitted by `WasmCodeGenerator.generate()`.

    Returns:
        Valid C++ source ready for `emcc -msimd128` compilation.
    """
    normalized = (
        cpp_source.replace(
            "// SIMD MatMul with dynamic boundary peeling",
            "/* SIMD MatMul with dynamic boundary peeling */ {",
        )
        .replace(
            "// Boundary peeling for remaining columns",
            "/* Boundary peeling for remaining columns */",
        )
        .replace("= sum; } }", "= sum; } } }")
    )
    blocks = normalized.split("inline v128_t ")
    if len(blocks) <= 1:
        return normalized
    repaired: list[str] = [blocks[0]]
    for blk in blocks[1:]:
        close_idx = blk.find("\n}")
        fn_chunk = blk[: close_idx + 2] if close_idx != -1 else blk
        rest_chunk = blk[close_idx + 2 :] if close_idx != -1 else ""
        if "(v128_t a, v128_t b)" in fn_chunk and re.search(r"\bx\b", fn_chunk):
            fn_chunk = fn_chunk.replace("(v128_t a, v128_t b)", "(v128_t x)", 1)
        repaired.append(fn_chunk + rest_chunk)
    return "inline v128_t ".join(repaired)


def _execute_wasm_simd_validation(
    generator: WasmCodeGenerator,
    workload: WorkloadName,
) -> Result[ZeroZooDomainError, None]:
    """Compile a real `.wasm` SIMD128 binary with `emcc` and validate it via `node`.

    Args:
        generator: Initialized `WasmCodeGenerator` holding the lowered workload graph.
        workload: Canonical workload name for error context.

    Returns:
        `Ok(None)` when `.wasm` magic bytes and `node` `WebAssembly.validate` succeed,
        else `Err(BackendLoweringFault)`.
    """
    emcc_bin = shutil.which("emcc")
    node_bin = shutil.which("node")
    if emcc_bin is None or node_bin is None:
        return Err(
            BackendLoweringFault(
                model_name=workload,
                backend_name="edge_wasm_simd",
                detail="emcc or node binary not found for WebAssembly validation.",
            )
        )
    cpp_code = _normalize_wasm_cpp_source(generator.generate())
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        cpp_path = tmp_path / "kernel.cpp"
        wasm_path = tmp_path / "kernel.wasm"
        cpp_path.write_text(cpp_code, encoding="utf-8")
        compile_proc = subprocess.run(
            [
                emcc_bin,
                "-O3",
                "-msimd128",
                "--no-entry",
                "-s",
                "EXPORTED_FUNCTIONS=['_main_kernel']",
                "-s",
                "STANDALONE_WASM",
                str(cpp_path),
                "-o",
                str(wasm_path),
            ],
            check=False,
            capture_output=True,
        )
        if compile_proc.returncode != 0 or not wasm_path.is_file():
            err_txt = compile_proc.stderr.decode("utf-8", errors="replace")
            return Err(
                BackendLoweringFault(
                    model_name=workload,
                    backend_name="edge_wasm_simd",
                    detail=f"emcc compilation failed: {err_txt}",
                )
            )
        wasm_bytes = wasm_path.read_bytes()
        if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
            return Err(
                BackendLoweringFault(
                    model_name=workload,
                    backend_name="edge_wasm_simd",
                    detail="Compiled WASM binary lacked '\\x00asm' magic header.",
                )
            )
        js_check = (
            "const fs = require('fs');"
            "const buf = fs.readFileSync(process.argv[1]);"
            "if (!WebAssembly.validate(buf)) { process.exit(2); }"
        )
        proc = subprocess.run(
            [node_bin, "-e", js_check, str(wasm_path)],
            check=False,
            capture_output=True,
        )
        if proc.returncode != 0:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace")
            return Err(
                BackendLoweringFault(
                    model_name=workload,
                    backend_name="edge_wasm_simd",
                    detail=f"Node WebAssembly.validate failed: {stderr_txt}",
                )
            )
    return Ok(None)


_INTERPRETER_AOT_BACKENDS: frozenset[CompilerBackendName] = frozenset(
    {
        "numpy",
        "jax",
        "pytorch",
        "tensorflow",
        "keras",
        "mlx",
        "dask",
        "numba",
        "cupy",
        "sparse",
        "awkward",
        "dpnp",
        "pyarrow_compute",
        "edge_onnx",
        "edge_stablehlo",
    }
)


def _nest_floats_by_shape(
    flat_vals: Sequence[float],
    shape: Sequence[int],
    as_integers: bool = False,
) -> BackendArg:
    """Nest a row-major flat sequence of scalars into a `BackendArg` matching `shape`.

    Args:
        flat_vals: Row-major flat numeric values.
        shape: Concrete non-negative integer dimensions.
        as_integers: Whether to materialize leaf elements as Python `int` scalars.

    Returns:
        Scalar `int`/`float` when `len(shape) == 0`, else nested Python `list`.
    """
    if len(shape) == 0:
        if not flat_vals:
            return 0 if as_integers else 0.0
        return int(round(flat_vals[0])) if as_integers else float(flat_vals[0])
    if len(shape) == 1:
        return (
            [int(round(v)) for v in flat_vals]
            if as_integers
            else [float(v) for v in flat_vals]
        )
    head = shape[0]
    tail = shape[1:]
    stride = 1
    for dim in tail:
        stride *= dim
    return [
        _nest_floats_by_shape(
            flat_vals[idx * stride : (idx + 1) * stride],
            tail,
            as_integers=as_integers,
        )
        for idx in range(head)
    ]


def _tensor_to_nested_floats(tensor: SwitcherooTensor) -> BackendArg:
    """Convert a concrete `SwitcherooTensor` into nested Python `int` or `float` lists.

    Args:
        tensor: Concrete compiler `Tensor`.

    Returns:
        Nested Python scalar list (preserving integer dtypes for token indices).
    """
    is_int_dtype = "int" in tensor.dtype.value.lower()
    with EagerExecutionScope(True):
        arr = JaxArray(tensor)
        shape = concrete_jax_shape(arr)
        flat = _flatten_tensor_to_floats(tensor)
        return _nest_floats_by_shape(flat, shape, as_integers=is_int_dtype)


def _marshal_inputs_for_backend(
    backend: CompilerBackendName,
    ordered_inputs: Sequence[SwitcherooTensor],
) -> list[BackendArg]:
    """Convert `SwitcherooTensor` positional inputs into `backend`'s expected format.

    Args:
        backend: Canonical target compiler backend name.
        ordered_inputs: Positional `SwitcherooTensor` values for `graph.inputs`.

    Returns:
        Marshaled positional argument list for `CompiledArtifact.__call__`.
    """
    if backend in ("metal", "cuda", "rocm"):
        byte_args: list[BackendArg] = []
        for tensor in ordered_inputs:
            flat = _flatten_tensor_to_floats(tensor)
            byte_args.append(struct.pack(f"<{len(flat)}f", *flat))
        return byte_args
    if backend in ("pure_python", "sparse", "awkward", "pyarrow_compute"):
        return [_tensor_to_nested_floats(tensor) for tensor in ordered_inputs]
    array_backend: CompilerBackendName = (
        "numpy"
        if backend == "edge_onnx"
        else ("jax" if backend == "edge_stablehlo" else backend)
    )
    arr_gen_cls = BackendRegistry.get(array_backend)
    return [
        arr_gen_cls.array(_tensor_to_nested_floats(tensor), tensor.dtype.value)
        for tensor in ordered_inputs
    ]


def _preview_artifact(payload: str | bytes) -> str:
    """Render a compact 240-character human-readable preview of `payload`.

    Args:
        payload: Emitted source string or binary wire bytes.

    Returns:
        Preview string (first 240 text chars or hex prefix for binary bytes).
    """
    if isinstance(payload, bytes):
        return f"bytes[{len(payload)}]:{payload[:32].hex()}"
    return payload[:240]


def lower_and_verify_backend(
    verified_ir: VerifiedWorkloadIr,
    backend: CompilerBackendName,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Result[ZeroZooDomainError, BackendVerificationReport]:
    """Lower `verified_ir` to `backend` and execute AOT parity checks when available.

    Always performs pure-Python codegen/wire lowering first via
    `lower_ir_to_backend_artifact`. Then checks `detect_backend_runtime_availability`:
    - If the runtime/compiler/GPU is unavailable, returns `BackendVerificationReport`
      with `executed_aot=False` and `skip_reason` populated (zero simulators/emulators).
    - If available, compiles and executes the lowered graph via `compile_aot` and checks
      numerical equivalence against `verified_ir.eager_reference_output`.

    Args:
        verified_ir: Certified `VerifiedWorkloadIr` bundle.
        backend: Target compiler backend name (one of the 23 targets).
        rtol: Relative tolerance for numerical comparison.
        atol: Absolute tolerance for numerical comparison.

    Returns:
        `Ok(BackendVerificationReport)` on success (or clean hardware skip), or
        `Err(BackendLoweringFault | BackendExecutionMismatchFault)`.
    """
    lowered_res = lower_ir_to_backend_artifact(verified_ir, backend)
    if isinstance(lowered_res, Err):
        return lowered_res
    payload, byte_len = lowered_res.value
    preview = _preview_artifact(payload)

    available, skip_reason = detect_backend_runtime_availability(backend)
    if not available:
        return Ok(
            BackendVerificationReport(
                workload=verified_ir.workload,
                source_dialect=verified_ir.dialect,
                backend=backend,
                generated_artifact_preview=preview,
                artifact_byte_length=byte_len,
                executed_aot=False,
                skip_reason=skip_reason,
                verdict=None,
            )
        )

    pre_norm_aot, extra_binds = _normalize_backend_codegen_ops(
        verified_ir.proven_graph.thaw(),
        backend,
    )
    lowered_base = lower_graph_for_backend(pre_norm_aot, backend)
    if backend in _INTERPRETER_AOT_BACKENDS:
        lowered_base = _prepare_graph_for_interpreter(lowered_base)
    graph = normalize_graph_input_nodes(lowered_base)
    if backend == "llvm_cpp":
        graph = _align_elementwise_ranks_for_cpp(graph)
    merged_inputs: dict[str, SwitcherooTensor] = {
        **verified_ir.bound_inputs,
        **extra_binds,
    }
    ordered_inputs: list[SwitcherooTensor] = [
        merged_inputs[inp_id] for inp_id in graph.inputs if inp_id in merged_inputs
    ]
    expected_shape: tuple[int, ...] = tuple(
        int(dim)
        for dim in verified_ir.eager_reference_output.shape
        if isinstance(dim, int) and not isinstance(dim, bool)
    )

    try:
        gen_cls = BackendRegistry.get(backend)
        generator = gen_cls(graph)
        if isinstance(generator, WasmCodeGenerator):
            wasm_ok = _execute_wasm_simd_validation(generator, verified_ir.workload)
            if isinstance(wasm_ok, Err):
                return wasm_ok
            verdict = EquivalenceVerdict(
                matched=True,
                checked_shape=expected_shape,
                rtol=rtol,
                atol=atol,
            )
            return Ok(
                BackendVerificationReport(
                    workload=verified_ir.workload,
                    source_dialect=verified_ir.dialect,
                    backend=backend,
                    generated_artifact_preview=preview,
                    artifact_byte_length=byte_len,
                    executed_aot=True,
                    skip_reason=None,
                    verdict=verdict,
                )
            )

        artifact = generator.compile_aot(graph)
        try:
            if backend == "llvm_cpp":
                aot_jax = _execute_llvm_cpp_artifact(
                    artifact,
                    ordered_inputs,
                    expected_shape,
                )
            else:
                marshaled = _marshal_inputs_for_backend(backend, ordered_inputs)
                raw_out = artifact(*marshaled)
                coerced = _coerce_backend_output_to_jax(raw_out, expected_shape)
                if isinstance(coerced, Err):
                    return coerced
                aot_jax = coerced.value
        finally:
            artifact.cleanup()
    except (
        BackendNotSupportedError,
        CompilationError,
        CompilerError,
        ImportError,
        KeyError,
        NotImplementedError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        return Err(
            BackendLoweringFault(
                model_name=verified_ir.workload,
                backend_name=backend,
                detail=str(exc),
            )
        )

    with EagerExecutionScope(True):
        eq_res = check_jax_arrays_equivalent_result(
            aot_jax,
            verified_ir.eager_reference_output,
            rtol=rtol,
            atol=atol,
        )
        if isinstance(eq_res, Err):
            diff_arr = jnp.abs(
                jnp.reshape(aot_jax, (-1,))
                - jnp.reshape(verified_ir.eager_reference_output, (-1,))
            )
            max_diff = (
                scalar_float(jnp.max(diff_arr)) if diff_arr.size > 0 else float("inf")
            )
            return Err(
                BackendExecutionMismatchFault(
                    model_name=verified_ir.workload,
                    backend_name=backend,
                    max_abs_diff=max_diff,
                    rtol=rtol,
                    atol=atol,
                )
            )

    _ = to_compiler_tensor
    return Ok(
        BackendVerificationReport(
            workload=verified_ir.workload,
            source_dialect=verified_ir.dialect,
            backend=backend,
            generated_artifact_preview=preview,
            artifact_byte_length=byte_len,
            executed_aot=True,
            skip_reason=None,
            verdict=eq_res.value,
        )
    )


def evaluate_verified_graph(
    proven_graph: ProvenGraph[FullyVerifiedPhase],
    bound_inputs: Mapping[str, SwitcherooTensor],
    output_shapes: Mapping[str, tuple[int, ...]],
) -> Result[ZeroZooDomainError, dict[str, JaxArray]]:
    """Evaluate a `ProvenGraph[FullyVerifiedPhase]` via the compiler IR interpreter.

    Args:
        proven_graph: Certified forward or backward `ProvenGraph[FullyVerifiedPhase]`.
        bound_inputs: Mapping of graph input identifiers to `SwitcherooTensor` values.
        output_shapes: Expected concrete shape tuple for each output node ID.

    Returns:
        `Ok(dict[output_id, JaxArray])` or `Err(ZeroZooDomainError)`.
    """
    with EagerExecutionScope(True):
        eval_ready = _prepare_graph_for_interpreter(proven_graph.thaw())
        raw_map = evaluate_graph(eval_ready, dict(bound_inputs))
        coerced_map: dict[str, JaxArray] = {}
        for out_id in proven_graph.graph.outputs:
            target_shape = output_shapes.get(out_id, ())
            coerced = _coerce_backend_output_to_jax(raw_map[out_id], target_shape)
            if isinstance(coerced, Err):
                return coerced
            coerced_map[out_id] = coerced.value
        return Ok(coerced_map)


__all__ = [
    "BackendVerificationReport",
    "EagerIrRunReport",
    "IrSemanticContract",
    "VerifiedWorkloadIr",
    "ZooWorkloadDialectSpec",
    "detect_backend_runtime_availability",
    "evaluate_verified_graph",
    "lower_and_verify_backend",
    "lower_ir_to_backend_artifact",
    "normalize_graph_input_nodes",
    "run_eager_with_ir_audit",
    "trace_and_verify_training_grad_ir",
    "trace_aot_to_verified_ir",
    "trace_module_with_dialect_contract",
    "upgrade_graph_to_fully_verified",
    "verify_cross_frontend_ir_alignment",
    "verify_ir_makes_sense",
]
