"""Eager, AoT, autodiff, and fault-injection `ml-switcheroo-ir` sanity tests."""

from __future__ import annotations

import dataclasses
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import zero_jax.numpy as jnp
from ml_switcheroo_compiler.backends.cuda.cuda import CUDARunner
from ml_switcheroo_compiler.backends.edge.wasm import WasmCodeGenerator
from ml_switcheroo_compiler.backends.metal.metal import MetalRunner
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.backends.rocm.rocm import ROCmRunner
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import (
    Err,
    FullyVerifiedPhase,
    Invalid,
    LogicalGraph,
    LogicalNode,
    NodeId,
    NonEmpty,
    Ok,
    ProvenGraph,
    TensorSpec,
    freeze_graph,
)
from ml_switcheroo_ir.typeclasses import CodecError
from ml_switcheroo_ir.validation.grounding import GroundingReport, audit_graph_grounding
from zero_jax._algebra.dialect import PurePyTreeModule

import zero_zoo.compiler_bridge as cb_mod
from tests.backends._harness import (
    ALL_FIVE_WORKLOADS,
    get_cached_verified_ir,
    get_cached_workload_specs,
)
from zero_zoo._algebra import (
    FRONTEND_DIALECTS,
    ZERO_JAX_DIALECT_CONTRACT,
    BackendExecutionMismatchFault,
    BackendLoweringFault,
    EagerIrBypassFault,
    IrGroundingFault,
    IrSchemaValidationFault,
    IrSemanticSanityFault,
    IrTraceCaptureFault,
    NumericalToleranceFault,
    bridge_jax_to_torch_result,
    bridge_torch_to_jax_result,
    concrete_jax_shape,
    permute_hwio_to_ohwi,
    permute_hwio_to_oihw,
    permute_nchw_to_nhwc,
    permute_nhwc_flatten_fc_to_nchw,
    permute_nhwc_to_nchw,
)
from zero_zoo._types import (
    EagerExecutionScope,
    JaxArray,
    as_jax,
    to_compiler_tensor,
)
from zero_zoo.compiler_bridge import (
    IrSemanticContract,
    VerifiedWorkloadIr,
    ZooWorkloadDialectSpec,
    _coerce_backend_output_to_jax,
    _emit_unbroadcast_to_target_shape,
    _execute_wasm_simd_validation,
    _extract_concrete_int_shape,
    _flatten_backend_scalars,
    _has_metal_cli,
    _infer_bwd_node_shape,
    _lower_conv_general_for_interpreter,
    _marshal_inputs_for_backend,
    _nest_floats_by_shape,
    _normalize_autodiff_onnx_ops,
    _normalize_backend_codegen_ops,
    _normalize_wasm_cpp_source,
    _parse_conv_axis_perm,
    _prepare_graph_for_autodiff,
    _prepare_graph_for_interpreter,
    _sanitize_graph_node_identifiers,
    _strip_chex_assertion_nodes,
    _verify_lossless_json_roundtrip,
    _zero_constant_attr_for_shape,
    detect_backend_runtime_availability,
    evaluate_verified_graph,
    lower_and_verify_backend,
    lower_ir_to_backend_artifact,
    normalize_graph_input_nodes,
    run_eager_with_ir_audit,
    trace_and_verify_training_grad_ir,
    trace_aot_to_verified_ir,
    trace_module_with_dialect_contract,
    upgrade_graph_to_fully_verified,
    verify_cross_frontend_ir_alignment,
    verify_ir_makes_sense,
)
from zero_zoo.matrix_runner import check_equivalence
from zero_zoo.mlp import MLP_SEMANTIC_CONTRACT


@pytest.mark.ir_sanity
def test_eager_ir_routing_and_8_way_parity_across_all_workloads() -> None:
    """Verify Eager mode routes all 40 `(5 workloads x 8 dialects)` pairs via IR."""
    for workload_name in ALL_FIVE_WORKLOADS:
        spec_map = get_cached_workload_specs(workload_name)
        assert tuple(spec_map.keys()) == FRONTEND_DIALECTS
        anchor_out: JaxArray | None = None
        for dialect in FRONTEND_DIALECTS:
            res = run_eager_with_ir_audit(spec_map[dialect])
            assert isinstance(res, Ok), f"{workload_name}/{dialect}: {res}"
            report = res.value
            assert report.workload == workload_name
            assert report.dialect == dialect
            assert report.eager_ir_steps > 0
            assert len(report.sampled_proven_graphs) > 0
            assert len(report.observed_op_types) > 0
            if anchor_out is None:
                anchor_out = report.output
            else:
                assert check_equivalence(
                    anchor_out,
                    report.output,
                    rtol=1e-4,
                    atol=1e-4,
                )


@pytest.mark.ir_sanity
def test_aot_ir_proofs_semantics_and_8_way_alignment_across_all_workloads() -> None:
    """Verify AoT mode proves `FullyVerifiedPhase` and 8-way parity on all 40 pairs."""
    for workload_name in ALL_FIVE_WORKLOADS:
        verified_list: list[VerifiedWorkloadIr] = []
        for dialect in FRONTEND_DIALECTS:
            verified = get_cached_verified_ir(workload_name, dialect)
            grounding = audit_graph_grounding(verified.proven_graph.thaw())
            assert grounding.hallucination_score == 0.0
            assert len(verified.canonical_op_histogram) > 0
            assert check_equivalence(
                verified.aot_interpreted_output,
                verified.eager_reference_output,
                rtol=1e-4,
                atol=1e-4,
            )
            verified_list.append(verified)

        align_res = verify_cross_frontend_ir_alignment(
            verified_list,
            rtol=1e-4,
            atol=1e-4,
        )
        assert isinstance(align_res, Ok), f"{workload_name}: {align_res}"
        assert align_res.value.matched is True


@pytest.mark.ir_sanity
def test_reverse_mode_autodiff_ir_across_all_8_dialects_mlp_and_cnn() -> None:
    """Verify `grad_proven` backward IR reaches `FullyVerifiedPhase` on MLP and CNN."""
    for workload_name in ("mlp", "cnn"):
        for dialect in FRONTEND_DIALECTS:
            fwd_ir = get_cached_verified_ir(workload_name, dialect)
            param_ids = [
                inp_id
                for inp_id in fwd_ir.proven_graph.graph.inputs
                if inp_id.startswith("param_")
            ]
            assert len(param_ids) >= 2
            loss_out_id = fwd_ir.proven_graph.graph.outputs[0]
            bwd_res = trace_and_verify_training_grad_ir(fwd_ir, param_ids, loss_out_id)
            assert isinstance(bwd_res, Ok), f"{fwd_ir.workload}/{dialect}: {bwd_res}"
            bwd_proven = bwd_res.value
            assert len(bwd_proven.graph.outputs) == len(param_ids)
            out_shapes = {
                out_id: concrete_jax_shape(JaxArray(fwd_ir.bound_inputs[pid]))
                for pid, out_id in zip(
                    param_ids,
                    bwd_proven.graph.outputs,
                    strict=True,
                )
            }
            eval_res = evaluate_verified_graph(
                bwd_proven,
                fwd_ir.bound_inputs,
                out_shapes,
            )
            assert isinstance(eval_res, Ok)
            for pid, out_id in zip(param_ids, bwd_proven.graph.outputs, strict=True):
                expected_s = concrete_jax_shape(JaxArray(fwd_ir.bound_inputs[pid]))
                assert concrete_jax_shape(eval_res.value[out_id]) == expected_s


@pytest.mark.ir_sanity
def test_spatial_layout_permutations_and_dialect_bridges() -> None:
    """Verify NHWC <-> NCHW, HWIO -> OIHW/OHWI, flatten FC, and Torch/JAX bridges."""
    with EagerExecutionScope(True):
        nhwc = as_jax(
            jnp.reshape(jnp.arange(2 * 3 * 4 * 5, dtype=jnp.float32), (2, 3, 4, 5))
        )
        nchw = permute_nhwc_to_nchw(nhwc)
        assert concrete_jax_shape(nchw) == (2, 5, 3, 4)
        roundtrip = permute_nchw_to_nhwc(nchw)
        assert check_equivalence(nhwc, roundtrip)

        kernel_hwio = as_jax(jnp.ones((3, 3, 2, 4)))
        assert concrete_jax_shape(permute_hwio_to_oihw(kernel_hwio)) == (4, 2, 3, 3)
        assert concrete_jax_shape(permute_hwio_to_ohwi(kernel_hwio)) == (4, 3, 3, 2)

        fc_nhwc = as_jax(jnp.reshape(jnp.arange(64, dtype=jnp.float32), (32, 2)))
        fc_nchw_pt = permute_nhwc_flatten_fc_to_nchw(
            fc_nhwc, height=4, width=4, channels=2
        )
        assert concrete_jax_shape(fc_nchw_pt) == (2, 32)

        pt_res = bridge_jax_to_torch_result(nhwc, adapt_spatial_layout=True)
        assert isinstance(pt_res, Ok)
        assert pt_res.value.shape == (2, 5, 3, 4)
        back_res = bridge_torch_to_jax_result(pt_res.value, adapt_spatial_layout=True)
        assert isinstance(back_res, Ok)
        assert check_equivalence(nhwc, back_res.value)

        pt_no_adapt = bridge_jax_to_torch_result(nhwc, adapt_spatial_layout=False)
        assert isinstance(pt_no_adapt, Ok)
        assert pt_no_adapt.value.shape == (2, 3, 4, 5)
        jax_no_adapt = bridge_torch_to_jax_result(
            pt_no_adapt.value,
            adapt_spatial_layout=False,
        )
        assert isinstance(jax_no_adapt, Ok)
        assert check_equivalence(nhwc, jax_no_adapt.value)


@pytest.mark.ir_sanity
def test_ir_negative_fault_injection_and_validation_accumulation() -> None:
    """Verify negative IR bypass, cycle, hallucination, and contract sanity faults."""
    with EagerExecutionScope(True):
        precomputed = as_jax(jnp.ones((4, 2)))
        nan_precomputed = as_jax(jnp.asarray([[float("nan"), 1.0]]))

    def _bypass_runner() -> JaxArray:
        """Return a precomputed array without executing any IR operations.

        Returns:
            Precomputed `JaxArray` bypassing eager IR evaluation.
        """
        return precomputed

    def _nan_runner() -> JaxArray:
        """Execute an eager operation producing a `NaN` output tensor.

        Returns:
            `JaxArray` containing `NaN`.
        """
        return nan_precomputed + 1.0

    def _failed_aot_tracer() -> Err[IrTraceCaptureFault]:
        """Return a synthetic `IrTraceCaptureFault` for negative AoT testing.

        Returns:
            `Err(IrTraceCaptureFault)`.
        """
        return Err(
            IrTraceCaptureFault(
                model_name="mlp",
                dialect_name="zero_jax",
                detail="synthetic trace failure",
            )
        )

    bypass_spec = ZooWorkloadDialectSpec(
        workload="mlp",
        dialect="zero_jax",
        eager_runner=_bypass_runner,
        aot_tracer=_failed_aot_tracer,
        semantic_contract=MLP_SEMANTIC_CONTRACT,
    )
    bypass_res = run_eager_with_ir_audit(bypass_spec)
    assert isinstance(bypass_res, Err)
    assert isinstance(bypass_res.error, EagerIrBypassFault)

    trace_err_res = trace_aot_to_verified_ir(bypass_spec)
    assert isinstance(trace_err_res, Err)
    assert isinstance(trace_err_res.error, IrTraceCaptureFault)

    nan_spec = ZooWorkloadDialectSpec(
        workload="mlp",
        dialect="zero_jax",
        eager_runner=_nan_runner,
        aot_tracer=_failed_aot_tracer,
        semantic_contract=MLP_SEMANTIC_CONTRACT,
    )
    nan_res = run_eager_with_ir_audit(nan_spec)
    assert isinstance(nan_res, Err)
    assert isinstance(nan_res.error, IrSemanticSanityFault)
    assert nan_res.error.invariant == "eager_output_finite"

    cyclic_graph = LogicalGraph(name="cyclic_bad")
    cyclic_graph.inputs = ["x"]
    cyclic_graph.input_specs["x"] = TensorSpec(shape=(2, 2), dtype=IRDType("float32"))
    cyclic_graph.nodes["n1"] = LogicalNode(
        id="n1",
        op_type="Add",
        domain="ai.onnx",
        inputs=["x", "n2"],
        outputs=["n1"],
    )
    cyclic_graph.nodes["n2"] = LogicalNode(
        id="n2",
        op_type="Add",
        domain="ai.onnx",
        inputs=["n1", "x"],
        outputs=["n2"],
    )
    cyclic_graph.outputs = ["n2"]
    cyc_res = upgrade_graph_to_fully_verified(cyclic_graph, "mlp", "zero_jax")
    assert isinstance(cyc_res, Err)
    assert isinstance(cyc_res.error, IrSchemaValidationFault)

    ungrounded = LogicalGraph(name="hallucinated_bad")
    ungrounded.inputs = ["x"]
    ungrounded.input_specs["x"] = TensorSpec(shape=(2, 2), dtype=IRDType("float32"))
    ungrounded.nodes["h1"] = LogicalNode(
        id="h1",
        op_type="InventedQuantumTeleportOp",
        domain="ai.onnx",
        inputs=["x"],
        outputs=["h1"],
        shape_metadata=(2, 2),
    )
    ungrounded.outputs = ["h1"]
    halluc_res = upgrade_graph_to_fully_verified(ungrounded, "mlp", "zero_jax")
    assert isinstance(halluc_res, Err)
    assert isinstance(halluc_res.error, (IrGroundingFault, IrSchemaValidationFault))

    mlp_ir = get_cached_verified_ir("mlp", "flax_nnx")
    cnn_ir = get_cached_verified_ir("cnn", "flax_nnx")

    impossible_contract = IrSemanticContract(
        workload="mlp",
        required_op_families=(frozenset({"Conv"}),),
        forbidden_op_patterns=("matmul",),
        min_input_arity=99,
        min_node_count=500,
        max_node_count=1000,
        expected_output_shape=(4, 2),
    )
    multi_fault_val = verify_ir_makes_sense(
        proven=mlp_ir.proven_graph,
        bound_inputs=mlp_ir.bound_inputs,
        eager_ref=mlp_ir.eager_reference_output,
        contract=impossible_contract,
        dialect="flax_nnx",
    )
    assert isinstance(multi_fault_val, Invalid)
    assert len(multi_fault_val.errors) >= 4

    wrong_shape_contract = IrSemanticContract(
        workload="mlp",
        required_op_families=MLP_SEMANTIC_CONTRACT.required_op_families,
        forbidden_op_patterns=(),
        min_input_arity=1,
        min_node_count=1,
        max_node_count=200,
        expected_output_shape=(8, 8),
    )
    shape_val = verify_ir_makes_sense(
        proven=mlp_ir.proven_graph,
        bound_inputs=mlp_ir.bound_inputs,
        eager_ref=mlp_ir.eager_reference_output,
        contract=wrong_shape_contract,
        dialect="flax_nnx",
    )
    assert isinstance(shape_val, Invalid)
    assert isinstance(shape_val.errors.head, IrSemanticSanityFault)

    with EagerExecutionScope(True):
        bad_ref = mlp_ir.eager_reference_output + 100.0
    tol_val = verify_ir_makes_sense(
        proven=mlp_ir.proven_graph,
        bound_inputs=mlp_ir.bound_inputs,
        eager_ref=bad_ref,
        contract=MLP_SEMANTIC_CONTRACT,
        dialect="flax_nnx",
    )
    assert isinstance(tol_val, Invalid)
    assert isinstance(tol_val.errors.head, NumericalToleranceFault)

    empty_align = verify_cross_frontend_ir_alignment([])
    assert isinstance(empty_align, Err)
    assert isinstance(empty_align.error, IrSemanticSanityFault)

    mismatch_align = verify_cross_frontend_ir_alignment([mlp_ir, cnn_ir])
    assert isinstance(mismatch_align, Err)
    assert isinstance(mismatch_align.error, IrSemanticSanityFault)

    diverged_ir = VerifiedWorkloadIr(
        workload="mlp",
        dialect="zero_torch",
        proven_graph=mlp_ir.proven_graph,
        bound_inputs=mlp_ir.bound_inputs,
        eager_reference_output=bad_ref,
        aot_interpreted_output=bad_ref,
        canonical_op_histogram=mlp_ir.canonical_op_histogram,
    )
    div_align = verify_cross_frontend_ir_alignment([mlp_ir, diverged_ir])
    assert isinstance(div_align, Err)
    assert isinstance(div_align.error, NumericalToleranceFault)

    aot_only_diverged = VerifiedWorkloadIr(
        workload="mlp",
        dialect="zero_torch",
        proven_graph=mlp_ir.proven_graph,
        bound_inputs=mlp_ir.bound_inputs,
        eager_reference_output=mlp_ir.eager_reference_output,
        aot_interpreted_output=bad_ref,
        canonical_op_histogram=mlp_ir.canonical_op_histogram,
    )
    aot_div_res = verify_cross_frontend_ir_alignment([mlp_ir, aot_only_diverged])
    assert isinstance(aot_div_res, Err)


@pytest.mark.ir_sanity
def test_compiler_bridge_internal_normalization_and_availability_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `compiler_bridge` graph normalizers, coercers, and availability.

    Args:
        monkeypatch: Pytest monkeypatch fixture for deterministic fault simulation.
    """
    with EagerExecutionScope(True):
        arr_2 = as_jax(jnp.asarray([1.0, 2.0]))
        sw_2 = to_compiler_tensor(arr_2)
        arr_42 = as_jax(jnp.ones((4, 2)))
        sw_42 = to_compiler_tensor(arr_42)

    g_in = LogicalGraph(name="norm_inputs")
    g_in.inputs = ["x_pre", "w_init", "sym_x", "no_spec_x"]
    g_in.nodes["x_pre"] = LogicalNode(
        id="x_pre", op_type="Input", inputs=[], outputs=["x_pre"]
    )
    g_in.initializers["w_init"] = [1.0, 2.0]
    g_in.input_specs["sym_x"] = TensorSpec(shape=("B", 2), dtype=IRDType("float32"))
    normed_g = normalize_graph_input_nodes(g_in)
    assert "x_pre" in normed_g.nodes and "no_spec_x" in normed_g.nodes

    g_cg = LogicalGraph(name="codegen_norm")
    g_cg.inputs = ["x", "c_in"]
    g_cg.nodes["p_bad"] = LogicalNode(
        id="p_bad",
        op_type="Permute",
        inputs=["x"],
        outputs=["p_bad"],
        attributes={"dims": "invalid"},
    )
    g_cg.nodes["div_n"] = LogicalNode(
        id="div_n",
        op_type="Divide",
        inputs=["x", "x"],
        outputs=["div_n"],
    )
    g_cg.nodes["w_other"] = LogicalNode(
        id="w_other",
        op_type="Where",
        inputs=["p_bad", "x", "x"],
        outputs=["w_other"],
    )
    g_cg.nodes["g_keep"] = LogicalNode(
        id="g_keep",
        op_type="Greater",
        inputs=["x", "x"],
        outputs=["g_keep"],
    )
    g_cg.nodes["w_keep"] = LogicalNode(
        id="w_keep",
        op_type="Where",
        inputs=["g_keep", "x", "x"],
        outputs=["w_keep"],
    )
    g_cg.nodes["c_in"] = LogicalNode(
        id="c_in",
        op_type="Constant",
        inputs=[],
        outputs=["c_in"],
        attributes={"value": [1.0, 2.0]},
    )
    g_cg.outputs = ["div_n", "w_other", "g_keep", "w_keep"]
    norm_cg, lifted_binds = _normalize_backend_codegen_ops(g_cg, "webgpu")
    assert norm_cg.nodes["div_n"].op_type == "Div"
    assert "g_keep" in norm_cg.nodes and "c_in" in lifted_binds

    bad_pure = PurePyTreeModule(
        params={},
        buffers={},
        forward_fn=lambda _p, _b, _i: Err(
            InvariantViolationFault(subsystem="t", invariant="i", context="c")
        ),
    )
    assert isinstance(
        trace_module_with_dialect_contract(
            ZERO_JAX_DIALECT_CONTRACT,
            bad_pure,
            (sw_42,),
            arr_42,
            "mlp",
            "zero_jax",
        ),
        Err,
    )
    failing_contract = dataclasses.replace(
        ZERO_JAX_DIALECT_CONTRACT,
        functionalize_module=lambda _m: Err(
            InvariantViolationFault(subsystem="t", invariant="f", context="c")
        ),
    )
    assert isinstance(
        trace_module_with_dialect_contract(
            failing_contract,
            bad_pure,
            (sw_42,),
            arr_42,
            "mlp",
            "zero_jax",
        ),
        Err,
    )

    g_san = LogicalGraph(name="sanitize_and_chex")
    g_san.inputs = ["x"]
    g_san.nodes["v_0"] = LogicalNode(
        id="v_0", op_type="Relu", domain="ai.onnx", inputs=["x"], outputs=["v_0"]
    )
    g_san.nodes["bad-id-1"] = LogicalNode(
        id="bad-id-1",
        op_type="Relu",
        domain="ai.onnx",
        inputs=["v_0"],
        outputs=["bad-id-1"],
    )
    g_san.nodes["port_user"] = LogicalNode(
        id="port_user",
        op_type="Relu",
        domain="ai.onnx",
        inputs=["bad-id-1:0"],
        outputs=["port_user"],
    )
    g_san.nodes["chex_assert"] = LogicalNode(
        id="chex_assert",
        op_type="Assert",
        domain="chex",
        inputs=["v_0"],
        outputs=["chex_assert"],
    )
    g_san.outputs = ["port_user"]
    cleaned_san = _sanitize_graph_node_identifiers(_strip_chex_assertion_nodes(g_san))
    assert "chex_assert" not in cleaned_san.nodes
    assert "v_1:0" in cleaned_san.nodes["port_user"].inputs

    simple_valid = LogicalGraph(name="simple_valid")
    simple_valid.inputs = ["x"]
    simple_valid.input_specs["x"] = TensorSpec(shape=(2,), dtype=IRDType("float32"))
    simple_valid.nodes["r1"] = LogicalNode(
        id="r1",
        op_type="Relu",
        domain="ai.onnx",
        inputs=["x"],
        outputs=["r1"],
        shape_metadata=(2,),
    )
    simple_valid.outputs = ["r1"]
    with monkeypatch.context() as mp:
        mp.setattr(
            cb_mod,
            "upgrade_to_sharding_valid",
            lambda _p: Invalid(NonEmpty(head="bad_shard", tail=())),
        )
        sh_err = upgrade_graph_to_fully_verified(simple_valid, "mlp", "zero_jax")
        assert isinstance(sh_err, Err)
        assert isinstance(sh_err.error, IrSchemaValidationFault)

    with monkeypatch.context() as mp:
        mp.setattr(
            cb_mod,
            "audit_graph_grounding",
            lambda _g: GroundingReport(is_grounded=False, hallucination_score=0.5),
        )
        gr_err_1 = upgrade_graph_to_fully_verified(simple_valid, "mlp", "zero_jax")
        assert isinstance(gr_err_1, Err) and isinstance(
            gr_err_1.error, IrGroundingFault
        )
        mp.setattr(
            cb_mod,
            "upgrade_to_fully_verified",
            lambda _p: Invalid(NonEmpty(head="ungrounded", tail=())),
        )
        gr_err_2 = upgrade_graph_to_fully_verified(simple_valid, "mlp", "zero_jax")
        assert isinstance(gr_err_2, Err) and isinstance(
            gr_err_2.error, IrGroundingFault
        )

    assert _flatten_backend_scalars(1.5) == [1.5]
    assert _flatten_backend_scalars(["non_num", [1.0, 2.0]]) == [1.0, 2.0]

    class _LazyDouble:
        """Minimal `_ComputeProtocol` test double."""

        def compute(self) -> list[float]:
            """Return materialized float list.

            Returns:
                2-element float list.
            """
            return [1.0, 2.0]

    class _SparseDouble:
        """Minimal `_TodenseProtocol` test double."""

        def todense(self) -> list[float]:
            """Return dense float list.

            Returns:
                2-element float list.
            """
            return [1.0, 2.0]

    class _ArrowDouble:
        """Minimal `_ToPylistProtocol` test double."""

        def to_pylist(self) -> list[float | int | bool | None]:
            """Return columnar list including `None`.

            Returns:
                2-element list containing `None`.
            """
            return [1.0, None]

    assert isinstance(_coerce_backend_output_to_jax([arr_42], (4, 2)), Ok)
    assert isinstance(_coerce_backend_output_to_jax(_LazyDouble(), (2,)), Ok)
    assert isinstance(_coerce_backend_output_to_jax(_SparseDouble(), (2,)), Ok)
    assert isinstance(
        _coerce_backend_output_to_jax(struct.pack("<2f", 1.0, 2.0), (2,)),
        Ok,
    )
    assert isinstance(_coerce_backend_output_to_jax(b"bad", (1,)), Err)
    assert isinstance(_coerce_backend_output_to_jax(_ArrowDouble(), (2,)), Ok)
    assert isinstance(_coerce_backend_output_to_jax(2.5, ()), Ok)
    assert isinstance(_coerce_backend_output_to_jax([2.5], ()), Ok)
    assert isinstance(_coerce_backend_output_to_jax([[1.0, 2.0]], (2,)), Ok)
    assert isinstance(_coerce_backend_output_to_jax(None, (1,)), Err)

    assert _parse_conv_axis_perm("NHWC", "NCHW") == [0, 3, 1, 2]
    assert _parse_conv_axis_perm("XXXX", "NCHW") == [0, 1, 2, 3]
    assert _parse_conv_axis_perm(["x", 1, 2, 3], "NCHW") == [0, 1, 2, 3]
    assert _parse_conv_axis_perm(99, "NCHW") == [0, 1, 2, 3]

    g_interp = LogicalGraph(name="interp_norm")
    g_interp.inputs = ["a", "b", "w"]
    g_interp.nodes["cg_bad"] = LogicalNode(
        id="cg_bad",
        op_type="ConvGeneralDilated",
        inputs=["a", "w"],
        outputs=["cg_bad"],
        attributes={
            "dimension_numbers": ["NCHW", "OIHW", [0, 9, 1, 2]],
            "window_strides": "bad",
            "feature_group_count": "bad",
            "padding": "VALID",
        },
    )
    g_interp.nodes["min_n"] = LogicalNode(
        id="min_n", op_type="Min", inputs=["a", "b"], outputs=["min_n"]
    )
    g_interp.nodes["red_int"] = LogicalNode(
        id="red_int",
        op_type="ReduceSum",
        inputs=["a"],
        outputs=["red_int"],
        attributes={"axis": 0},
    )
    g_interp.nodes["sq_int"] = LogicalNode(
        id="sq_int",
        op_type="Squeeze",
        inputs=["a"],
        outputs=["sq_int"],
        attributes={"axis": 0},
    )
    g_interp.nodes["conv_1"] = LogicalNode(
        id="conv_1",
        op_type="Conv",
        inputs=["a", "w"],
        outputs=["conv_1"],
        attributes={"strides": "bad", "pads": [0, 0, 0, 0], "group": "bad"},
    )
    g_interp.nodes["conv_2"] = LogicalNode(
        id="conv_2",
        op_type="Conv",
        inputs=["a", "w"],
        outputs=["conv_2"],
        attributes={"strides": [1, 1], "auto_pad": "SAME_UPPER", "group": 1},
    )
    g_interp.nodes["ge_n"] = LogicalNode(
        id="ge_n", op_type="GreaterOrEqual", inputs=["a", "b"], outputs=["ge_n"]
    )
    g_interp.nodes["le_n"] = LogicalNode(
        id="le_n", op_type="LessOrEqual", inputs=["a", "b"], outputs=["le_n"]
    )
    g_interp.nodes["red_none"] = LogicalNode(
        id="red_none", op_type="ReduceSum", inputs=["a"], outputs=["red_none"]
    )
    g_interp.nodes["usq_none"] = LogicalNode(
        id="usq_none", op_type="Unsqueeze", inputs=["a"], outputs=["usq_none"]
    )
    g_interp.nodes["ip_no_kw"] = LogicalNode(
        id="ip_no_kw", op_type="index_put", inputs=["a", "b"], outputs=["ip_no_kw"]
    )
    g_interp.nodes["ip_kw"] = LogicalNode(
        id="ip_kw",
        op_type="index_put",
        inputs=["a", "b"],
        outputs=["ip_kw"],
        attributes={"kwargs": {"axes": [0]}},
    )
    g_interp.outputs = ["ge_n"]
    _ = _lower_conv_general_for_interpreter(g_interp)
    norm_interp = _prepare_graph_for_interpreter(g_interp)
    assert norm_interp.nodes["min_n"].op_type == "Minimum"
    assert norm_interp.nodes["ge_n"].op_type == "GreaterEqual"
    assert norm_interp.nodes["conv_1"].op_type == "Conv2D"

    mlp_ir = get_cached_verified_ir("mlp", "flax_nnx")
    with monkeypatch.context() as mp:
        mp.setattr(
            cb_mod,
            "graph_from_json_result",
            lambda _s: Err(
                CodecError(
                    path=(),
                    expected="LogicalGraph",
                    actual_description="corrupt json",
                    message="corrupt json",
                )
            ),
        )
        assert _verify_lossless_json_roundtrip(simple_valid) is False
        rt_fault = verify_ir_makes_sense(
            proven=mlp_ir.proven_graph,
            bound_inputs=mlp_ir.bound_inputs,
            eager_ref=mlp_ir.eager_reference_output,
            contract=MLP_SEMANTIC_CONTRACT,
            dialect="flax_nnx",
        )
        assert isinstance(rt_fault, Invalid)

    dangling_g = mlp_ir.proven_graph.thaw()
    dangling_g.nodes["inp_explicit"] = LogicalNode(
        id="inp_explicit", op_type="Input", inputs=[], outputs=["inp_explicit"]
    )
    dangling_g.nodes["dangling_n"] = LogicalNode(
        id="dangling_n",
        op_type="Relu",
        domain="ai.onnx",
        inputs=["nonexistent_ssa"],
        outputs=["dangling_n"],
    )
    dangling_g.outputs = ["nonexistent_output"]
    dangling_proven: ProvenGraph[FullyVerifiedPhase] = ProvenGraph(
        freeze_graph(dangling_g),
        tuple(NodeId(nid) for nid in dangling_g.nodes),
    )
    assert isinstance(
        verify_ir_makes_sense(
            proven=dangling_proven,
            bound_inputs=mlp_ir.bound_inputs,
            eager_ref=mlp_ir.eager_reference_output,
            contract=MLP_SEMANTIC_CONTRACT,
            dialect="flax_nnx",
        ),
        Invalid,
    )

    assert isinstance(
        verify_ir_makes_sense(
            proven=mlp_ir.proven_graph,
            bound_inputs={},
            eager_ref=mlp_ir.eager_reference_output,
            contract=MLP_SEMANTIC_CONTRACT,
            dialect="flax_nnx",
        ),
        Invalid,
    )
    with monkeypatch.context() as mp:
        out_key = mlp_ir.proven_graph.graph.outputs[0]
        mp.setattr(cb_mod, "evaluate_graph", lambda _g, _b: {out_key: None})
        assert isinstance(
            verify_ir_makes_sense(
                proven=mlp_ir.proven_graph,
                bound_inputs=mlp_ir.bound_inputs,
                eager_ref=mlp_ir.eager_reference_output,
                contract=MLP_SEMANTIC_CONTRACT,
                dialect="flax_nnx",
            ),
            Invalid,
        )
        assert isinstance(
            evaluate_verified_graph(
                mlp_ir.proven_graph,
                mlp_ir.bound_inputs,
                {out_key: (4, 2)},
            ),
            Err,
        )

    cyclic_g = LogicalGraph(name="cyc_spec")
    cyclic_g.nodes["c1"] = LogicalNode(
        id="c1", op_type="Relu", inputs=["c2"], outputs=["c1"]
    )
    cyclic_g.nodes["c2"] = LogicalNode(
        id="c2", op_type="Relu", inputs=["c1"], outputs=["c2"]
    )
    cyclic_g.outputs = ["c2"]
    cyc_spec = ZooWorkloadDialectSpec(
        workload="mlp",
        dialect="zero_jax",
        eager_runner=lambda: arr_42,
        aot_tracer=lambda: Ok((cyclic_g, {}, arr_42)),
        semantic_contract=MLP_SEMANTIC_CONTRACT,
    )
    assert isinstance(trace_aot_to_verified_ir(cyc_spec), Err)

    bad_contract_spec = ZooWorkloadDialectSpec(
        workload="mlp",
        dialect="flax_nnx",
        eager_runner=lambda: arr_42,
        aot_tracer=lambda: Ok(
            (mlp_ir.proven_graph.thaw(), mlp_ir.bound_inputs, arr_42 + 999.0)
        ),
        semantic_contract=MLP_SEMANTIC_CONTRACT,
    )
    assert isinstance(trace_aot_to_verified_ir(bad_contract_spec), Err)

    assert _zero_constant_attr_for_shape(()) == 0.0
    assert _infer_bwd_node_shape(
        LogicalNode(id="r", op_type="Reshape", inputs=["x"], shape_metadata=(2, 2)),
        {"x": (4,)},
    ) == (2, 2)
    assert _infer_bwd_node_shape(
        LogicalNode(
            id="sq1",
            op_type="Squeeze",
            inputs=["x"],
            attributes={"axis": 0},
        ),
        {"x": (1, 3)},
    ) == (3,)
    assert _infer_bwd_node_shape(
        LogicalNode(id="sq2", op_type="Squeeze", inputs=["x"], attributes={}),
        {"x": (1, 3, 1)},
    ) == (3,)
    assert _infer_bwd_node_shape(
        LogicalNode(
            id="usq",
            op_type="Unsqueeze",
            inputs=["x"],
            attributes={"axes": [0, 3]},
        ),
        {"x": ()},
    ) == (1,)
    assert _infer_bwd_node_shape(
        LogicalNode(
            id="rs1",
            op_type="ReduceSum",
            inputs=["x"],
            attributes={"axes": [0], "keepdims": 1},
        ),
        {"x": (2, 3)},
    ) == (1, 3)
    assert _infer_bwd_node_shape(
        LogicalNode(
            id="rs2",
            op_type="ReduceSum",
            inputs=["x"],
            attributes={"axis": 0, "keepdims": 0},
        ),
        {"x": (2, 3)},
    ) == (3,)
    assert _infer_bwd_node_shape(
        LogicalNode(
            id="rs3",
            op_type="ReduceSum",
            inputs=["x"],
            attributes={"axis": "bad", "keepdims": 0},
        ),
        {"x": (2, 3)},
    ) == (2, 3)

    ub_nodes: dict[str, LogicalNode] = {}
    assert _emit_unbroadcast_to_target_shape(ub_nodes, "s", (2, 2), (2, 2), "t0") == "s"
    _ = _emit_unbroadcast_to_target_shape(ub_nodes, "s", (2, 3), (2, 5), "t1")
    _ = _emit_unbroadcast_to_target_shape(ub_nodes, "s", (2,), (2, 4), "t2")
    _ = _emit_unbroadcast_to_target_shape(
        ub_nodes, "s", (4, 4, 9, 2), (3, 3, 1, 2), "t3"
    )

    g_ad = LogicalGraph(name="ad_prep")
    g_ad.input_specs["a"] = TensorSpec(shape=(2, 2), dtype=IRDType("float32"))
    g_ad.nodes["a"] = LogicalNode(id="a", op_type="Input", inputs=[], outputs=["a"])
    g_ad.nodes["m"] = LogicalNode(
        id="m", op_type="Min", inputs=["a", "a"], outputs=["m"]
    )
    g_ad.nodes["rs_pre"] = LogicalNode(
        id="rs_pre",
        op_type="Reshape",
        inputs=["a", "m"],
        outputs=["rs_pre"],
        attributes={"shape": [2, 2]},
        shape_metadata=(2, 2),
    )
    g_ad.nodes["cat3"] = LogicalNode(
        id="cat3",
        op_type="Concat",
        inputs=["a", "unknown_in", "a"],
        outputs=["cat3"],
        attributes={"axis": -1},
        shape_metadata=(2, 6),
    )
    prep_ad = _prepare_graph_for_autodiff(g_ad)
    assert prep_ad.nodes["m"].op_type == "Minimum"

    g_bwd = LogicalGraph(name="bwd_norm")
    g_bwd.input_specs["p_small"] = TensorSpec(shape=(1, 2), dtype=IRDType("float32"))
    g_bwd.nodes["in_drop"] = LogicalNode(
        id="in_drop", op_type="Input", inputs=[], outputs=["in_drop"]
    )
    g_bwd.nodes["g_big"] = LogicalNode(
        id="g_big",
        op_type="Identity",
        inputs=[],
        outputs=["g_big"],
        shape_metadata=(4, 2),
    )
    g_bwd.nodes["bred"] = LogicalNode(
        id="bred",
        op_type="BroadcastReduce",
        inputs=["g_big", "p_small"],
        outputs=["bred"],
    )
    g_bwd.nodes["r_empty"] = LogicalNode(
        id="r_empty", op_type="Reshape", inputs=["bred"], outputs=["r_empty"]
    )
    g_bwd.nodes["ip1"] = LogicalNode(
        id="ip1",
        op_type="IndexPut",
        inputs=["r_empty", "r_empty"],
        outputs=["ip1"],
        attributes={},
    )
    g_bwd.nodes["ip2"] = LogicalNode(
        id="ip2",
        op_type="IndexPut",
        inputs=["g_big", "g_big"],
        outputs=["ip2"],
        attributes={"axes": "bad"},
        shape_metadata=(4, 2),
    )
    g_bwd.nodes["ip3"] = LogicalNode(
        id="ip3",
        op_type="IndexPut",
        inputs=["g_big", "g_big"],
        outputs=["ip3"],
        attributes={"axes": ["bad", 9], "starts": [0, 0], "ends": [1, 1]},
        shape_metadata=(4, 2),
    )
    g_bwd.outputs = ["ip3"]
    norm_bwd = _normalize_autodiff_onnx_ops(g_bwd)
    assert norm_bwd.nodes["bred"].op_type == "ReduceSum"

    assert isinstance(
        trace_and_verify_training_grad_ir(mlp_ir, ("param_0",), "missing_loss"),
        Err,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            cb_mod,
            "upgrade_graph_to_fully_verified",
            lambda _g, model_name, dialect_name: Err(
                IrSchemaValidationFault(
                    model_name=model_name,
                    dialect_name=dialect_name,
                    diagnostics=("bwd err",),
                )
            ),
        )
        assert isinstance(
            trace_and_verify_training_grad_ir(
                mlp_ir,
                ("param_0",),
                mlp_ir.proven_graph.graph.outputs[0],
            ),
            Err,
        )
    with monkeypatch.context() as mp:
        mp.setattr(
            cb_mod,
            "_coerce_backend_output_to_jax",
            lambda _r, _s: Err(
                BackendLoweringFault(
                    model_name="mlp", backend_name="eval", detail="bad grad"
                )
            ),
        )
        assert isinstance(
            trace_and_verify_training_grad_ir(
                mlp_ir,
                ("param_0",),
                mlp_ir.proven_graph.graph.outputs[0],
            ),
            Err,
        )
    with EagerExecutionScope(True):
        nan_grad_arr = as_jax(jnp.asarray([float("nan"), 1.0]))
    with monkeypatch.context() as mp:
        mp.setattr(
            cb_mod,
            "_coerce_backend_output_to_jax",
            lambda _r, _s: Ok(nan_grad_arr),
        )
        assert isinstance(
            trace_and_verify_training_grad_ir(
                mlp_ir,
                ("param_0",),
                mlp_ir.proven_graph.graph.outputs[0],
            ),
            Err,
        )

    with monkeypatch.context() as mp:
        mp.setattr(shutil, "which", lambda _cmd: None)
        assert _has_metal_cli() is False
        assert detect_backend_runtime_availability("llvm_cpp")[0] is False
        assert detect_backend_runtime_availability("edge_wasm_simd")[0] is False

    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "linux")
        assert detect_backend_runtime_availability("mlx")[0] is False

    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "darwin")
        mp.setattr(platform, "machine", lambda: "arm64")
        mp.setattr(cb_mod, "_has_python_packages", lambda _pkgs: True)
        mp.setattr(cb_mod, "_has_metal_cli", lambda: True)
        mp.setattr(shutil, "which", lambda _cmd: "/usr/bin/mock")
        mp.setattr(CUDARunner, "is_available", staticmethod(lambda: True))
        mp.setattr(ROCmRunner, "is_available", staticmethod(lambda: True))
        mp.setattr(MetalRunner, "is_available", staticmethod(lambda: True))
        assert detect_backend_runtime_availability("mlx") == (True, None)
        assert detect_backend_runtime_availability("cuda") == (True, None)
        assert detect_backend_runtime_availability("cupy") == (True, None)
        assert detect_backend_runtime_availability("rocm") == (True, None)
        assert detect_backend_runtime_availability("dpnp") == (True, None)
        assert detect_backend_runtime_availability("metal") == (True, None)

    assert _extract_concrete_int_shape(["B", 4]) == (4,)
    assert _normalize_wasm_cpp_source("int main() { return 0; }") == (
        "int main() { return 0; }"
    )
    assert _nest_floats_by_shape([], (), as_integers=True) == 0
    assert _nest_floats_by_shape([], (), as_integers=False) == 0.0
    assert len(_marshal_inputs_for_backend("cuda", [sw_2])) == 1
    assert len(_marshal_inputs_for_backend("edge_onnx", [sw_2])) == 1

    wasm_gen = WasmCodeGenerator(mlp_ir.proven_graph.thaw())
    with monkeypatch.context() as mp:
        mp.setattr(shutil, "which", lambda _c: None)
        assert isinstance(_execute_wasm_simd_validation(wasm_gen, "mlp"), Err)

    with monkeypatch.context() as mp:
        mp.setattr(shutil, "which", lambda _c: "/usr/bin/tool")
        mp.setattr(
            subprocess,
            "run",
            lambda *_a, **_k: subprocess.CompletedProcess(
                args=[], returncode=1, stdout=b"", stderr=b"emcc err"
            ),
        )
        assert isinstance(_execute_wasm_simd_validation(wasm_gen, "mlp"), Err)

    def _write_bad_magic_wasm(
        cmd: list[str],
        check: bool = False,
        capture_output: bool = True,
    ) -> subprocess.CompletedProcess[bytes]:
        """Write a non-WASM file on `-o` so magic header validation fails.

        Args:
            cmd: Command argument list.
            check: Unused `subprocess.run` flag.
            capture_output: Unused `subprocess.run` flag.

        Returns:
            Exit-0 `CompletedProcess`.
        """
        _ = check, capture_output
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"NOT_WASM_BYTES")
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=b"", stderr=b""
        )

    with monkeypatch.context() as mp:
        mp.setattr(shutil, "which", lambda _c: "/usr/bin/tool")
        mp.setattr(subprocess, "run", _write_bad_magic_wasm)
        assert isinstance(_execute_wasm_simd_validation(wasm_gen, "mlp"), Err)

    def _write_valid_header_fail_node(
        cmd: list[str],
        check: bool = False,
        capture_output: bool = True,
    ) -> subprocess.CompletedProcess[bytes]:
        r"""Write `\x00asm` magic bytes on `-o`, then fail `node` validation.

        Args:
            cmd: Command argument list.
            check: Unused `subprocess.run` flag.
            capture_output: Unused `subprocess.run` flag.

        Returns:
            `CompletedProcess` succeeding for `emcc` and failing for `node`.
        """
        _ = check, capture_output
        if "-o" in cmd:
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"\x00asm\x01\x00\x00\x00")
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=b"", stderr=b""
            )
        return subprocess.CompletedProcess(
            args=cmd, returncode=2, stdout=b"", stderr=b"invalid wasm"
        )

    with monkeypatch.context() as mp:
        mp.setattr(shutil, "which", lambda _c: "/usr/bin/tool")
        mp.setattr(subprocess, "run", _write_valid_header_fail_node)
        assert isinstance(_execute_wasm_simd_validation(wasm_gen, "mlp"), Err)

    class _EmptyGen(WasmCodeGenerator):
        """Generator test double returning a 0-byte string."""

        def generate(self) -> str:
            """Return empty source text.

            Returns:
                Empty string `""`.
            """
            return ""

    with monkeypatch.context() as mp:
        mp.setattr(BackendRegistry, "get", staticmethod(lambda _b: _EmptyGen))
        empty_res = lower_ir_to_backend_artifact(mlp_ir, "pure_python")
        assert isinstance(empty_res, Err)

    gemma_ir = get_cached_verified_ir("gemma4", "flax_nnx")
    assert isinstance(lower_and_verify_backend(gemma_ir, "edge_webgl"), Err)

    perturbed_mlp_ir = VerifiedWorkloadIr(
        workload=mlp_ir.workload,
        dialect=mlp_ir.dialect,
        proven_graph=mlp_ir.proven_graph,
        bound_inputs=mlp_ir.bound_inputs,
        eager_reference_output=mlp_ir.eager_reference_output + 50.0,
        aot_interpreted_output=mlp_ir.aot_interpreted_output,
        canonical_op_histogram=mlp_ir.canonical_op_histogram,
    )
    mismatch_res = lower_and_verify_backend(perturbed_mlp_ir, "pure_python")
    assert isinstance(mismatch_res, Err)
    assert isinstance(mismatch_res.error, BackendExecutionMismatchFault)

    with monkeypatch.context() as mp:
        mp.setattr(
            cb_mod,
            "_execute_wasm_simd_validation",
            lambda _g, _w: Err(
                BackendLoweringFault(
                    model_name="mlp", backend_name="edge_wasm_simd", detail="wasm err"
                )
            ),
        )
        mp.setattr(
            cb_mod,
            "detect_backend_runtime_availability",
            lambda _b: (True, None),
        )
        assert isinstance(lower_and_verify_backend(mlp_ir, "edge_wasm_simd"), Err)

    with monkeypatch.context() as mp:
        mp.setattr(
            cb_mod,
            "_coerce_backend_output_to_jax",
            lambda _r, _s: Err(
                BackendLoweringFault(
                    model_name="mlp", backend_name="pure_python", detail="bad out"
                )
            ),
        )
        assert isinstance(lower_and_verify_backend(mlp_ir, "pure_python"), Err)

    with monkeypatch.context() as mp:
        mp.setattr(
            cb_mod,
            "_marshal_inputs_for_backend",
            lambda _b, _i: (_ for _ in ()).throw(RuntimeError("marshal boom")),
        )
        assert isinstance(lower_and_verify_backend(mlp_ir, "pure_python"), Err)
