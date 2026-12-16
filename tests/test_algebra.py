"""Tests for the internal Haskell-inspired algebraic spine (`zero_zoo._algebra`)."""

from __future__ import annotations

import sys

import pytest
import zero_jax.numpy as jnp
import zero_mlx as zmx
import zero_tensorflow as ztf
import zero_torch
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.transforms.autodiff_rules.common import (
    UnconnectedGradients,
)
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import LogicalGraph, LogicalNode, TensorSpec
from ml_switcheroo_ir.typeclasses import Err, Invalid, NonEmpty, Ok, Valid
from zero_chex.types import ZeroArray
from zero_keras.tensors import KerasTensor
from zero_pax.types import Tensor as PaxTensor

from zero_zoo._algebra import (
    COMPILER_BACKENDS,
    EQUIVALENCE_VERDICT_MONOID,
    EXECUTION_MODES,
    FRONTEND_DIALECTS,
    FRONTEND_SHELLS,
    PARAM_DICT_DEFAULT_EQ,
    VALID_BACKENDS,
    WORKLOAD_NAMES,
    ZERO_ZOO_ERROR_EQ,
    ZERO_ZOO_ERROR_PRETTY,
    ZOO_ARRAY_DEFAULT_EQ,
    ZOO_ARRAY_PRETTY,
    BackendExecutionMismatchFault,
    BackendLoweringFault,
    DialectBridgeFault,
    DimensionalityLimitFault,
    EagerIrBypassFault,
    EmptyPayloadFault,
    EquivalenceVerdict,
    InvalidBatchSizeFault,
    IrGroundingFault,
    IrSchemaValidationFault,
    IrSemanticSanityFault,
    IrTraceCaptureFault,
    NegativeDimensionFault,
    NonFiniteMaskMismatchFault,
    NonFiniteReferenceLogFault,
    NonPositiveStepCountFault,
    NumericalToleranceFault,
    RestoredLeafConversionFault,
    ShapeMismatchFault,
    SpatialLayout,
    StateParadigm,
    UninitializedLayerFault,
    UnsupportedBackendFault,
    ZeroZooDomainError,
    bridge_jax_to_torch_result,
    bridge_torch_to_jax_result,
    check_jax_arrays_equivalent_result,
    concrete_jax_shape,
    convert_compiler_tensor_to_jax_result,
    convert_zoo_tensor_to_jax_result,
    decode_param_archive_bytes,
    encode_param_archive_bytes,
    ensure_ecosystem_vjp_harmony,
    format_zero_zoo_error,
    lift_zoo_tensor_to_compiler_result,
    list_registered_dialect_descriptors,
    param_dict_to_frozen_archive,
    parse_backend_name,
    parse_compiler_backend_name,
    parse_execution_mode,
    parse_frontend_dialect_id,
    parse_frontend_shell_name,
    parse_workload_name,
    permute_hwio_to_ohwi,
    permute_hwio_to_oihw,
    permute_nchw_to_nhwc,
    permute_nhwc_flatten_fc_to_nchw,
    permute_nhwc_to_nchw,
    raise_on_zoo_err,
    raise_on_zoo_validation,
    require_initialized,
    resolve_dialect_descriptor,
    resolve_frontend_dialect_contract,
    to_zoo_exception,
    validate_batch_size,
    validate_data_gen_request,
    validate_non_empty_payload,
    validate_positive_steps,
    validate_random_seed,
    validate_tensor_shape,
    validate_tolerance,
    verify_all_checks,
    verify_any_check,
    verify_archive_bytes_match,
)
from zero_zoo._algebra._preload import (
    _cast_vjp_rule,
    _concatenate_vjp_rule,
    _constant_of_shape_vjp_rule,
    _conv_general_dilated_vjp_rule,
    _conv_spec_to_perm,
    _extract_node_or_input_shape,
    _invert_perm,
    _permute_vjp_rule,
)
from zero_zoo._algebra.dialects import _map_compiler_bridge_result
from zero_zoo._types import as_jax, to_compiler_tensor


def test_domain_errors_catamorphism_and_projections() -> None:
    """Verify all 13 `ZeroZooDomainError` variants, catamorphism, `Eq`, and `Pretty`."""
    all_errors: tuple[ZeroZooDomainError, ...] = (
        UnsupportedBackendFault(backend="bad", allowed=VALID_BACKENDS),
        NegativeDimensionFault(shape=(-1, 2), invalid_dim=-1),
        DimensionalityLimitFault(rank=11, max_rank=10),
        InvalidBatchSizeFault(batch_size=-3),
        NonPositiveStepCountFault(steps=0),
        RestoredLeafConversionFault(detail="<class 'str'>"),
        EmptyPayloadFault(payload_size=0, log_count=1),
        NonFiniteReferenceLogFault(key="logits"),
        ShapeMismatchFault(lhs_shape=(2, 2), rhs_shape=(2, 3)),
        NonFiniteMaskMismatchFault(kind="nan"),
        NumericalToleranceFault(rtol=1e-4, atol=1e-4),
        UninitializedLayerFault(component="fc.weight"),
        DialectBridgeFault(
            source_dialect="zero_torch",
            target_dialect="zero_jax",
            detail="layout mismatch",
        ),
        EagerIrBypassFault(
            model_name="mlp",
            dialect_name="zero_jax",
            recorded_ir_steps=0,
        ),
        IrTraceCaptureFault(
            model_name="mlp",
            dialect_name="zero_jax",
            detail="trace failed",
        ),
        IrSchemaValidationFault(
            model_name="mlp",
            dialect_name="zero_jax",
            diagnostics=("cycle",),
        ),
        IrGroundingFault(
            model_name="mlp",
            dialect_name="zero_jax",
            hallucination_score=0.5,
            diagnostics=("ungrounded",),
        ),
        IrSemanticSanityFault(
            model_name="mlp",
            dialect_name="zero_jax",
            invariant="arity",
            detail="arity < min",
        ),
        BackendLoweringFault(
            model_name="mlp",
            backend_name="cuda",
            detail="unsupported op",
        ),
        BackendExecutionMismatchFault(
            model_name="mlp",
            backend_name="numpy",
            max_abs_diff=0.25,
            rtol=1e-4,
            atol=1e-4,
        ),
    )

    runtime_error_types = (
        UninitializedLayerFault,
        DialectBridgeFault,
        EagerIrBypassFault,
        IrTraceCaptureFault,
        BackendLoweringFault,
    )
    for idx, err in enumerate(all_errors):
        formatted = format_zero_zoo_error(err)
        assert len(formatted) > 0
        assert ZERO_ZOO_ERROR_PRETTY.render(err) == formatted
        assert ZERO_ZOO_ERROR_EQ.eq(err, err) is True
        other = all_errors[(idx + 1) % len(all_errors)]
        assert ZERO_ZOO_ERROR_EQ.neq(err, other) is True
        exc = to_zoo_exception(err)
        if isinstance(err, RestoredLeafConversionFault):
            assert isinstance(exc, TypeError)
        elif isinstance(err, runtime_error_types):
            assert isinstance(exc, RuntimeError)
        else:
            assert isinstance(exc, ValueError)

    assert raise_on_zoo_err(Ok(42)) == 42
    with pytest.raises(RuntimeError, match="fc.weight"):
        raise_on_zoo_err(Err(UninitializedLayerFault(component="fc.weight")))

    assert raise_on_zoo_validation(Valid("ok")) == "ok"
    invalid_bundle: Invalid[NonEmpty[ZeroZooDomainError]] = Invalid(
        NonEmpty(head=InvalidBatchSizeFault(batch_size=-1), tail=())
    )
    with pytest.raises(ValueError, match="batch_size cannot be negative."):
        raise_on_zoo_validation(invalid_bundle)


def test_smart_constructors_and_applicative_validation() -> None:
    """Verify `NewType` smart constructors and error-accumulating `Validation`."""
    assert parse_backend_name("zero_jax") == Ok("zero_jax")
    assert parse_backend_name("unknown").is_err()

    for shell in FRONTEND_SHELLS:
        assert parse_frontend_shell_name(shell) == Ok(shell)
    assert parse_frontend_shell_name("pytorch") == Ok("zero_torch")
    assert parse_frontend_shell_name("unknown_shell").is_err()

    for dialect in FRONTEND_DIALECTS:
        assert parse_frontend_dialect_id(dialect) == Ok(dialect)
        desc = resolve_dialect_descriptor(dialect)
        assert len(desc.dialect_name) > 0
        contract = resolve_frontend_dialect_contract(dialect)
        assert len(contract.dialect_name) > 0
    assert parse_frontend_dialect_id("unknown_dialect").is_err()

    for mode in EXECUTION_MODES:
        assert parse_execution_mode(mode) == Ok(mode)
    assert parse_execution_mode("invalid_mode").is_err()

    for workload in WORKLOAD_NAMES:
        assert parse_workload_name(workload) == Ok(workload)
    assert parse_workload_name("invalid_workload").is_err()

    for target in COMPILER_BACKENDS:
        assert parse_compiler_backend_name(target) == Ok(target)
    assert parse_compiler_backend_name("edge_wgsl") == Ok("webgpu")
    assert parse_compiler_backend_name("unknown_target").is_err()

    assert validate_tensor_shape((2, 3)).is_ok()
    assert validate_tensor_shape((-1, 3)).is_err()
    assert validate_tensor_shape((1,) * 11).is_err()

    assert validate_positive_steps(5).is_ok()
    assert validate_positive_steps(0).is_err()

    assert validate_batch_size(0).is_ok()
    assert validate_batch_size(-2).is_err()

    assert validate_tolerance(0.0).is_ok()
    assert validate_tolerance(-1e-5).is_err()

    assert int(validate_random_seed(123)) == 123

    assert validate_non_empty_payload(b"wasm", 2).is_ok()
    assert validate_non_empty_payload(b"", 2).is_err()
    assert validate_non_empty_payload(b"wasm", 0).is_err()

    assert require_initialized(99, "param") == Ok(99)
    assert require_initialized(None, "param") == Err(
        UninitializedLayerFault(component="param")
    )

    valid_req = validate_data_gen_request((2, 4), 7, "zero_mlx")
    assert isinstance(valid_req, Valid)
    assert valid_req.value.backend == "zero_mlx"
    assert int(valid_req.value.seed) == 7

    multi_invalid = validate_data_gen_request((-2, 4), 7, "invalid_backend")
    assert isinstance(multi_invalid, Invalid)
    assert len(multi_invalid.errors) == 2


def test_typeclass_witnesses_monoids_and_archive_codecs() -> None:
    """Verify `Eq`, `Pretty`, `Monoid`, and `FrozenTensorArchive` codec laws."""
    v_a = EquivalenceVerdict(matched=True, checked_shape=(2, 2), rtol=1e-4, atol=1e-4)
    v_b = EquivalenceVerdict(matched=False, checked_shape=(3,), rtol=1e-3, atol=1e-3)
    id_v = EQUIVALENCE_VERDICT_MONOID.empty()

    left_id = EQUIVALENCE_VERDICT_MONOID.combine(id_v, v_a)
    right_id = EQUIVALENCE_VERDICT_MONOID.combine(v_a, id_v)
    combined = EQUIVALENCE_VERDICT_MONOID.combine(v_a, v_b)
    assert left_id == v_a
    assert right_id == v_a
    assert combined.matched is False
    assert combined.checked_shape == (3,)
    assert combined.rtol == 1e-3

    assert verify_all_checks([True, True]) is True
    assert verify_all_checks([True, False]) is False
    assert verify_any_check([False, True]) is True
    assert verify_any_check([False, False]) is False

    arr_1 = as_jax(jnp.asarray([1.0, 2.0]))
    arr_2 = as_jax(jnp.asarray([1.0, 2.0 + 1e-6]))
    arr_3 = as_jax(jnp.asarray([1.0, 9.0]))

    assert ZOO_ARRAY_DEFAULT_EQ.eq(arr_1, arr_2) is True
    assert ZOO_ARRAY_DEFAULT_EQ.eq(arr_1, arr_3) is False
    assert "shape=(2,)" in ZOO_ARRAY_PRETTY.render(arr_1)

    assert check_jax_arrays_equivalent_result(arr_1, arr_2, rtol=-1.0).is_err()
    assert check_jax_arrays_equivalent_result(arr_1, arr_2, atol=-1.0).is_err()
    assert check_jax_arrays_equivalent_result(
        arr_1,
        as_jax(jnp.asarray([1.0, 2.0, 3.0])),
    ).is_err()
    assert check_jax_arrays_equivalent_result(
        arr_1,
        as_jax(jnp.asarray([1.0, float("nan")])),
    ).is_err()
    assert check_jax_arrays_equivalent_result(
        arr_1,
        as_jax(jnp.asarray([1.0, float("inf")])),
    ).is_err()
    assert check_jax_arrays_equivalent_result(
        arr_1,
        as_jax(jnp.asarray([1.0, float("-inf")])),
    ).is_err()
    all_non_finite = as_jax(jnp.asarray([float("nan"), float("inf")]))
    assert check_jax_arrays_equivalent_result(all_non_finite, all_non_finite).is_ok()
    assert concrete_jax_shape(arr_1) == (2,)

    params_a = {"w": arr_1, "b": arr_2}
    params_b = {"w": arr_2, "b": arr_1}
    params_c = {"w": arr_1}
    params_d = {"w": arr_3, "b": arr_2}
    assert PARAM_DICT_DEFAULT_EQ.eq(params_a, params_b) is True
    assert PARAM_DICT_DEFAULT_EQ.eq(params_a, params_c) is False
    assert PARAM_DICT_DEFAULT_EQ.eq(params_a, params_d) is False

    archive = param_dict_to_frozen_archive(params_a)
    wire = encode_param_archive_bytes(params_a)
    decoded = decode_param_archive_bytes(wire)
    assert decoded.is_ok()
    assert verify_archive_bytes_match(archive, wire) is True
    assert verify_archive_bytes_match(archive, b"corrupt-json-payload") is False


def test_dialect_registry_and_tensor_bridges() -> None:
    """Verify all 11 `FrontendDialectContract` descriptors and `CheckedIso` bridges."""
    descriptors = list_registered_dialect_descriptors()
    assert len(descriptors) == 11
    by_name = {d.dialect_name: d for d in descriptors}
    assert by_name["zero_torch"].spatial_layout is SpatialLayout.NCHW
    assert by_name["zero_torch"].state_paradigm is StateParadigm.STATEFUL_OOP
    assert by_name["zero_jax"].spatial_layout is SpatialLayout.NHWC
    assert by_name["zero_jax"].state_paradigm is StateParadigm.PURE_PYTREE
    assert by_name["zero_flax"].state_paradigm is StateParadigm.TREE_MODULE

    jax_arr = as_jax(jnp.ones((2, 2)))
    sw_tensor = to_compiler_tensor(jax_arr)
    assert lift_zoo_tensor_to_compiler_result(sw_tensor).is_ok()
    assert lift_zoo_tensor_to_compiler_result(jax_arr).is_ok()
    assert lift_zoo_tensor_to_compiler_result(zero_torch.ones((2, 2))).is_ok()
    assert lift_zoo_tensor_to_compiler_result(ztf.ones((2, 2))).is_ok()
    assert lift_zoo_tensor_to_compiler_result(zmx.ones((2, 2))).is_ok()
    assert lift_zoo_tensor_to_compiler_result(
        PaxTensor([1.0, 1.0, 1.0, 1.0], (2, 2))
    ).is_ok()
    assert lift_zoo_tensor_to_compiler_result(
        ZeroArray([[1.0, 1.0], [1.0, 1.0]])
    ).is_ok()

    dynamic_kt = KerasTensor(shape=(None, 4), data=None)
    dyn_res = convert_zoo_tensor_to_jax_result(dynamic_kt)
    assert isinstance(dyn_res, Ok)
    assert dyn_res.value.shape == (1, 4)

    assert convert_compiler_tensor_to_jax_result(sw_tensor).is_ok()
    assert convert_zoo_tensor_to_jax_result(jax_arr).is_ok()

    torch_4d = zero_torch.ones((1, 2, 3, 4))
    to_jax_layout = bridge_torch_to_jax_result(torch_4d, adapt_spatial_layout=True)
    assert isinstance(to_jax_layout, Ok)
    assert to_jax_layout.value.shape == (1, 3, 4, 2)

    back_to_torch = bridge_jax_to_torch_result(
        to_jax_layout.value,
        adapt_spatial_layout=True,
    )
    assert isinstance(back_to_torch, Ok)
    assert back_to_torch.value.shape == (1, 2, 3, 4)

    fault_res: Result_Err = _map_compiler_bridge_result(
        Err(
            InvariantViolationFault(
                subsystem="test",
                invariant="sample",
                context="bridge error",
            )
        ),
        source_dialect="src",
        target_dialect="dst",
    )
    assert fault_res.is_err()

    nhwc_x = as_jax(jnp.ones((1, 4, 4, 2)))
    nchw_x = permute_nhwc_to_nchw(nhwc_x)
    assert nchw_x.shape == (1, 2, 4, 4)
    assert permute_nchw_to_nhwc(nchw_x).shape == (1, 4, 4, 2)
    hwio_k = as_jax(jnp.ones((3, 3, 2, 5)))
    assert permute_hwio_to_oihw(hwio_k).shape == (5, 2, 3, 3)
    assert permute_hwio_to_ohwi(hwio_k).shape == (5, 3, 3, 2)
    fc_nhwc = as_jax(jnp.ones((32, 3)))
    assert permute_nhwc_flatten_fc_to_nchw(fc_nhwc, 4, 4, 2).shape == (3, 32)


def test_preload_vjp_harmony_and_helpers() -> None:
    """Verify `_preload` VJP rules, layout helpers, and module import harmony."""
    saved_zmx = sys.modules.pop("zero_mlx")
    try:
        assert ensure_ecosystem_vjp_harmony() is True
    finally:
        sys.modules["zero_mlx"] = saved_zmx
    assert ensure_ecosystem_vjp_harmony() is True

    g = LogicalGraph(name="preload_test")
    g.nodes["n_concrete"] = LogicalNode(
        id="n_concrete",
        op_type="Identity",
        domain="ai.onnx",
        inputs=[],
        outputs=["n_concrete"],
        shape_metadata=(2, 3),
    )
    g.nodes["n_sym"] = LogicalNode(
        id="n_sym",
        op_type="Identity",
        domain="ai.onnx",
        inputs=[],
        outputs=["n_sym"],
        shape_metadata=("B",),
    )
    g.input_specs["n_sym"] = TensorSpec(shape=(2, 3), dtype=IRDType("float32"))
    g.input_specs["x_nhwc"] = TensorSpec(shape=(2, 4, 4, 3), dtype=IRDType("float32"))
    g.input_specs["w_hwio"] = TensorSpec(shape=(3, 3, 3, 2), dtype=IRDType("float32"))
    assert _extract_node_or_input_shape(g, "n_concrete:0") == (2, 3)
    assert _extract_node_or_input_shape(g, "n_sym") == (2, 3)
    assert _extract_node_or_input_shape(g, "unknown_ref") == ()

    assert _conv_spec_to_perm("NHWC", "NCHW") == [0, 3, 1, 2]
    assert _conv_spec_to_perm("XXXX", "NCHW") == [0, 1, 2, 3]
    assert _conv_spec_to_perm([0, 3, 1, 2], "NCHW") == [0, 3, 1, 2]
    assert _conv_spec_to_perm(["x", 1, 2, 3], "NCHW") == [0, 1, 2, 3]
    assert _conv_spec_to_perm(99, "NCHW") == [0, 1, 2, 3]
    assert _invert_perm([0, 5, 1]) == [0, 2, 0]

    conv_nhwc = LogicalNode(
        id="conv_nhwc",
        op_type="ConvGeneralDilated",
        domain="ml.switcheroo.custom",
        inputs=["x_nhwc", "w_hwio"],
        outputs=["conv_nhwc"],
        attributes={
            "dimension_numbers": ["NHWC", "HWIO", "NHWC"],
            "padding": [[1, 1], [1, 1]],
        },
    )
    gx_1, gw_1 = _conv_general_dilated_vjp_rule(g, conv_nhwc, "dy_1")
    assert gx_1 in g.nodes and gw_1 in g.nodes

    conv_bad_pad = LogicalNode(
        id="conv_bad_pad",
        op_type="ConvGeneralDilated",
        domain="ml.switcheroo.custom",
        inputs=["missing_x", "missing_w"],
        outputs=["conv_bad_pad"],
        attributes={
            "config": {"dimension_numbers": ["NCHW", "OIHW", "NCHW"]},
            "padding": [["x"], ["y"]],
        },
    )
    gx_2, gw_2 = _conv_general_dilated_vjp_rule(g, conv_bad_pad, "dy_2")
    assert gx_2 in g.nodes and gw_2 in g.nodes

    conv_valid = LogicalNode(
        id="conv_valid",
        op_type="ConvGeneralDilated",
        domain="ml.switcheroo.custom",
        inputs=["missing_x", "missing_w"],
        outputs=["conv_valid"],
        attributes={"padding": "VALID"},
    )
    gx_3, gw_3 = _conv_general_dilated_vjp_rule(g, conv_valid, "dy_3")
    assert gx_3 in g.nodes and gw_3 in g.nodes

    conv_same = LogicalNode(
        id="conv_same",
        op_type="ConvGeneralDilated",
        domain="ml.switcheroo.custom",
        inputs=["missing_x", "missing_w"],
        outputs=["conv_same"],
        attributes={},
    )
    gx_4, gw_4 = _conv_general_dilated_vjp_rule(g, conv_same, "dy_4")
    assert gx_4 in g.nodes and gw_4 in g.nodes

    p_valid = LogicalNode(
        id="p_1",
        op_type="Permute",
        domain="ai.onnx",
        inputs=["n_concrete"],
        outputs=["p_1"],
        attributes={"dims": [1, 0]},
    )
    p_bad = LogicalNode(
        id="p_2",
        op_type="Permute",
        domain="ai.onnx",
        inputs=["n_concrete"],
        outputs=["p_2"],
        attributes={"dims": ["bad"]},
    )
    p_empty = LogicalNode(
        id="p_3",
        op_type="Permute",
        domain="ai.onnx",
        inputs=["n_concrete"],
        outputs=["p_3"],
        attributes={},
    )
    assert len(_permute_vjp_rule(g, p_valid, "dy")) == 1
    assert len(_permute_vjp_rule(g, p_bad, "dy")) == 1
    assert len(_permute_vjp_rule(g, p_empty, "dy")) == 1
    assert _cast_vjp_rule(g, p_empty, "dy") == ("dy",)

    g.nodes["cat_neg"] = LogicalNode(
        id="cat_neg",
        op_type="Concat",
        domain="ai.onnx",
        inputs=["n_concrete", "n_concrete"],
        outputs=["cat_neg"],
        shape_metadata=(2, 6),
        attributes={"axis": -1},
    )
    assert len(_concatenate_vjp_rule(g, g.nodes["cat_neg"], "dy")) == 2

    cat_unknown = LogicalNode(
        id="cat_unknown",
        op_type="Concat",
        domain="ai.onnx",
        inputs=["unknown_in"],
        outputs=["cat_unknown"],
        attributes={"axis": "bad"},
    )
    assert len(_concatenate_vjp_rule(g, cat_unknown, "dy")) == 1

    cat_empty = LogicalNode(
        id="cat_empty",
        op_type="Concat",
        domain="ai.onnx",
        inputs=[],
        outputs=["cat_empty"],
        attributes={},
    )
    assert _concatenate_vjp_rule(g, cat_empty, "dy") == ()
    assert _constant_of_shape_vjp_rule(g, p_valid, "dy") == (UnconnectedGradients.NONE,)


Result_Err = Err[ZeroZooDomainError] | Ok[int]
