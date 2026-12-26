"""Tests for `zero_zoo` packaging metadata, registry lookups, and error algebra."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_compiler.verification import (
    IrSemanticContract,
    build_float_tensor,
)
from ml_switcheroo_ir import (
    CyclicGraphError,
    LogicalGraph,
    LogicalNode,
    ProvenGraph,
    TensorSpec,
)
from ml_switcheroo_types import (
    Device,
    DeviceType,
    DType,
    Err,
    Ok,
    PartitionSpec,
    StateParadigm,
    TreeDef,
)

from tests.backends._harness import (
    get_cached_aligned_bundles,
    get_cached_columnar_elementwise_bundle,
    get_cached_suite,
    get_cached_verified_bundle,
)
from zero_zoo import (
    ALL_DIALECTS,
    ALL_WORKLOADS,
    DialectId,
    UnknownDialectFault,
    UnknownWorkloadFault,
    UpstreamVerificationFault,
    ZeroZooError,
    ZeroZooException,
    ZooDialectWorkload,
    ZooModelSuite,
    ZooWorkloadEntry,
    __all__,
    __version__,
    fold_zero_zoo_error,
    format_zero_zoo_error,
    parse_zoo_seed_u32,
    resolve_dialect_workload,
    resolve_zoo_suite,
    unwrap_or_raise_compiler,
    unwrap_or_raise_ir,
    unwrap_or_raise_zoo,
    validate_zoo_shape,
    verify_golden_seed_training_equivalence,
    verify_zoo_backend,
    verify_zoo_grad,
    verify_zoo_suite_alignment,
    verify_zoo_workload_eager,
    verify_zoo_workload_eager_and_aot,
)
from zero_zoo._backend_aot import (
    _preview_payload,
    lower_and_verify_zoo_backend,
    normalize_graph_for_onnx_opset18,
    prepare_onnx_opset18_bundle,
    synthesize_backend_aot_source,
)
from zero_zoo.mlp import ZeroPyTorchMLP


def test_version_and_packaging_metadata() -> None:
    """Verify `__version__ == '0.2.0'`, Hatch dynamic config, and CI workflow."""
    repo_root = Path(__file__).resolve().parent.parent
    init_text = (repo_root / "src" / "zero_zoo" / "__init__.py").read_text(
        encoding="utf-8"
    )
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")

    assert __version__ == "0.2.0"
    assert "__version__" in __all__
    assert ALL_WORKLOADS == ("mlp", "cnn", "nanogpt", "gemma4", "qwen3")
    assert len(ALL_DIALECTS) == 8
    assert 'dynamic = ["version", "dependencies", "optional-dependencies"]' in (
        pyproject_text
    )
    assert re.findall(r"(?m)^version\s*=", pyproject_text) == []
    patterns = re.findall(r"(?m)^pattern\s*=\s*'([^']+)'$", pyproject_text)
    assert len(patterns) == 1
    assert re.findall(patterns[0], init_text, flags=re.MULTILINE) == [__version__]

    assert (repo_root / "requirements.txt").is_file()
    assert (repo_root / "requirements-dev.txt").is_file()
    assert (repo_root / "requirements-test.txt").is_file()

    ci_text = (repo_root / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    assert "tags: [ 'v*' ]" in ci_text
    assert "dist/*-py3-none-any.whl" in ci_text


def test_error_algebra_fold_format_and_unwrappers() -> None:
    """Verify `ZeroZooError` sum type folding, formatting, and boundary exceptions."""
    err_w: ZeroZooError = UnknownWorkloadFault(workload="bad_arch")
    err_d: ZeroZooError = UnknownDialectFault(dialect="bad_dialect")
    upstream = InvariantViolationFault(
        subsystem="zoo.test",
        invariant="non_empty",
        context="synthetic upstream fault",
    )
    err_u: ZeroZooError = UpstreamVerificationFault(
        workload="mlp",
        dialect_or_backend="zero_torch",
        upstream=upstream,
    )

    assert "bad_arch" in format_zero_zoo_error(err_w)
    assert "bad_dialect" in format_zero_zoo_error(err_d)
    assert "[mlp/zero_torch]" in format_zero_zoo_error(err_u)

    tag = fold_zero_zoo_error(
        err_w,
        on_unknown_workload=lambda f: f"W:{f.workload}",
        on_unknown_dialect=lambda f: f"D:{f.dialect}",
        on_upstream=lambda f: f"U:{f.workload}",
    )
    assert tag == "W:bad_arch"

    assert unwrap_or_raise_zoo(Ok(7)) == 7
    assert (
        unwrap_or_raise_compiler(Ok(9), workload="mlp", dialect_or_backend="zero_jax")
        == 9
    )
    assert (
        unwrap_or_raise_ir(Ok(11), workload="mlp", dialect_or_backend="zero_jax") == 11
    )

    with pytest.raises(ZeroZooException) as exc_zoo:
        unwrap_or_raise_zoo(Err(err_d))
    assert exc_zoo.value.domain_error == err_d

    with pytest.raises(ZeroZooException) as exc_comp:
        unwrap_or_raise_compiler(
            Err(upstream),
            workload="mlp",
            dialect_or_backend="zero_torch",
        )
    assert isinstance(exc_comp.value.domain_error, UpstreamVerificationFault)

    ir_err = CyclicGraphError("n0 -> n1 -> n0")
    with pytest.raises(ZeroZooException) as exc_ir:
        unwrap_or_raise_ir(
            Err(ir_err),
            workload="mlp",
            dialect_or_backend="zero_jax",
        )
    assert isinstance(exc_ir.value.domain_error, UpstreamVerificationFault)


def test_tier0_metadata_and_golden_seed_fault_branches() -> None:
    """Verify Tier-0 smart constructors, suite metadata, and Golden-Seed `Err` paths."""
    assert isinstance(parse_zoo_seed_u32(-1, workload="mlp"), Err)
    assert isinstance(resolve_zoo_suite("mlp", seed=-5), Err)
    assert isinstance(validate_zoo_shape((-1, 2), workload="mlp"), Err)

    mlp_suite = get_cached_suite("mlp")
    assert int(mlp_suite.golden_seed) == 17
    assert tuple(mlp_suite.output_shape) == (4, 2)
    assert mlp_suite.default_dtype is DType.float32
    assert mlp_suite.default_device == Device(device_type=DeviceType.CPU, index=0)
    assert isinstance(mlp_suite.default_partition_spec, PartitionSpec)
    assert type(mlp_suite.archive_treedef) is TreeDef
    assert isinstance(mlp_suite.dialects["zero_torch"].state_paradigm, StateParadigm)

    mlp_bundles = get_cached_aligned_bundles("mlp")
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            seed=-1,
        ),
        Err,
    )
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            steps=0,
        ),
        Err,
    )
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            steps=2,
            learning_rate=0.0,
        ),
        Err,
    )
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            steps=2,
            trajectory_atol=-1.0,
        ),
        Err,
    )
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            steps=2,
            rtol=-1.0,
            atol=-1.0,
        ),
        Err,
    )
    assert isinstance(
        verify_golden_seed_training_equivalence(
            mlp_suite,
            aligned_bundles=mlp_bundles,
            steps=2,
            aot_backends=("nonexistent_backend_xyz",),
        ),
        Err,
    )

    suite_no_td = replace(mlp_suite, archive_treedef=None)
    unaligned_ok = verify_golden_seed_training_equivalence(
        suite_no_td,
        steps=2,
        aot_backends=("pure_python",),
    )
    assert isinstance(unaligned_ok, Ok)
    assert type(unaligned_ok.value.archive_treedef) is TreeDef


def test_registry_resolution_and_verification_fault_branches() -> None:
    """Verify `resolve_*` lookups and structured `Err` branches in `_registry.py`."""
    bad_suite = resolve_zoo_suite("unknown_workload")
    assert isinstance(bad_suite, Err)
    assert isinstance(bad_suite.error, UnknownWorkloadFault)

    mlp_suite = get_cached_suite("mlp")
    ok_entry = resolve_dialect_workload(mlp_suite, "zero_torch")
    assert isinstance(ok_entry, Ok)
    assert ok_entry.value.output_layout is not None

    bad_dialect = resolve_dialect_workload(mlp_suite, "unknown_dialect")
    assert isinstance(bad_dialect, Err)
    assert isinstance(bad_dialect.error, UnknownDialectFault)

    impossible_contract = IrSemanticContract(
        workload="mlp",
        min_node_count=999999,
        expected_output_shape=(99, 99),
    )
    torch_entry = mlp_suite.dialects["zero_torch"]
    assert isinstance(torch_entry, ZooDialectWorkload)

    failing_split_contract = replace(
        torch_entry.contract,
        functionalize_module=lambda _m: Err(
            InvariantViolationFault(
                subsystem="test",
                invariant="split_fail",
                context="forced split failure",
            )
        ),
    )
    split_fail_entry = replace(torch_entry, contract=failing_split_contract)
    assert isinstance(verify_zoo_workload_eager(split_fail_entry), Err)

    bad_contract_entry = replace(torch_entry, semantic_contract=impossible_contract)
    assert isinstance(verify_zoo_workload_eager_and_aot(bad_contract_entry), Err)

    nan_pt = ZeroPyTorchMLP()
    nan_pt.eval()
    f_nan = unwrap_or_raise_compiler(
        torch_entry.contract.functionalize_module(nan_pt),
        workload="mlp",
        dialect_or_backend="zero_torch",
    )
    sample_t = torch_entry.sample_inputs[0]
    zero_step_contract = replace(
        torch_entry.contract,
        functionalize_module=lambda _m: Ok(
            replace(
                f_nan,
                pure_forward=lambda _p, _b, _i: Ok((sample_t, {})),
            )
        ),
    )
    zero_step_entry = replace(torch_entry, contract=zero_step_contract)
    assert isinstance(verify_zoo_workload_eager(zero_step_entry), Err)

    broken_dialects_1: dict[DialectId, ZooWorkloadEntry] = dict(mlp_suite.dialects)
    broken_dialects_1["zero_torch"] = bad_contract_entry
    broken_suite_1 = ZooModelSuite(
        workload="mlp",
        semantic_contract=mlp_suite.semantic_contract,
        canonical_archive=mlp_suite.canonical_archive,
        dialects=broken_dialects_1,
    )
    assert isinstance(verify_zoo_suite_alignment(broken_suite_1), Err)
    assert isinstance(verify_golden_seed_training_equivalence(broken_suite_1), Err)

    alt_suite = unwrap_or_raise_zoo(resolve_zoo_suite("mlp", seed=999))
    drifted_dialects: dict[DialectId, ZooWorkloadEntry] = dict(mlp_suite.dialects)
    drifted_dialects["zero_torch"] = alt_suite.dialects["zero_torch"]
    drifted_suite = ZooModelSuite(
        workload="mlp",
        semantic_contract=mlp_suite.semantic_contract,
        canonical_archive=mlp_suite.canonical_archive,
        dialects=drifted_dialects,
    )
    assert isinstance(verify_zoo_suite_alignment(drifted_suite), Err)

    mlp_bundle = get_cached_verified_bundle("mlp", "flax_nnx")
    assert isinstance(verify_zoo_grad(mlp_bundle, rtol=-1.0, atol=-1.0), Err)
    assert isinstance(verify_zoo_backend(mlp_bundle, "nonexistent_backend_xyz"), Err)


def _build_comprehensive_synthetic_graph() -> LogicalGraph:
    """Build an acyclic `LogicalGraph` covering all AOT & ONNX Opset-18 operators.

    Returns:
        `LogicalGraph` exercising scalar/vector constants, shape & slice edge cases,
        casts, gathers, concatenations, and reductions.
    """
    graph = LogicalGraph(name="synthetic_all_ops")
    graph.inputs = ["inp_x"]
    graph.input_specs["inp_x"] = TensorSpec(shape=(2,), dtype=DType("float32"))
    nodes: list[LogicalNode] = [
        LogicalNode(
            id="inp_x",
            op_type="Input",
            domain="ai.onnx",
            inputs=[],
            outputs=["inp_x"],
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="c_scalar",
            op_type="Constant",
            domain="ai.onnx",
            inputs=[],
            outputs=["c_scalar"],
            attributes={"value": 2.0},
            shape_metadata=(),
        ),
        LogicalNode(
            id="c_vec",
            op_type="Constant",
            domain="ai.onnx",
            inputs=[],
            outputs=["c_vec"],
            attributes={"value": [1.0, 2.0]},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="cos_scalar",
            op_type="ConstantOfShape",
            domain="ai.onnx",
            inputs=[],
            outputs=["cos_scalar"],
            attributes={"value": 0.5},
            shape_metadata=(),
        ),
        LogicalNode(
            id="cos_list",
            op_type="ConstantOfShape",
            domain="ai.onnx",
            inputs=[],
            outputs=["cos_list"],
            attributes={"value": [1.25]},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="cos_nonnum",
            op_type="ConstantOfShape",
            domain="ai.onnx",
            inputs=[],
            outputs=["cos_nonnum"],
            attributes={"value": ["non_numeric"]},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="cos_none",
            op_type="ConstantOfShape",
            domain="ai.onnx",
            inputs=[],
            outputs=["cos_none"],
            attributes={},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_add",
            op_type="Add",
            domain="ai.onnx",
            inputs=["inp_x:0", "c_vec"],
            outputs=["n_add"],
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_neg",
            op_type="Neg",
            domain="ai.onnx",
            inputs=["n_add"],
            outputs=["n_neg"],
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_where",
            op_type="Where",
            domain="ai.onnx",
            inputs=["n_add", "n_neg", "cos_list"],
            outputs=["n_where"],
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_reshape",
            op_type="Reshape",
            domain="ai.onnx",
            inputs=["n_where"],
            outputs=["n_reshape"],
            attributes={"shape": [2, True]},
            shape_metadata=None,
        ),
        LogicalNode(
            id="n_transpose",
            op_type="Transpose",
            domain="ai.onnx",
            inputs=["n_reshape"],
            outputs=["n_transpose"],
            attributes={"perm": [0]},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_bcast",
            op_type="BroadcastTo",
            domain="ai.onnx",
            inputs=["n_transpose"],
            outputs=["n_bcast"],
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_unsq_empty",
            op_type="Unsqueeze",
            domain="ai.onnx",
            inputs=["n_bcast"],
            outputs=["n_unsq_empty"],
            attributes={},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_unsq",
            op_type="Unsqueeze",
            domain="ai.onnx",
            inputs=["n_unsq_empty"],
            outputs=["n_unsq"],
            attributes={"axis": 0},
            shape_metadata=(1, 2),
        ),
        LogicalNode(
            id="n_sq_empty",
            op_type="Squeeze",
            domain="ai.onnx",
            inputs=["n_unsq"],
            outputs=["n_sq_empty"],
            attributes={},
            shape_metadata=(1, 2),
        ),
        LogicalNode(
            id="n_sq",
            op_type="Squeeze",
            domain="ai.onnx",
            inputs=["n_sq_empty"],
            outputs=["n_sq"],
            attributes={"axes": [0]},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_slice_empty",
            op_type="Slice",
            domain="ai.onnx",
            inputs=["n_sq"],
            outputs=["n_slice_empty"],
            attributes={},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_slice_1d",
            op_type="Slice",
            domain="ai.onnx",
            inputs=["n_slice_empty"],
            outputs=["n_slice_1d"],
            attributes={"starts": [0], "ends": [2147483647]},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_slice_2d",
            op_type="Slice",
            domain="ai.onnx",
            inputs=["n_unsq"],
            outputs=["n_slice_2d"],
            attributes={
                "starts": [0, 0],
                "ends": [1, 2],
                "axes": [0, 1],
                "steps": [1, 2],
            },
            shape_metadata=(1, 1),
        ),
        LogicalNode(
            id="n_gather",
            op_type="Gather",
            domain="ai.onnx",
            inputs=["n_slice_1d", "c_vec"],
            outputs=["n_gather"],
            attributes={"axis": 0},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_gather_noax",
            op_type="Gather",
            domain="ai.onnx",
            inputs=["n_slice_1d", "c_vec"],
            outputs=["n_gather_noax"],
            attributes={},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_cast_int",
            op_type="Cast",
            domain="ai.onnx",
            inputs=["n_gather"],
            outputs=["n_cast_int"],
            attributes={"to": 7},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_cast_str",
            op_type="Cast",
            domain="ai.onnx",
            inputs=["n_cast_int"],
            outputs=["n_cast_str"],
            attributes={"dtype": "DType.float32"},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_cast_unk",
            op_type="Cast",
            domain="ai.onnx",
            inputs=["n_cast_str"],
            outputs=["n_cast_unk"],
            attributes={"to": 999},
            shape_metadata=(2,),
        ),
        LogicalNode(
            id="n_concat_noax",
            op_type="Concat",
            domain="ai.onnx",
            inputs=["n_cast_unk", "n_gather_noax"],
            outputs=["n_concat_noax"],
            attributes={},
            shape_metadata=(4,),
        ),
        LogicalNode(
            id="n_concat_ax",
            op_type="Concat",
            domain="ai.onnx",
            inputs=["n_concat_noax", "cos_nonnum", "cos_none"],
            outputs=["n_concat_ax"],
            attributes={"axis": 0},
            shape_metadata=(8,),
        ),
        LogicalNode(
            id="n_red_keep",
            op_type="ReduceSum",
            domain="ai.onnx",
            inputs=["n_concat_ax"],
            outputs=["n_red_keep"],
            attributes={"axes": [0], "keepdims": 1},
            shape_metadata=(1,),
        ),
        LogicalNode(
            id="n_red_drop",
            op_type="ReduceMean",
            domain="ai.onnx",
            inputs=["n_slice_2d"],
            outputs=["n_red_drop"],
            attributes={"axes": [0], "keepdims": 0},
            shape_metadata=(1,),
        ),
        LogicalNode(
            id="n_out",
            op_type="Add",
            domain="ai.onnx",
            inputs=["n_red_keep", "n_red_drop"],
            outputs=["n_out"],
            shape_metadata=(1,),
        ),
    ]
    for item in nodes:
        graph.nodes[item.id] = item
    graph.outputs = ["n_out:0"]
    return graph


def test_backend_aot_synthesis_onnx_normalization_and_faults() -> None:
    """Verify AOT synthesis specs, ONNX Opset-18 normalization, and fault branches."""
    assert _preview_payload(b"\x01\x02").startswith("bytes[2]:0102")
    assert _preview_payload("abcd") == "abcd"

    synth_graph = _build_comprehensive_synthetic_graph()
    synthesized_backends: tuple[str, ...] = (
        "numpy",
        "numba",
        "jax",
        "edge_stablehlo",
        "mlx",
        "pytorch",
        "tensorflow",
        "dask",
        "awkward",
    )
    for backend in synthesized_backends:
        src_res = synthesize_backend_aot_source(synth_graph, backend, ("inp_x",))
        assert isinstance(src_res, Ok)
        assert "def _kernel(inp_x):" in src_res.value
        assert "def aot_entry(*args):" in src_res.value

    onnx_norm_res = normalize_graph_for_onnx_opset18(synth_graph)
    assert isinstance(onnx_norm_res, Ok)
    assert onnx_norm_res.value.nodes["n_bcast"].op_type == "Expand"
    assert len(onnx_norm_res.value.nodes["n_slice_1d"].inputs) == 5

    math_graph = LogicalGraph(name="rsqrt_square")
    math_graph.inputs = ["x"]
    math_graph.nodes["n_rsqrt"] = LogicalNode(
        id="n_rsqrt",
        op_type="Rsqrt",
        domain="ai.onnx",
        inputs=["x"],
        outputs=["n_rsqrt"],
        shape_metadata=(2,),
    )
    math_graph.nodes["n_sq"] = LogicalNode(
        id="n_sq",
        op_type="Square",
        domain="ai.onnx",
        inputs=["n_rsqrt"],
        outputs=["n_sq"],
        shape_metadata=(2,),
    )
    math_graph.outputs = ["n_sq"]
    assert isinstance(synthesize_backend_aot_source(math_graph, "numpy", ("x",)), Ok)
    math_onnx = normalize_graph_for_onnx_opset18(math_graph)
    assert isinstance(math_onnx, Ok)
    assert math_onnx.value.nodes["n_rsqrt"].op_type == "Div"
    assert math_onnx.value.nodes["n_sq"].op_type == "Mul"

    assert isinstance(
        synthesize_backend_aot_source(math_graph, "unregistered_spec", ("x",)),
        Err,
    )

    cyc_graph = LogicalGraph(name="cyclic_test")
    cyc_graph.nodes["a"] = LogicalNode(
        id="a",
        op_type="Add",
        domain="ai.onnx",
        inputs=["b", "b"],
        outputs=["a"],
    )
    cyc_graph.nodes["b"] = LogicalNode(
        id="b",
        op_type="Add",
        domain="ai.onnx",
        inputs=["a", "a"],
        outputs=["b"],
    )
    cyc_graph.outputs = ["a"]
    assert isinstance(synthesize_backend_aot_source(cyc_graph, "numpy", ()), Err)
    assert isinstance(normalize_graph_for_onnx_opset18(cyc_graph), Err)

    col_bundle = get_cached_columnar_elementwise_bundle()
    cyc_bundle = replace(col_bundle, proven_graph=ProvenGraph.mint(cyc_graph))
    assert isinstance(lower_and_verify_zoo_backend(cyc_bundle, "edge_onnx"), Err)
    assert isinstance(lower_and_verify_zoo_backend(cyc_bundle, "numpy"), Err)

    ungr_graph = LogicalGraph(name="ungrounded_test")
    ungr_graph.nodes["u"] = LogicalNode(
        id="u",
        op_type="MysteryHallucinatedOp",
        domain="ai.onnx",
        inputs=[],
        outputs=["u"],
        shape_metadata=(4,),
    )
    ungr_graph.outputs = ["u"]
    ungr_bundle = replace(col_bundle, proven_graph=ProvenGraph.mint(ungr_graph))
    assert isinstance(prepare_onnx_opset18_bundle(ungr_bundle), Err)
    assert isinstance(lower_and_verify_zoo_backend(ungr_bundle, "numpy"), Err)

    brace_graph = LogicalGraph(name="brace_test")
    brace_graph.nodes["c"] = LogicalNode(
        id="c",
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=["c"],
        attributes={"value": "unbalanced_{"},
        shape_metadata=(1,),
    )
    brace_graph.outputs = ["c"]
    brace_bundle = replace(col_bundle, proven_graph=ProvenGraph.mint(brace_graph))
    assert isinstance(
        lower_and_verify_zoo_backend(brace_bundle, "edge_stablehlo"),
        Err,
    )

    unused_in_graph = col_bundle.proven_graph.thaw()
    unused_in_graph.inputs = [*unused_in_graph.inputs, "unused_extra"]
    unbound_bundle = replace(
        col_bundle,
        proven_graph=ProvenGraph.mint(unused_in_graph),
    )
    assert isinstance(prepare_onnx_opset18_bundle(unbound_bundle), Ok)
    assert isinstance(lower_and_verify_zoo_backend(unbound_bundle, "numpy"), Ok)
    assert isinstance(lower_and_verify_zoo_backend(col_bundle, "pure_python"), Ok)
    assert isinstance(lower_and_verify_zoo_backend(col_bundle, "edge_onnx"), Ok)
    assert isinstance(lower_and_verify_zoo_backend(col_bundle, "edge_stablehlo"), Ok)

    bad_shape_inputs: dict[str, SwitcherooTensor] = {
        "param_0": build_float_tensor([1.0, 2.0, 3.0], (3,)),
        "param_1": col_bundle.bound_inputs["param_1"],
        "input_0": col_bundle.bound_inputs["input_0"],
    }
    bad_shape_bundle = replace(col_bundle, bound_inputs=bad_shape_inputs)
    assert isinstance(lower_and_verify_zoo_backend(bad_shape_bundle, "numpy"), Err)

    wrong_ref = replace(
        col_bundle,
        eager_reference_output=build_float_tensor([99.0, 99.0, 99.0, 99.0], (4,)),
    )
    assert isinstance(lower_and_verify_zoo_backend(wrong_ref, "numpy"), Err)
