"""Tests for top-level `zero_zoo` exports, Golden Seed, and Headless CI utilities."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import zero_jax.numpy as jnp
import zero_tensorflow as ztf
from ml_switcheroo_ir.typeclasses import Err, Ok
from zero_flax import nnx
from zero_flax.core import freeze
from zero_keras.tensors import KerasTensor
from zero_keras.tensors import Variable as KerasVariable
from zero_pax.praxis.layers import Linear as PaxLinear
from zero_torch import nn as torch_nn

from tests.backends._harness import get_cached_verified_ir
from zero_zoo import (
    EDGE_BACKENDS,
    __all__,
    __version__,
    compile_and_validate_edge_payload_result,
    get_flax_cnn,
    get_flax_nanogpt,
    get_keras_cnn,
    get_keras_nanogpt,
    get_pytorch_cnn,
    get_pytorch_nanogpt,
    run_golden_seed_test,
    validate_in_browser,
)
from zero_zoo._types import (
    EagerExecutionScope,
    JaxArray,
    TfTensor,
    as_jax,
    assign_keras_var,
    extract_linen_leaf,
    scalar_float,
    to_compiler_tensor,
)
from zero_zoo.compiler_bridge import VerifiedWorkloadIr
from zero_zoo.golden_seed import (
    _align_canonical_mlp_leaves_if_matching,
    _extract_tree_leaves_with_paths,
    _functionalize_jax_pair,
    _rebuild_tensor_tree,
)
from zero_zoo.headless_ci import _validate_edge_artifact_signature
from zero_zoo.matrix_runner import check_equivalence
from zero_zoo.mlp import (
    ZeroFlaxLinenMLP,
    ZeroFlaxNNXMLP,
    get_native_pytorch_mlp,
    get_zero_flax_linen_mlp,
    get_zero_flax_nnx_mlp,
    get_zero_jax_mlp,
    get_zero_keras_mlp,
    get_zero_mlx_mlp,
    get_zero_pax_mlp,
    get_zero_pytorch_mlp,
    get_zero_tensorflow_mlp,
)


def test_cnn_exports() -> None:
    """Test top-level CNN model getters."""
    assert get_pytorch_cnn() is not None
    assert get_flax_cnn() is not None
    assert get_keras_cnn() is not None


def test_version_and_packaging_metadata() -> None:
    """Test `__version__`, dynamic Hatch metadata, requirements, and CI release."""
    repo_root = Path(__file__).resolve().parent.parent
    init_text = (repo_root / "src" / "zero_zoo" / "__init__.py").read_text(
        encoding="utf-8"
    )
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")

    assert __version__.count(".") == 2
    assert "__version__" in __all__
    assert 'dynamic = ["version", "dependencies", "optional-dependencies"]' in (
        pyproject_text
    )
    assert re.findall(r"(?m)^version\s*=", pyproject_text) == []
    assert 'path = "src/zero_zoo/__init__.py"' in pyproject_text

    patterns = re.findall(r"(?m)^pattern\s*=\s*'([^']+)'$", pyproject_text)
    assert len(patterns) == 1
    assert re.findall(patterns[0], init_text, flags=re.MULTILINE) == [__version__]

    assert (repo_root / "requirements.txt").is_file()
    assert (repo_root / "requirements-dev.txt").is_file()
    assert (repo_root / "requirements-test.txt").is_file()
    assert 'dev = ["requirements-dev.txt", "requirements-test.txt"]' in pyproject_text

    workflows = sorted(
        p.name for p in (repo_root / ".github" / "workflows").glob("*.yml")
    )
    assert workflows == ["ci.yml"]
    ci_text = (repo_root / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    assert "tags: [ 'v*' ]" in ci_text
    assert "startsWith(github.ref, 'refs/tags/v')" in ci_text
    assert "dist/*-py3-none-any.whl" in ci_text


def test_nanogpt_exports() -> None:
    """Test top-level NanoGPT model getters."""
    assert get_pytorch_nanogpt() is not None
    assert get_flax_nanogpt() is not None
    assert get_keras_nanogpt() is not None


def test_golden_seed() -> None:
    """Test deterministic multi-step Golden Seed execution across model types."""
    with pytest.raises(ValueError, match="steps must be positive."):
        run_golden_seed_test(get_native_pytorch_mlp, steps=0, seed=42)

    res_pt_a = run_golden_seed_test(get_native_pytorch_mlp, steps=3, seed=42)
    res_pt_b = run_golden_seed_test(get_native_pytorch_mlp, steps=3, seed=42)
    res_jax = run_golden_seed_test(get_zero_jax_mlp, steps=3, seed=42)
    res_tf = run_golden_seed_test(get_zero_tensorflow_mlp, steps=3, seed=42)

    assert res_pt_a["loss"].shape == (3,)
    assert res_pt_a["weights"].shape == (2,)
    assert check_equivalence(res_pt_a["loss"], res_pt_b["loss"])
    assert check_equivalence(res_pt_a["weights"], res_pt_b["weights"])
    assert res_jax["loss"].shape == (3,)
    assert res_tf["loss"].shape == (3,)

    first_loss = scalar_float(res_pt_a["loss"][0])
    last_loss = scalar_float(res_pt_a["loss"][2])
    assert last_loss < first_loss

    res_nnx_cls = run_golden_seed_test(get_zero_flax_nnx_mlp, steps=3, seed=42)
    res_nnx_inst = run_golden_seed_test(
        lambda: ZeroFlaxNNXMLP(rngs=nnx.Rngs(42)),
        steps=3,
        seed=42,
    )
    res_linen_adapter = run_golden_seed_test(get_zero_flax_linen_mlp, steps=3, seed=42)
    res_linen_raw = run_golden_seed_test(
        lambda: ZeroFlaxLinenMLP(use_running_average=True),
        steps=3,
        seed=42,
    )
    res_pax = run_golden_seed_test(get_zero_pax_mlp, steps=3, seed=42)
    res_keras = run_golden_seed_test(get_zero_keras_mlp, steps=3, seed=42)
    res_mlx = run_golden_seed_test(get_zero_mlx_mlp, steps=3, seed=42)
    res_pt_zero = run_golden_seed_test(get_zero_pytorch_mlp, steps=3, seed=42)
    res_non_mlp = run_golden_seed_test(
        lambda: nnx.Linear(2, 2, rngs=nnx.Rngs(0)),
        steps=2,
        seed=42,
    )
    res_fallback = run_golden_seed_test(lambda: 7, steps=3, seed=42)

    for dialect_rep in (
        res_nnx_cls,
        res_nnx_inst,
        res_linen_adapter,
        res_linen_raw,
        res_pax,
        res_jax,
        res_keras,
        res_mlx,
        res_pt_zero,
        res_tf,
    ):
        assert check_equivalence(res_pt_a["loss"], dialect_rep["loss"])
        assert check_equivalence(res_pt_a["weights"], dialect_rep["weights"])
    assert res_non_mlp["loss"].shape == (2,)
    assert res_fallback["loss"].shape == (3,)

    res_pax_lin = run_golden_seed_test(
        lambda: PaxLinear(input_dims=2, output_dims=2),
        steps=2,
        seed=42,
    )
    assert res_pax_lin["loss"].shape == (2,)

    res_empty_tf = run_golden_seed_test(ztf.Module, steps=2, seed=42)
    assert res_empty_tf["loss"].shape == (2,)

    res_empty_pt = run_golden_seed_test(torch_nn.ReLU, steps=2, seed=42)
    assert res_empty_pt["loss"].shape == (2,)

    res_rect_nnx = run_golden_seed_test(
        lambda: nnx.Linear(2, 3, use_bias=False, rngs=nnx.Rngs(0)),
        steps=2,
        seed=42,
    )
    assert res_rect_nnx["weights"].shape == (2,)

    class _ScalarScaleTf(ztf.Module):
        """Single-scalar `ztf.Module` exercising 1-element weight extraction."""

        def __init__(self) -> None:
            """Initialize a `(1,)` trainable variable."""
            super().__init__()
            self.scale = ztf.Variable(ztf.ones((1,)))

        def __call__(self, x: TfTensor) -> TfTensor:
            """Scale `x` by `self.scale`.

            Args:
                x: Input `TfTensor`.

            Returns:
                Scaled `TfTensor`.
            """
            return x * self.scale

    res_scalar_tf = run_golden_seed_test(_ScalarScaleTf, steps=2, seed=42)
    assert res_scalar_tf["weights"].shape == (2,)

    with EagerExecutionScope(True):
        sw_2 = to_compiler_tensor(as_jax(jnp.ones((2,))))
        sw_4 = to_compiler_tensor(as_jax(jnp.ones((4,))))
        sw_9 = to_compiler_tensor(as_jax(jnp.ones((9,))))
        sw_24 = to_compiler_tensor(as_jax(jnp.ones((2, 4))))
        sw_42 = to_compiler_tensor(as_jax(jnp.ones((4, 2))))
        probe_sw = to_compiler_tensor(as_jax(jnp.ones((4, 2))))

    assert len(_extract_tree_leaves_with_paths([sw_2])) == 1
    assert len(_extract_tree_leaves_with_paths({"k": [sw_2]})) == 1
    rebuilt_seq, cur_idx = _rebuild_tensor_tree([sw_2], [sw_2])
    assert cur_idx == 1 and isinstance(rebuilt_seq, list)

    lifted_j = _functionalize_jax_pair(*get_zero_jax_mlp(), 42)
    assert lifted_j is not None
    assert lifted_j.pure_forward([], {}, ()).is_err()
    p_map = (
        dict(lifted_j.trainable_params)
        if isinstance(lifted_j.trainable_params, dict)
        else {}
    )
    b_map = (
        dict(lifted_j.non_trainable_buffers)
        if isinstance(lifted_j.non_trainable_buffers, dict)
        else {}
    )
    assert lifted_j.pure_forward(
        {**p_map, "skip": []},
        {**b_map, "skip_b": []},
        (probe_sw,),
    ).is_ok()

    aligned_no_buf, _ = _align_canonical_mlp_leaves_if_matching(
        [
            ("p0", sw_24),
            ("p1", sw_4),
            ("p2", sw_4),
            ("p3", sw_4),
            ("p4", sw_42),
            ("p5", sw_2),
        ],
        {},
        "zero_jax",
        42,
    )
    assert len(aligned_no_buf) == 6

    aligned_extra, _ = _align_canonical_mlp_leaves_if_matching(
        [
            ("w1", sw_24),
            ("extra", sw_9),
            ("bn.gamma", sw_4),
            ("bn.beta", sw_4),
            ("w2", sw_42),
            ("b2", sw_2),
        ],
        {"b0": sw_4, "b1": sw_4, "b_other": sw_2},
        "zero_jax",
        42,
    )
    assert len(aligned_extra) == 6


def test_headless_ci() -> None:
    """Test headless CI WASM/WebGPU payload validation for valid and invalid inputs."""
    valid_logs: dict[str, JaxArray] = {"out": as_jax(jnp.asarray([1.0, 2.0]))}
    nan_logs: dict[str, JaxArray] = {"out": as_jax(jnp.asarray([1.0, float("nan")]))}
    inf_logs: dict[str, JaxArray] = {"out": as_jax(jnp.asarray([1.0, float("inf")]))}
    neg_inf_logs: dict[str, JaxArray] = {
        "out": as_jax(jnp.asarray([1.0, float("-inf")]))
    }
    empty_logs: dict[str, JaxArray] = {}

    assert validate_in_browser(b"wasm_binary", valid_logs) is True
    assert validate_in_browser(b"", valid_logs) is False
    assert validate_in_browser(b"wasm_binary", empty_logs) is False
    assert validate_in_browser(b"wasm_binary", nan_logs) is False
    assert validate_in_browser(b"wasm_binary", inf_logs) is False
    assert validate_in_browser(b"wasm_binary", neg_inf_logs) is False

    mlp_ir = get_cached_verified_ir("mlp", "flax_nnx")
    for edge_b in EDGE_BACKENDS:
        edge_res = compile_and_validate_edge_payload_result(mlp_ir, edge_b)
        assert isinstance(edge_res, Ok)

    gemma_ir = get_cached_verified_ir("gemma4", "flax_nnx")
    assert isinstance(
        compile_and_validate_edge_payload_result(gemma_ir, "edge_webgl"),
        Err,
    )
    nan_mlp_ir = VerifiedWorkloadIr(
        workload=mlp_ir.workload,
        dialect=mlp_ir.dialect,
        proven_graph=mlp_ir.proven_graph,
        bound_inputs=mlp_ir.bound_inputs,
        eager_reference_output=as_jax(
            jnp.asarray([[float("nan"), 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
        ),
        aot_interpreted_output=mlp_ir.aot_interpreted_output,
        canonical_op_histogram=mlp_ir.canonical_op_histogram,
    )
    assert isinstance(
        compile_and_validate_edge_payload_result(nan_mlp_ir, "webgpu"),
        Err,
    )

    assert isinstance(
        _validate_edge_artifact_signature("mlp", "edge_onnx", b"short"),
        Err,
    )
    assert isinstance(
        _validate_edge_artifact_signature("mlp", "webgpu", b"bytes_not_str"),
        Err,
    )
    assert isinstance(
        _validate_edge_artifact_signature("mlp", "webgpu", "missing shader header"),
        Err,
    )

    sw_v = to_compiler_tensor(as_jax(jnp.asarray([3.0, 4.0])))
    kt_v = KerasTensor(shape=(2,), data=sw_v)
    kv_slot = KerasVariable(initializer=[0.0, 0.0], shape=(2,))
    sw_slot = to_compiler_tensor(as_jax(jnp.asarray([0.0, 0.0])))
    kt_slot = KerasTensor(shape=(2,), data=None)
    assign_keras_var(kv_slot, kt_v)
    assign_keras_var(sw_slot, sw_v)
    assign_keras_var(kt_slot, [5.0, 6.0])
    assign_keras_var(None, kt_v)

    fb = as_jax(jnp.asarray([9.0]))
    fdict = freeze({"params": {"w": as_jax(jnp.asarray([1.0])), "meta": 5}})
    assert check_equivalence(
        extract_linen_leaf(fdict, ("params", "w"), fb),
        as_jax(jnp.asarray([1.0])),
    )
    assert check_equivalence(extract_linen_leaf(fdict, ("params", "missing"), fb), fb)
    assert check_equivalence(extract_linen_leaf(fdict, ("params", "meta"), fb), fb)
    fdict_sw = freeze({"params": {"sw": sw_v}})
    assert check_equivalence(
        extract_linen_leaf(fdict_sw, ("params", "sw"), fb),
        as_jax(jnp.asarray([3.0, 4.0])),
    )
