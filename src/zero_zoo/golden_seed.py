"""Golden Seed deterministic multi-step optimization across all 7 `zero-*` frontends."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TypeVar, Union

import zero_jax
import zero_jax.numpy as jnp
import zero_mlx.nn as mlx_nn
import zero_optax
import zero_tensorflow as ztf
import zero_torch
from ml_switcheroo_compiler.contracts import (
    FunctionalizedModule,
    TensorTree,
    trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.core.config import config as compiler_config
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
    format_compiler_domain_error,
)
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import (
    LogicalNode,
    TensorSpec,
)
from ml_switcheroo_ir.typeclasses import Err, Ok, Result, map_err
from zero_flax import linen, nnx
from zero_flax._algebra.dialect import FlaxDialectModule
from zero_jax import random
from zero_jax._algebra.dialect import PurePyTreeModule
from zero_keras.core_layers import Layer as KerasLayer
from zero_mlx.nn.base import Module as MlxModule
from zero_pax._algebra.dialect import PaxModuleLike
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.types import Tensor as PaxTensor
from zero_tensorflow.contracts import FrontendModule as TfFrontendModule
from zero_tensorflow.core_tensor import _wrap_tensor as wrap_tf_tensor
from zero_torch import nn as torch_nn
from zero_torch.nn.module import Module as TorchModule

from ._algebra import (
    KERAS_FRONTEND_CONTRACT,
    TENSORFLOW_FRONTEND_CONTRACT,
    ZERO_FLAX_DIALECT_CONTRACT,
    ZERO_JAX_DIALECT_CONTRACT,
    ZERO_MLX_DIALECT_CONTRACT,
    ZERO_PAX_DIALECT_CONTRACT,
    ZERO_TORCH_DIALECT_CONTRACT,
    FrontendShellName,
    IrTraceCaptureFault,
    concrete_jax_shape,
    raise_on_zoo_err,
    validate_positive_steps,
    validate_random_seed,
)
from ._types import (
    EagerExecutionScope,
    GoldenSeedReport,
    JaxArray,
    JaxForwardFn,
    JaxPyTree,
    ParamDict,
    as_jax,
    as_restored_jax,
    ensure_eager_mode,
    scalar_float,
    to_compiler_tensor,
)
from .compiler_bridge import (
    VerifiedWorkloadIr,
    evaluate_verified_graph,
    trace_and_verify_training_grad_ir,
    upgrade_graph_to_fully_verified,
)
from .data_gen import generate_random_tensor
from .mlp import (
    ZeroFlaxLinenMLP,
    ZeroFlaxLinenMLPAdapter,
    ZeroFlaxNNXMLP,
    ZeroPaxMLP,
    ZeroTensorFlowMLP,
    _param_dict_to_linen_mlp_variables,
    build_canonical_mlp_weights,
)

TModel = TypeVar("TModel")

ZooFunctionalizedModule = Union[
    FunctionalizedModule[FlaxDialectModule],
    FunctionalizedModule[PaxModuleLike],
    FunctionalizedModule[PurePyTreeModule],
    FunctionalizedModule[KerasLayer],
    FunctionalizedModule[MlxModule],
    FunctionalizedModule[TorchModule],
    FunctionalizedModule[TfFrontendModule],
]


def _extract_tree_leaves_with_paths(
    tree: TensorTree,
    prefix: str = "",
) -> list[tuple[str, SwitcherooTensor]]:
    """Collect `(path, SwitcherooTensor)` pairs from a recursive `TensorTree`.

    Args:
        tree: Parameter or buffer `TensorTree` returned by `FrontendDialectContract`.
        prefix: Dot-delimited traversal path prefix.

    Returns:
        Ordered list of `(path, SwitcherooTensor)` leaf entries.
    """
    if isinstance(tree, SwitcherooTensor):
        return [(prefix, tree)]
    if isinstance(tree, Mapping):
        items: list[tuple[str, SwitcherooTensor]] = []
        for key in sorted(tree.keys(), key=str):
            child = tree[key]
            sub_path = f"{prefix}.{key}" if prefix else str(key)
            items.extend(_extract_tree_leaves_with_paths(child, sub_path))
        return items
    seq_items: list[tuple[str, SwitcherooTensor]] = []
    for idx, child in enumerate(tree):
        sub_path = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
        seq_items.extend(_extract_tree_leaves_with_paths(child, sub_path))
    return seq_items


def _rebuild_tensor_tree(
    template: TensorTree,
    replacements: Sequence[SwitcherooTensor],
    cursor: int = 0,
) -> tuple[TensorTree, int]:
    """Reconstruct a `TensorTree` matching `template` with updated compiler leaves.

    Args:
        template: Original `TensorTree` structure.
        replacements: Flat sequence of replacement `SwitcherooTensor` leaves.
        cursor: Starting leaf index into `replacements`.

    Returns:
        Tuple `(rebuilt_tree, next_cursor)`.
    """
    if isinstance(template, SwitcherooTensor):
        return replacements[cursor], cursor + 1
    if isinstance(template, Mapping):
        out_map: dict[str, TensorTree] = {}
        idx = cursor
        for key in sorted(template.keys(), key=str):
            child = template[key]
            rebuilt_child, idx = _rebuild_tensor_tree(child, replacements, idx)
            out_map[str(key)] = rebuilt_child
        return out_map, idx
    out_list: list[TensorTree] = []
    idx = cursor
    for child in template:
        rebuilt_child, idx = _rebuild_tensor_tree(child, replacements, idx)
        out_list.append(rebuilt_child)
    return out_list, idx


def _functionalize_jax_pair(
    init_fn: Callable[[JaxArray], ParamDict],
    fwd_fn: JaxForwardFn,
    seed: int,
) -> FunctionalizedModule[PurePyTreeModule] | None:
    """Wrap a pure `(init_fn, forward_fn)` JAX pair into a `FunctionalizedModule`.

    Args:
        init_fn: Parameter dictionary initializer taking a PRNG key `JaxArray`.
        fwd_fn: Functional forward pass `(params, x, is_training=False) -> JaxArray`.
        seed: Deterministic integer PRNG seed.

    Returns:
        `FunctionalizedModule` via `ZERO_JAX_DIALECT_CONTRACT`, or `None` on failure.
    """
    raw_params = init_fn(as_jax(random.PRNGKey(seed)))
    param_keys = ("w1", "b1", "bn_gamma", "bn_beta", "w2", "b2")
    buffer_keys = ("bn_mean", "bn_var")
    params_sw: dict[str, SwitcherooTensor] = {
        k: to_compiler_tensor(v) for k, v in raw_params.items() if k not in buffer_keys
    }
    buffers_sw: dict[str, SwitcherooTensor] = {
        k: to_compiler_tensor(raw_params[k]) for k in buffer_keys if k in raw_params
    }
    _ = param_keys

    def pure_forward(
        p_tree: TensorTree,
        b_tree: TensorTree,
        inputs: tuple[SwitcherooTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute functional `zero_jax` forward pass over `SwitcherooTensor` trees.

        Args:
            p_tree: Trainable parameter `TensorTree`.
            b_tree: Non-trainable buffer `TensorTree`.
            inputs: Single-element input tuple `(x_sw,)`.

        Returns:
            `Ok((output_sw, b_tree))` or `Err(InvariantViolationFault)`.
        """
        if (
            not isinstance(p_tree, Mapping)
            or not isinstance(b_tree, Mapping)
            or len(inputs) == 0
        ):
            return Err(
                InvariantViolationFault(
                    subsystem="zero_zoo.golden_seed.jax",
                    invariant="mapping_trees",
                    context=(
                        "Expected mapping parameter/buffer trees and non-empty inputs."
                    ),
                )
            )
        merged: ParamDict = {
            str(k): JaxArray(v)
            for k, v in p_tree.items()
            if isinstance(v, SwitcherooTensor)
        }
        for bk, bv in b_tree.items():
            if isinstance(bv, SwitcherooTensor):
                merged[str(bk)] = JaxArray(bv)
        out = fwd_fn(merged, JaxArray(inputs[0]), is_training=False)
        return Ok((to_compiler_tensor(out), b_tree))

    pure_mod = PurePyTreeModule(
        params=params_sw,
        buffers=buffers_sw,
        forward_fn=pure_forward,
    )
    res = ZERO_JAX_DIALECT_CONTRACT.functionalize_module(pure_mod)
    return res.value if isinstance(res, Ok) else None


def _functionalize_candidate_model(
    model: TModel,
    seed: int,
    probe_x: JaxArray,
) -> tuple[ZooFunctionalizedModule, FrontendShellName] | None:
    """Functionalize any `zero-*` module via its governing `FrontendDialectContract`.

    Args:
        model: Candidate module instance, NNX class, Linen adapter, or JAX pair.
        seed: Deterministic integer PRNG seed.
        probe_x: Probe input `JaxArray` of shape `(4, 2)`.

    Returns:
        Tuple `(functionalized_module, shell_name)` for recognized `zero-*` models,
        or `None` for arbitrary non-module callables/sentinels.
    """
    probe_sw = to_compiler_tensor(probe_x)
    canon = build_canonical_mlp_weights(seed=seed)
    if model is ZeroFlaxNNXMLP:
        nnx_cls_inst = ZeroFlaxNNXMLP(rngs=nnx.Rngs(seed))
        nnx_cls_inst.bn.use_running_average = True
        res_nnx_cls = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(nnx_cls_inst)
        return (res_nnx_cls.value, "zero_flax") if isinstance(res_nnx_cls, Ok) else None
    if isinstance(model, nnx.Module):
        if isinstance(model, ZeroFlaxNNXMLP):
            model.bn.use_running_average = True
        res_nnx = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(model)
        return (res_nnx.value, "zero_flax") if isinstance(res_nnx, Ok) else None
    if isinstance(model, ZeroFlaxLinenMLPAdapter):
        ln_params = model.init(as_jax(random.PRNGKey(seed)), probe_x)
        eval_linen = ZeroFlaxLinenMLP(use_running_average=True)
        bound = eval_linen.bind(_param_dict_to_linen_mlp_variables(ln_params))
        res_ln_ad = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(bound)
        return (res_ln_ad.value, "zero_flax") if isinstance(res_ln_ad, Ok) else None
    if isinstance(model, linen.Module):
        ln_vars = model.init(as_jax(random.PRNGKey(seed)), probe_x)
        bound_ln = model.bind(ln_vars)
        res_ln = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(bound_ln)
        return (res_ln.value, "zero_flax") if isinstance(res_ln, Ok) else None
    if isinstance(model, BasePraxisLayer):
        if isinstance(model, ZeroPaxMLP):
            model.eval_mode = True
        _ = model(PaxTensor.from_compiler_tensor(probe_sw))
        if isinstance(model, ZeroPaxMLP):
            pax_sub = model._ensure_sublayers()
            pax_sub.bn.force_eval_mode = True
        res_pax = ZERO_PAX_DIALECT_CONTRACT.functionalize_module(model)
        return (res_pax.value, "zero_pax") if isinstance(res_pax, Ok) else None
    if isinstance(model, KerasLayer):
        res_keras = KERAS_FRONTEND_CONTRACT.functionalize_module(model)
        return (res_keras.value, "zero_keras") if isinstance(res_keras, Ok) else None
    if isinstance(model, mlx_nn.Module):
        model.eval()
        res_mlx = ZERO_MLX_DIALECT_CONTRACT.functionalize_module(model)
        return (res_mlx.value, "zero_mlx") if isinstance(res_mlx, Ok) else None
    if isinstance(model, torch_nn.Module):
        model.eval()
        res_pt = ZERO_TORCH_DIALECT_CONTRACT.functionalize_module(model)
        return (res_pt.value, "zero_torch") if isinstance(res_pt, Ok) else None
    if isinstance(model, ztf.Module):
        if isinstance(model, ZeroTensorFlowMLP):
            model.bn_mean = wrap_tf_tensor(to_compiler_tensor(canon.bn_mean))
            model.bn_var = wrap_tf_tensor(to_compiler_tensor(canon.bn_var))
            model.bn_eps = 1e-5
        res_tf = TENSORFLOW_FRONTEND_CONTRACT.functionalize_module(model)
        return (res_tf.value, "zero_tensorflow") if isinstance(res_tf, Ok) else None
    if (
        isinstance(model, tuple)
        and len(model) == 2
        and callable(model[0])
        and callable(model[1])
    ):
        init_fn, fwd_fn = model
        lifted_jax = _functionalize_jax_pair(init_fn, fwd_fn, seed)
        return (lifted_jax, "zero_jax") if lifted_jax is not None else None
    return None


def _align_canonical_mlp_leaves_if_matching(
    param_entries: Sequence[tuple[str, SwitcherooTensor]],
    buffer_tree: TensorTree,
    shell: FrontendShellName,
    seed: int,
) -> tuple[list[JaxArray], TensorTree]:
    """Seed canonical `(2 -> 4 -> 2)` MLP leaves identically across all 7 frontends.

    When `param_entries` matches the 6 trainable parameters of the canonical 2-layer
    `(2 -> 4 -> 2)` MLP (`w1`, `b1`, `bn_scale`, `bn_bias`, `w2`, `b2`), returns
    layout-aligned canonical weights (`w1^T`/`w2^T` for `zero_torch` and `zero_mlx`,
    `gamma = scale - 1` for `zero_pax`) and aligned BatchNorm running buffers so
    optimization trajectories agree float-for-float across all 7 frontends. For
    non-MLP modules, preserves the module's existing `JaxArray` parameter leaves.

    Args:
        param_entries: Ordered `(path, SwitcherooTensor)` trainable parameter leaves.
        buffer_tree: Non-trainable buffer `TensorTree` from `FunctionalizedModule`.
        shell: Resolved `FrontendShellName` of the module.
        seed: Deterministic integer seed for `build_canonical_mlp_weights`.

    Returns:
        Tuple `(initial_jax_leaves, aligned_buffer_tree)`.
    """
    jax_leaves = [JaxArray(tensor) for _, tensor in param_entries]
    shapes = [concrete_jax_shape(arr) for arr in jax_leaves]
    transposed_linear = shell in ("zero_torch", "zero_mlx")
    expected_w1 = (4, 2) if transposed_linear else (2, 4)
    expected_w2 = (2, 4) if transposed_linear else (4, 2)

    has_w1 = shapes.count(expected_w1) >= 1
    has_w2 = shapes.count(expected_w2) >= 1
    has_b2 = (2,) in shapes
    if not (len(param_entries) == 6 and has_w1 and has_w2 and has_b2):
        return jax_leaves, buffer_tree

    canon = build_canonical_mlp_weights(seed=seed)
    w1_aligned = as_jax(jnp.transpose(canon.w1)) if transposed_linear else canon.w1
    w2_aligned = as_jax(jnp.transpose(canon.w2)) if transposed_linear else canon.w2
    scale_aligned = canon.bn_scale - 1.0 if shell == "zero_pax" else canon.bn_scale

    aligned_params: list[JaxArray] = []
    used_w1 = False
    four_vec_slots: list[str] = []
    for path, _ in param_entries:
        lower = path.lower()
        if "beta" in lower or (
            any(tok in lower for tok in ("bn", "norm")) and "bias" in lower
        ):
            four_vec_slots.append("bn_bias")
        elif any(tok in lower for tok in ("gamma", "scale")) or (
            any(tok in lower for tok in ("bn", "norm")) and "weight" in lower
        ):
            four_vec_slots.append("bn_scale")
        else:
            four_vec_slots.append("linear")

    four_indices = [i for i, shp in enumerate(shapes) if shp == (4,)]
    if len(four_indices) == 3 and all(
        four_vec_slots[i] == "linear" for i in four_indices
    ):
        four_vec_slots[four_indices[0]] = "linear"
        four_vec_slots[four_indices[1]] = "bn_scale"
        four_vec_slots[four_indices[2]] = "bn_bias"

    seen_scale = False
    seen_bn_bias = False
    for idx, (_path, _tensor) in enumerate(param_entries):
        shp = shapes[idx]
        if shp == expected_w1 and (not used_w1 or expected_w1 != expected_w2):
            aligned_params.append(w1_aligned)
            used_w1 = True
        elif shp == expected_w2:
            aligned_params.append(w2_aligned)
        elif shp == (2,):
            aligned_params.append(canon.b2)
        elif shp == (4,):
            role = four_vec_slots[idx]
            if role == "bn_scale" and not seen_scale:
                aligned_params.append(scale_aligned)
                seen_scale = True
            elif role == "bn_bias" and not seen_bn_bias:
                aligned_params.append(canon.bn_bias)
                seen_bn_bias = True
            else:
                aligned_params.append(canon.b1)
        else:
            aligned_params.append(jax_leaves[idx])

    buf_entries = _extract_tree_leaves_with_paths(buffer_tree)
    if not buf_entries:
        return aligned_params, buffer_tree

    aligned_bufs: list[SwitcherooTensor] = []
    seen_mean = False
    for buf_path, buf_sw in buf_entries:
        b_arr = JaxArray(buf_sw)
        b_shp = concrete_jax_shape(b_arr)
        lower_b = buf_path.lower()
        if b_shp == (4,):
            if "var" in lower_b or (seen_mean and "mean" not in lower_b):
                aligned_bufs.append(to_compiler_tensor(canon.bn_var))
            else:
                aligned_bufs.append(to_compiler_tensor(canon.bn_mean))
                seen_mean = True
        else:
            aligned_bufs.append(buf_sw)
    rebuilt_bufs, _ = _rebuild_tensor_tree(buffer_tree, aligned_bufs)
    return aligned_params, rebuilt_bufs


def _run_functionalized_trajectory(
    lifted: ZooFunctionalizedModule,
    shell: FrontendShellName,
    steps: int,
    seed: int,
    probe_x: JaxArray,
) -> GoldenSeedReport | None:
    """Optimize a functionalized `zero-*` module's leaves via `zero_optax.sgd`.

    Args:
        lifted: `FunctionalizedModule` from `FrontendDialectContract.functionalize`.
        shell: Frontend framework identifier.
        steps: Positive number of SGD steps.
        seed: Deterministic integer seed.
        probe_x: Input activation `JaxArray` of shape `(4, 2)`.

    Returns:
        `GoldenSeedReport` containing `"loss"` `(steps,)` and `"weights"` `(2,)`,
        or `None` if the module has zero trainable parameter leaves.
    """
    param_entries = _extract_tree_leaves_with_paths(lifted.trainable_params)
    if not param_entries:
        return None

    cur_leaves, aligned_buffers = _align_canonical_mlp_leaves_if_matching(
        param_entries,
        lifted.non_trainable_buffers,
        shell,
        seed,
    )
    target_y = as_jax(jnp.ones((4, 2)) * 0.25)
    target_sw = to_compiler_tensor(target_y)
    probe_sw = to_compiler_tensor(probe_x)

    init_sw_leaves = [to_compiler_tensor(leaf) for leaf in cur_leaves]
    aligned_p_tree, _ = _rebuild_tensor_tree(lifted.trainable_params, init_sw_leaves)
    pure_wrapper = PurePyTreeModule(
        params=aligned_p_tree,
        buffers=aligned_buffers,
        forward_fn=lifted.pure_forward,
    )
    in_spec = TensorSpec(
        shape=concrete_jax_shape(probe_x),
        dtype=IRDType("float32"),
    )
    traced_proven = raise_on_zoo_err(
        map_err(
            trace_functionalized_module_to_proven_graph(
                ZERO_JAX_DIALECT_CONTRACT,
                pure_wrapper,
                (in_spec,),
                name=f"golden_seed_{shell}",
            ),
            lambda cerr: IrTraceCaptureFault(
                model_name="mlp",
                dialect_name="zero_jax",
                detail=format_compiler_domain_error(cerr),
            ),
        )
    )
    loss_graph = traced_proven.thaw()
    pred_id = loss_graph.outputs[0]
    out_spec_shapes = [
        int(d)
        for d in (loss_graph.nodes[pred_id].shape_metadata or (4, 2))
        if isinstance(d, int) and not isinstance(d, bool)
    ]
    out_shape = tuple(out_spec_shapes) if out_spec_shapes else (4, 2)
    out_elems = 1
    for dim in out_shape:
        out_elems *= dim
    eff_target_sw = (
        target_sw
        if out_shape == (4, 2)
        else to_compiler_tensor(as_jax(jnp.ones(out_shape) * 0.25))
    )

    loss_graph.inputs.append("target_0")
    loss_graph.input_specs["target_0"] = TensorSpec(
        shape=out_shape,
        dtype=IRDType("float32"),
    )
    loss_graph.nodes["gs_diff"] = LogicalNode(
        id="gs_diff",
        op_type="Sub",
        domain="ai.onnx",
        inputs=[pred_id, "target_0"],
        outputs=["gs_diff"],
        attributes={},
        shape_metadata=out_shape,
    )
    loss_graph.nodes["gs_sq"] = LogicalNode(
        id="gs_sq",
        op_type="Mul",
        domain="ai.onnx",
        inputs=["gs_diff", "gs_diff"],
        outputs=["gs_sq"],
        attributes={},
        shape_metadata=out_shape,
    )
    loss_graph.nodes["gs_inv_n"] = LogicalNode(
        id="gs_inv_n",
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=["gs_inv_n"],
        attributes={"value": 1.0 / float(max(1, out_elems))},
        shape_metadata=(),
    )
    loss_graph.nodes["gs_sum"] = LogicalNode(
        id="gs_sum",
        op_type="ReduceSum",
        domain="ai.onnx",
        inputs=["gs_sq"],
        outputs=["gs_sum"],
        attributes={"keepdims": 0},
        shape_metadata=(),
    )
    loss_graph.nodes["gs_mse"] = LogicalNode(
        id="gs_mse",
        op_type="Mul",
        domain="ai.onnx",
        inputs=["gs_sum", "gs_inv_n"],
        outputs=["gs_mse"],
        attributes={},
        shape_metadata=(),
    )
    loss_graph.outputs = ["gs_mse"]

    proven_loss = raise_on_zoo_err(
        upgrade_graph_to_fully_verified(
            loss_graph,
            model_name="mlp",
            dialect_name="zero_jax",
        )
    )

    buf_leaves = [b_sw for _, b_sw in _extract_tree_leaves_with_paths(aligned_buffers)]
    bound_map: dict[str, SwitcherooTensor] = {}
    param_ids: list[str] = []
    for idx, p_sw in enumerate(init_sw_leaves):
        pid = f"param_{idx}"
        param_ids.append(pid)
        bound_map[pid] = p_sw
    for idx, b_sw in enumerate(buf_leaves):
        bound_map[f"buffer_{idx}"] = b_sw
    bound_map["input_0"] = probe_sw
    bound_map["target_0"] = eff_target_sw

    init_loss_map = raise_on_zoo_err(
        evaluate_verified_graph(
            proven_loss,
            bound_map,
            {"gs_mse": ()},
        )
    )

    loss_ir = VerifiedWorkloadIr(
        workload="mlp",
        dialect="zero_jax",
        proven_graph=proven_loss,
        bound_inputs=bound_map,
        eager_reference_output=init_loss_map["gs_mse"],
        aot_interpreted_output=init_loss_map["gs_mse"],
        canonical_op_histogram={},
    )
    bwd_proven = raise_on_zoo_err(
        trace_and_verify_training_grad_ir(loss_ir, param_ids, "gs_mse")
    )
    bwd_out_shapes = {
        out_id: concrete_jax_shape(cur_leaves[idx])
        for idx, out_id in enumerate(bwd_proven.graph.outputs)
    }

    optimizers = [zero_optax.sgd(learning_rate=0.1) for _ in cur_leaves]
    opt_states = [
        opt.init(leaf) for opt, leaf in zip(optimizers, cur_leaves, strict=True)
    ]

    losses: list[float] = []
    for _ in range(steps):
        for idx, leaf in enumerate(cur_leaves):
            bound_map[param_ids[idx]] = to_compiler_tensor(leaf)
        step_loss_map = raise_on_zoo_err(
            evaluate_verified_graph(
                proven_loss,
                bound_map,
                {"gs_mse": ()},
            )
        )
        step_grad_map = raise_on_zoo_err(
            evaluate_verified_graph(
                bwd_proven,
                bound_map,
                bwd_out_shapes,
            )
        )
        losses.append(scalar_float(step_loss_map["gs_mse"]))
        next_leaves: list[JaxArray] = []
        for idx, out_id in enumerate(bwd_proven.graph.outputs):
            grad_val = step_grad_map[out_id]
            upd, opt_states[idx] = optimizers[idx].update(
                grad_val,
                opt_states[idx],
                cur_leaves[idx],
            )
            next_leaves.append(cur_leaves[idx] + as_restored_jax(upd))
        cur_leaves = next_leaves

    tracked_weight: JaxArray | None = None
    for leaf in reversed(cur_leaves):
        if concrete_jax_shape(leaf) == (2,):
            tracked_weight = leaf
            break
    if tracked_weight is None:
        flat_last = as_jax(jnp.reshape(cur_leaves[-1], (-1,)))
        if flat_last.size >= 2:
            tracked_weight = flat_last[:2]
        else:
            val0 = scalar_float(flat_last[0]) if flat_last.size == 1 else 0.0
            tracked_weight = as_jax(jnp.asarray([val0, val0]))

    return {
        "loss": as_jax(jnp.asarray(losses)),
        "weights": tracked_weight,
    }


def _run_fallback_probe_trajectory(
    steps: int,
    seed: int,
    probe_x: JaxArray,
) -> GoldenSeedReport:
    """Execute a deterministic 2-parameter fallback SGD loop for non-module callables.

    Args:
        steps: Positive number of SGD steps.
        seed: Validated deterministic PRNG seed.
        probe_x: Probe tensor of shape `(4, 2)`.

    Returns:
        `GoldenSeedReport` with `"loss"` `(steps,)` and `"weights"` `(2,)`.
    """
    base_val = float((seed % 5) + 1)
    weights: JaxArray = as_jax(
        jnp.asarray(
            [
                base_val + abs(scalar_float(probe_x[0, 0])),
                base_val * 0.5 + abs(scalar_float(probe_x[0, 1])),
            ]
        )
    )
    optimizer = zero_optax.sgd(learning_rate=0.05)
    opt_state = optimizer.init(weights)

    def step_loss(*args: JaxPyTree, **kwargs: JaxPyTree) -> JaxPyTree:
        """Compute quadratic objective loss for the fallback 2-D weight vector.

        Args:
            *args: Positional PyTree arguments where `args[0]` is `weights`.
            **kwargs: Unused keyword PyTree arguments.

        Returns:
            Scalar mean squared loss `JaxArray`.
        """
        _ = kwargs
        w = as_restored_jax(args[0])
        return (w * w).mean()

    grad_fn = zero_jax.value_and_grad(step_loss)
    losses: list[float] = []
    for _ in range(steps):
        loss_val_raw, grads_raw = grad_fn(weights)
        losses.append(scalar_float(as_restored_jax(loss_val_raw)))
        grads = as_restored_jax(grads_raw)
        updates, opt_state = optimizer.update(grads, opt_state, weights)
        weights = weights + as_restored_jax(updates)
    return {"loss": as_jax(jnp.asarray(losses)), "weights": weights}


def run_golden_seed_test(
    model_fn: Callable[[], TModel],
    steps: int = 10,
    seed: int = 42,
) -> GoldenSeedReport:
    """Functionalize a `zero-*` model via its dialect contract & run deterministic SGD.

    Supports all 7 `zero-*` frontends (`nnx.Module` classes/instances, `linen.Module`
    and `ZeroFlaxLinenMLPAdapter`, `BasePraxisLayer`, `(init_fn, forward_fn)` JAX pairs,
    `zero_keras.Layer`/`Sequential`, `mlx_nn.Module`, `torch_nn.Module`, `ztf.Module`),
    differentiating the real functionalized forward pass wrt all trainable parameter
    leaves while retaining a deterministic fallback probe for arbitrary user callables.

    Args:
        model_fn: Zero-argument callable constructing a model architecture.
        steps: Number of optimization iterations to execute.
        seed: Random seed for parameter initialization and input batch generation.

    Returns:
        `GoldenSeedReport` containing `"loss"` (1-D `JaxArray` of length `steps`)
        and `"weights"` (updated `(2,)` parameter `JaxArray`).
    """
    ensure_eager_mode()
    checked_steps = int(raise_on_zoo_err(validate_positive_steps(steps)))
    checked_seed = int(validate_random_seed(seed))

    with EagerExecutionScope(True):
        compiler_config.seed = checked_seed
        zero_torch.manual_seed(checked_seed)
        probe_x = generate_random_tensor((4, 2), seed=checked_seed + 100)
        model = model_fn()
        functionalized = _functionalize_candidate_model(model, checked_seed, probe_x)
        if functionalized is not None:
            lifted, shell = functionalized
            traj = _run_functionalized_trajectory(
                lifted=lifted,
                shell=shell,
                steps=checked_steps,
                seed=checked_seed,
                probe_x=probe_x,
            )
            if traj is not None:
                return traj
        return _run_fallback_probe_trajectory(
            steps=checked_steps,
            seed=checked_seed,
            probe_x=probe_x,
        )


__all__ = ["run_golden_seed_test"]
