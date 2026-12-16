"""MNIST end-to-end training & determinism checks across all 7 `zero-*` frontends."""

from __future__ import annotations

import tempfile
from pathlib import Path

import zero_chex
import zero_jax
import zero_jax.numpy as jnp
import zero_optax
import zero_orbax.checkpoint as ocp
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_compiler.interpreter.eager_ir import (
    eager_ir_audit_scope,
    get_eager_ir_step_count,
)
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import (
    LogicalNode,
    TensorSpec,
)
from zero_jax import random

from ._algebra import (
    FRONTEND_SHELLS,
    PARAM_DICT_DEFAULT_EQ,
    EagerIrBypassFault,
    ExecutionMode,
    FrontendDialectId,
    FrontendShellName,
    concrete_jax_shape,
    parse_execution_mode,
    raise_on_zoo_err,
    raise_zoo_error,
    validate_positive_steps,
    validate_random_seed,
    verify_all_checks,
)
from ._types import (
    EagerExecutionScope,
    JaxArray,
    JaxPyTree,
    ParamDict,
    as_jax,
    as_restored_jax,
    ensure_eager_mode,
    scalar_float,
    to_compiler_tensor,
)
from .cnn import (
    build_canonical_cnn_specs,
    build_canonical_cnn_weights,
)
from .compiler_bridge import (
    VerifiedWorkloadIr,
    ZooWorkloadDialectSpec,
    evaluate_verified_graph,
    run_eager_with_ir_audit,
    trace_and_verify_training_grad_ir,
    trace_aot_to_verified_ir,
    upgrade_graph_to_fully_verified,
)
from .data_loader import mock_zero_grain_loader
from .matrix_runner import check_equivalence
from .mlp import (
    build_canonical_mlp_specs,
    build_canonical_mlp_weights,
    get_zero_jax_mlp,
)

_SHELL_TO_DIALECT: dict[FrontendShellName, FrontendDialectId] = {
    "zero_flax": "flax_nnx",
    "zero_pax": "zero_pax",
    "zero_jax": "zero_jax",
    "zero_keras": "zero_keras",
    "zero_mlx": "zero_mlx",
    "zero_torch": "zero_torch",
    "zero_tensorflow": "zero_tensorflow",
}


def _run_mlp_training_trajectory(steps: int, seed: int) -> tuple[JaxArray, ParamDict]:
    """Execute a deterministic MLP training trajectory updating both `w1` and `w2`.

    Args:
        steps: Number of gradient descent steps to execute.
        seed: Random seed for parameter initialization and synthetic data loading.

    Returns:
        Tuple `(loss_history, final_params)` containing the 1-D loss array and
        updated parameter dictionary.
    """
    ensure_eager_mode()
    checked_steps = int(raise_on_zoo_err(validate_positive_steps(steps)))
    checked_seed = int(validate_random_seed(seed))
    init_fn, forward_fn = get_zero_jax_mlp()
    key = as_jax(random.PRNGKey(checked_seed))
    params = init_fn(key)
    batches = mock_zero_grain_loader(dataset_size=8, batch_size=4, seed=checked_seed)
    batch_x = batches[0]["inputs"][:, :2]
    target_y = as_jax(jnp.zeros((4, 2)))
    opt_w1 = zero_optax.adam(learning_rate=0.05)
    opt_w2 = zero_optax.adam(learning_rate=0.05)
    w1_cur = params["w1"]
    w2_cur = params["w2"]
    state_w1 = opt_w1.init(w1_cur)
    state_w2 = opt_w2.init(w2_cur)

    def loss_wrt_w2(*args: JaxPyTree, **kwargs: JaxPyTree) -> JaxPyTree:
        """Compute mean squared error loss wrt second-layer weights `w2`.

        Args:
            *args: Positional PyTree arguments where `args[0]` is `w2`.
            **kwargs: Unused keyword PyTree arguments.

        Returns:
            Scalar mean squared error `JaxArray`.
        """
        _ = kwargs
        w2 = as_restored_jax(args[0])
        step_params: ParamDict = {
            "w1": w1_cur,
            "b1": params["b1"],
            "w2": w2,
            "b2": params["b2"],
            "bn_gamma": params["bn_gamma"],
            "bn_beta": params["bn_beta"],
        }
        preds = forward_fn(step_params, batch_x, is_training=True)
        diff = preds - target_y
        return (diff * diff).mean()

    def loss_wrt_w1(*args: JaxPyTree, **kwargs: JaxPyTree) -> JaxPyTree:
        """Compute mean squared error loss wrt first-layer weights `w1`.

        Args:
            *args: Positional PyTree arguments where `args[0]` is `w1`.
            **kwargs: Unused keyword PyTree arguments.

        Returns:
            Scalar mean squared error `JaxArray`.
        """
        _ = kwargs
        w1 = as_restored_jax(args[0])
        step_params: ParamDict = {
            "w1": w1,
            "b1": params["b1"],
            "w2": w2_cur,
            "b2": params["b2"],
            "bn_gamma": params["bn_gamma"],
            "bn_beta": params["bn_beta"],
        }
        preds = forward_fn(step_params, batch_x, is_training=False)
        diff = preds - target_y
        return (diff * diff).mean()

    grad_w2_fn = zero_jax.value_and_grad(loss_wrt_w2)
    grad_w1_fn = zero_jax.value_and_grad(loss_wrt_w1)
    losses: list[float] = []
    for _ in range(checked_steps):
        loss_val_raw, grads_w2_raw = grad_w2_fn(w2_cur)
        _, grads_w1_raw = grad_w1_fn(w1_cur)
        losses.append(scalar_float(as_restored_jax(loss_val_raw)))
        grads_w2 = as_restored_jax(grads_w2_raw)
        grads_w1 = as_restored_jax(grads_w1_raw)
        upd_w2, state_w2 = opt_w2.update(grads_w2, state_w2, w2_cur)
        upd_w1, state_w1 = opt_w1.update(grads_w1, state_w1, w1_cur)
        w2_cur = w2_cur + as_restored_jax(upd_w2)
        w1_cur = w1_cur + as_restored_jax(upd_w1)

    params["w1"] = w1_cur
    params["w2"] = w2_cur
    zero_chex.assert_tree_all_finite(params)
    return as_jax(jnp.asarray(losses)), params


def train_mnist_mlp(steps: int = 3, seed: int = 42) -> bool:
    """Run an end-to-end training loop for the Zero JAX MLP on synthetic MNIST batches.

    Args:
        steps: Number of training iterations.
        seed: Random seed for reproducibility.

    Returns:
        `True` if training completes with finite weights and decreasing loss.
    """
    loss_curve, final_params = _run_mlp_training_trajectory(steps=steps, seed=seed)
    zero_chex.assert_tree_all_finite(loss_curve)
    zero_chex.assert_tree_all_finite(final_params)
    first_loss = scalar_float(loss_curve[0])
    last_loss = scalar_float(loss_curve[steps - 1])
    return verify_all_checks(
        [bool(concrete_jax_shape(loss_curve) == (steps,)), last_loss < first_loss]
    )


def train_mnist_cnn(steps: int = 3, seed: int = 42) -> bool:
    """Run an end-to-end training loop for the Zero JAX CNN updating `w1` and `w2`.

    Args:
        steps: Number of training iterations.
        seed: Random seed for reproducibility.

    Returns:
        `True` if CNN training completes with finite weights and decreasing loss.
    """
    ensure_eager_mode()
    checked_steps = int(raise_on_zoo_err(validate_positive_steps(steps)))
    checked_seed = int(validate_random_seed(seed))
    spec = build_canonical_cnn_specs(seed=checked_seed)["zero_jax"]
    fwd_ir = raise_on_zoo_err(trace_aot_to_verified_ir(spec))
    target_sw = to_compiler_tensor(as_jax(jnp.zeros((4, 2))))

    w1_id = ""
    w2_id = ""
    for pid in fwd_ir.proven_graph.graph.inputs:
        if pid.startswith("param_"):
            pshape = concrete_jax_shape(JaxArray(fwd_ir.bound_inputs[pid]))
            if len(pshape) == 4 and not w1_id:
                w1_id = pid
            elif len(pshape) == 2 and not w2_id:
                w2_id = pid

    loss_curve, w1_trained, w2_trained = _execute_frontend_ir_training_steps(
        spec=spec,
        fwd_ir=fwd_ir,
        shell="zero_jax",
        w1_id=w1_id,
        w2_id=w2_id,
        input_override_sw=None,
        target_sw=target_sw,
        steps=checked_steps,
        mode="eager",
        use_adam=False,
    )
    zero_chex.assert_tree_all_finite(loss_curve)
    zero_chex.assert_tree_all_finite({"w1": w1_trained, "w2": w2_trained})
    first_loss = scalar_float(loss_curve[0])
    last_loss = scalar_float(loss_curve[checked_steps - 1])
    return verify_all_checks(
        [
            bool(concrete_jax_shape(loss_curve) == (checked_steps,)),
            last_loss < first_loss,
        ]
    )


def t_mnist_edge_cases() -> bool:
    """Verify MNIST training edge cases: empty, single-item, and NaN inputs.

    Returns:
        `True` if all edge-case checks behave as expected.
    """
    ensure_eager_mode()
    empty_batches = mock_zero_grain_loader(dataset_size=4, batch_size=0)
    single_batches = mock_zero_grain_loader(dataset_size=2, batch_size=1)
    init_fn, forward_fn = get_zero_jax_mlp()
    params = init_fn(as_jax(random.PRNGKey(0)))
    single_x = single_batches[0]["inputs"][:, :2]
    single_out = forward_fn(params, single_x, is_training=False)
    nan_input = as_jax(jnp.asarray([[float("nan"), 1.0]]))
    nan_out = forward_fn(params, nan_input, is_training=False)
    return verify_all_checks(
        [
            len(empty_batches) == 0,
            bool(concrete_jax_shape(single_out) == (1, 2)),
            bool(jnp.any(jnp.isnan(nan_out))),
        ]
    )


def verify_deterministic_training(seed: int = 42) -> bool:
    """Verify that two identically seeded training runs match identically.

    Also verifies checkpoint persistence and restoration via `zero_orbax.checkpoint`.

    Args:
        seed: Random seed for both training runs.

    Returns:
        `True` if loss curves and checkpointed parameters match identically.
    """
    loss_a, params_a = _run_mlp_training_trajectory(steps=3, seed=seed)
    loss_b, params_b = _run_mlp_training_trajectory(steps=3, seed=seed)
    zero_chex.assert_trees_all_close(params_a, params_b)
    w2_ckpt: JaxArray = params_a["w2"]
    checkpointer = ocp.PyTreeCheckpointer()
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "mnist_ckpt"
        checkpointer.save(str(ckpt_dir), to_compiler_tensor(w2_ckpt))
        restored = as_restored_jax(checkpointer.restore(str(ckpt_dir)))
        zero_chex.assert_trees_all_close(w2_ckpt, restored)
    return verify_all_checks(
        [
            PARAM_DICT_DEFAULT_EQ.eq(params_a, params_b),
            check_equivalence(loss_a, loss_b),
        ]
    )


def _append_mse_loss_to_verified_ir(
    fwd_ir: VerifiedWorkloadIr,
    target_sw: SwitcherooTensor,
) -> VerifiedWorkloadIr:
    """Append scalar MSE loss nodes `(pred - target)^2 * (1/8)` to `fwd_ir` and verify.

    Args:
        fwd_ir: Certified forward `VerifiedWorkloadIr` with `(4, 2)` prediction output.
        target_sw: Concrete `(4, 2)` target `SwitcherooTensor`.

    Returns:
        Certified scalar-loss `VerifiedWorkloadIr` with output `"mse_loss_scalar"`.
    """
    loss_graph = fwd_ir.proven_graph.thaw()
    pred_out_id = loss_graph.outputs[0]
    loss_graph.inputs.append("target_0")
    loss_graph.input_specs["target_0"] = TensorSpec(
        shape=(4, 2),
        dtype=IRDType("float32"),
    )
    loss_graph.nodes["mse_diff_node"] = LogicalNode(
        id="mse_diff_node",
        op_type="Sub",
        domain="ai.onnx",
        inputs=[pred_out_id, "target_0"],
        outputs=["mse_diff_node"],
        attributes={},
        shape_metadata=(4, 2),
    )
    loss_graph.nodes["mse_sq_node"] = LogicalNode(
        id="mse_sq_node",
        op_type="Mul",
        domain="ai.onnx",
        inputs=["mse_diff_node", "mse_diff_node"],
        outputs=["mse_sq_node"],
        attributes={},
        shape_metadata=(4, 2),
    )
    loss_graph.nodes["mse_inv_count"] = LogicalNode(
        id="mse_inv_count",
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=["mse_inv_count"],
        attributes={"value": 0.125},
        shape_metadata=(),
    )
    loss_graph.nodes["mse_sum_node"] = LogicalNode(
        id="mse_sum_node",
        op_type="ReduceSum",
        domain="ai.onnx",
        inputs=["mse_sq_node"],
        outputs=["mse_sum_node"],
        attributes={"keepdims": 0},
        shape_metadata=(),
    )
    loss_graph.nodes["mse_loss_scalar"] = LogicalNode(
        id="mse_loss_scalar",
        op_type="Mul",
        domain="ai.onnx",
        inputs=["mse_sum_node", "mse_inv_count"],
        outputs=["mse_loss_scalar"],
        attributes={},
        shape_metadata=(),
    )
    loss_graph.outputs = ["mse_loss_scalar"]

    proven_loss = raise_on_zoo_err(
        upgrade_graph_to_fully_verified(
            loss_graph,
            model_name=f"{fwd_ir.workload}_mse",
            dialect_name=fwd_ir.dialect,
        )
    )
    loss_inputs = dict(fwd_ir.bound_inputs)
    loss_inputs["target_0"] = target_sw
    eval_loss_map = raise_on_zoo_err(
        evaluate_verified_graph(
            proven_loss,
            loss_inputs,
            {"mse_loss_scalar": ()},
        )
    )
    loss_ref = eval_loss_map["mse_loss_scalar"]
    return VerifiedWorkloadIr(
        workload=fwd_ir.workload,
        dialect=fwd_ir.dialect,
        proven_graph=proven_loss,
        bound_inputs=loss_inputs,
        eager_reference_output=loss_ref,
        aot_interpreted_output=loss_ref,
        canonical_op_histogram=dict(fwd_ir.canonical_op_histogram),
    )


def _checkpoint_roundtrip_weight(weight: JaxArray) -> JaxArray:
    """Persist and restore `weight` through `zero_orbax.checkpoint.PyTreeCheckpointer`.

    Args:
        weight: Trained parameter `JaxArray` to persist and restore.

    Returns:
        Restored `JaxArray` verified close to `weight`.
    """
    checkpointer = ocp.PyTreeCheckpointer()
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "multi_frontend_ckpt"
        checkpointer.save(str(ckpt_dir), to_compiler_tensor(weight))
        restored = as_restored_jax(checkpointer.restore(str(ckpt_dir)))
        zero_chex.assert_trees_all_close(weight, restored)
        return restored


def _execute_frontend_ir_training_steps(
    spec: ZooWorkloadDialectSpec,
    fwd_ir: VerifiedWorkloadIr,
    shell: FrontendShellName,
    w1_id: str,
    w2_id: str,
    input_override_sw: SwitcherooTensor | None,
    target_sw: SwitcherooTensor,
    steps: int,
    mode: ExecutionMode,
    use_adam: bool,
) -> tuple[JaxArray, JaxArray, JaxArray]:
    """Run `steps` gradient updates on `(w1_id, w2_id)` in `"eager"` or `"aot"` mode.

    Args:
        spec: Frontend `ZooWorkloadDialectSpec`.
        fwd_ir: Pre-verified forward `VerifiedWorkloadIr` for `spec`.
        shell: Canonical `FrontendShellName`.
        w1_id: Graph parameter identifier for first-layer weights.
        w2_id: Graph parameter identifier for second-layer weights.
        input_override_sw: Optional batch input override `SwitcherooTensor`.
        target_sw: Target `(4, 2)` `SwitcherooTensor`.
        steps: Validated positive step count.
        mode: `"eager"` (with `eager_ir_audit_scope` verification) or `"aot"`.
        use_adam: If `True`, optimize with `zero_optax.adam(0.05)`, else `sgd(0.05)`.

    Returns:
        Tuple `(loss_curve, updated_w1, updated_w2)`.
    """
    if mode == "eager":
        _ = raise_on_zoo_err(run_eager_with_ir_audit(spec))

    base_inputs = dict(fwd_ir.bound_inputs)
    if input_override_sw is not None:
        base_inputs["input_0"] = input_override_sw

    seeded_fwd_ir = VerifiedWorkloadIr(
        workload=fwd_ir.workload,
        dialect=fwd_ir.dialect,
        proven_graph=fwd_ir.proven_graph,
        bound_inputs=base_inputs,
        eager_reference_output=fwd_ir.eager_reference_output,
        aot_interpreted_output=fwd_ir.aot_interpreted_output,
        canonical_op_histogram=fwd_ir.canonical_op_histogram,
    )
    loss_ir = _append_mse_loss_to_verified_ir(seeded_fwd_ir, target_sw)
    bwd_proven = raise_on_zoo_err(
        trace_and_verify_training_grad_ir(
            loss_ir,
            (w1_id, w2_id),
            "mse_loss_scalar",
        )
    )

    w1_cur = JaxArray(loss_ir.bound_inputs[w1_id])
    w2_cur = JaxArray(loss_ir.bound_inputs[w2_id])
    w1_shape = concrete_jax_shape(w1_cur)
    w2_shape = concrete_jax_shape(w2_cur)
    bwd_outs = bwd_proven.graph.outputs
    bwd_shapes = {
        bwd_outs[0]: w1_shape,
        bwd_outs[1]: w2_shape,
    }

    opt_w1 = (
        zero_optax.adam(learning_rate=0.05)
        if use_adam
        else zero_optax.sgd(learning_rate=0.05)
    )
    opt_w2 = (
        zero_optax.adam(learning_rate=0.05)
        if use_adam
        else zero_optax.sgd(learning_rate=0.05)
    )
    state_w1 = opt_w1.init(w1_cur)
    state_w2 = opt_w2.init(w2_cur)

    losses: list[float] = []
    step_inputs = dict(loss_ir.bound_inputs)
    if mode == "eager":
        with EagerExecutionScope(True), eager_ir_audit_scope(max_history=128):
            for _ in range(steps):
                step_inputs[w1_id] = to_compiler_tensor(w1_cur)
                step_inputs[w2_id] = to_compiler_tensor(w2_cur)
                loss_map = raise_on_zoo_err(
                    evaluate_verified_graph(
                        loss_ir.proven_graph,
                        step_inputs,
                        {"mse_loss_scalar": ()},
                    )
                )
                grad_map = raise_on_zoo_err(
                    evaluate_verified_graph(
                        bwd_proven,
                        step_inputs,
                        bwd_shapes,
                    )
                )
                losses.append(scalar_float(loss_map["mse_loss_scalar"]))
                upd_w1, state_w1 = opt_w1.update(
                    grad_map[bwd_outs[0]],
                    state_w1,
                    w1_cur,
                )
                upd_w2, state_w2 = opt_w2.update(
                    grad_map[bwd_outs[1]],
                    state_w2,
                    w2_cur,
                )
                w1_cur = w1_cur + as_restored_jax(upd_w1)
                w2_cur = w2_cur + as_restored_jax(upd_w2)
            observed_steps = get_eager_ir_step_count()
        if observed_steps <= 0:
            raise_zoo_error(
                EagerIrBypassFault(
                    model_name=spec.workload,
                    dialect_name=shell,
                    recorded_ir_steps=observed_steps,
                )
            )
    else:
        for _ in range(steps):
            step_inputs[w1_id] = to_compiler_tensor(w1_cur)
            step_inputs[w2_id] = to_compiler_tensor(w2_cur)
            loss_map = raise_on_zoo_err(
                evaluate_verified_graph(
                    loss_ir.proven_graph,
                    step_inputs,
                    {"mse_loss_scalar": ()},
                )
            )
            grad_map = raise_on_zoo_err(
                evaluate_verified_graph(
                    bwd_proven,
                    step_inputs,
                    bwd_shapes,
                )
            )
            losses.append(scalar_float(loss_map["mse_loss_scalar"]))
            with EagerExecutionScope(True):
                upd_w1, state_w1 = opt_w1.update(
                    grad_map[bwd_outs[0]],
                    state_w1,
                    w1_cur,
                )
                upd_w2, state_w2 = opt_w2.update(
                    grad_map[bwd_outs[1]],
                    state_w2,
                    w2_cur,
                )
                w1_cur = w1_cur + as_restored_jax(upd_w1)
                w2_cur = w2_cur + as_restored_jax(upd_w2)

    with EagerExecutionScope(True):
        loss_arr = as_jax(jnp.asarray(losses))
    return loss_arr, w1_cur, w2_cur


def run_multi_frontend_mlp_training(
    steps: int = 3,
    seed: int = 42,
    mode: ExecutionMode = "eager",
) -> dict[FrontendShellName, tuple[JaxArray, ParamDict]]:
    """Train the canonical 2-layer MLP across all 7 `zero-*` frontends (Eager or AoT).

    Loads synthetic batches via `mock_zero_grain_loader`, traces & differentiates
    each frontend's MLP through `ml-switcheroo-compiler` (`grad_proven` / eager IR),
    updates `(w1, w2)` with `zero_optax.adam(0.05)`, and persists checkpoints via
    `zero_orbax.checkpoint`.

    Args:
        steps: Positive number of Adam training iterations.
        seed: Deterministic integer seed for weights and `zero-grain` batching.
        mode: Execution mode (`"eager"` or `"aot"`).

    Returns:
        Mapping from each `FrontendShellName` to `(loss_curve, canonical_params)`.
    """
    ensure_eager_mode()
    checked_steps = int(raise_on_zoo_err(validate_positive_steps(steps)))
    checked_seed = int(validate_random_seed(seed))
    checked_mode = raise_on_zoo_err(parse_execution_mode(mode))

    canon_w = build_canonical_mlp_weights(seed=checked_seed)
    specs = build_canonical_mlp_specs(seed=checked_seed)
    batches = mock_zero_grain_loader(dataset_size=8, batch_size=4, seed=checked_seed)
    batch_x_sw = to_compiler_tensor(batches[0]["inputs"][:, :2])
    target_sw = to_compiler_tensor(as_jax(jnp.zeros((4, 2))))

    results: dict[FrontendShellName, tuple[JaxArray, ParamDict]] = {}
    for shell in FRONTEND_SHELLS:
        dialect = _SHELL_TO_DIALECT[shell]
        spec = specs[dialect]
        fwd_ir = raise_on_zoo_err(trace_aot_to_verified_ir(spec))
        transposed = shell in ("zero_torch", "zero_mlx")
        exp_w1 = (4, 2) if transposed else (2, 4)
        exp_w2 = (2, 4) if transposed else (4, 2)

        w1_id = ""
        w2_id = ""
        for pid in fwd_ir.proven_graph.graph.inputs:
            if pid.startswith("param_"):
                pshape = concrete_jax_shape(JaxArray(fwd_ir.bound_inputs[pid]))
                if pshape == exp_w1 and not w1_id:
                    w1_id = pid
                elif pshape == exp_w2 and not w2_id:
                    w2_id = pid

        loss_curve, w1_trained, w2_trained = _execute_frontend_ir_training_steps(
            spec=spec,
            fwd_ir=fwd_ir,
            shell=shell,
            w1_id=w1_id,
            w2_id=w2_id,
            input_override_sw=batch_x_sw,
            target_sw=target_sw,
            steps=checked_steps,
            mode=checked_mode,
            use_adam=True,
        )
        with EagerExecutionScope(True):
            w1_canon = as_jax(jnp.transpose(w1_trained)) if transposed else w1_trained
            w2_canon = as_jax(jnp.transpose(w2_trained)) if transposed else w2_trained
            w2_restored = _checkpoint_roundtrip_weight(w2_canon)
            final_params: ParamDict = {
                "w1": w1_canon,
                "b1": canon_w.b1,
                "w2": w2_restored,
                "b2": canon_w.b2,
            }
            zero_chex.assert_tree_all_finite(loss_curve)
            zero_chex.assert_tree_all_finite(final_params)
        results[shell] = (loss_curve, final_params)
    return results


def run_multi_frontend_cnn_training(
    steps: int = 3,
    seed: int = 42,
    mode: ExecutionMode = "eager",
) -> dict[FrontendShellName, tuple[JaxArray, ParamDict]]:
    """Train the canonical `Conv2D` CNN across all 7 `zero-*` frontends (Eager or AoT).

    Differentiates each frontend's spatial `Conv2D` + `BatchNorm` + `ReLU` + `Linear`
    graph wrt both `w1` (`3x3` filter) and `w2` (classifier head) with layout-aligned
    `NCHW`/`OIHW`/`OHWI` <-> `NHWC`/`HWIO` updates and `zero_orbax.checkpoint` saves.

    Args:
        steps: Positive number of SGD training iterations.
        seed: Deterministic integer seed for weights and image inputs.
        mode: Execution mode (`"eager"` or `"aot"`).

    Returns:
        Mapping from each `FrontendShellName` to `(loss_curve, canonical_params)`.
    """
    ensure_eager_mode()
    checked_steps = int(raise_on_zoo_err(validate_positive_steps(steps)))
    checked_seed = int(validate_random_seed(seed))
    checked_mode = raise_on_zoo_err(parse_execution_mode(mode))

    canon_w = build_canonical_cnn_weights(seed=checked_seed)
    specs = build_canonical_cnn_specs(seed=checked_seed)
    target_sw = to_compiler_tensor(as_jax(jnp.zeros((4, 2))))

    results: dict[FrontendShellName, tuple[JaxArray, ParamDict]] = {}
    for shell in FRONTEND_SHELLS:
        dialect = _SHELL_TO_DIALECT[shell]
        spec = specs[dialect]
        fwd_ir = raise_on_zoo_err(trace_aot_to_verified_ir(spec))

        w1_id = ""
        w2_id = ""
        for pid in fwd_ir.proven_graph.graph.inputs:
            if pid.startswith("param_"):
                pshape = concrete_jax_shape(JaxArray(fwd_ir.bound_inputs[pid]))
                if len(pshape) == 4 and not w1_id:
                    w1_id = pid
                elif len(pshape) == 2 and not w2_id:
                    w2_id = pid

        loss_curve, w1_trained, w2_trained = _execute_frontend_ir_training_steps(
            spec=spec,
            fwd_ir=fwd_ir,
            shell=shell,
            w1_id=w1_id,
            w2_id=w2_id,
            input_override_sw=None,
            target_sw=target_sw,
            steps=checked_steps,
            mode=checked_mode,
            use_adam=False,
        )
        with EagerExecutionScope(True):
            if shell == "zero_torch":
                w1_canon = as_jax(jnp.transpose(w1_trained, (2, 3, 1, 0)))
                w2_4d = jnp.reshape(w2_trained, (2, 2, 4, 4))
                w2_canon = as_jax(
                    jnp.reshape(jnp.transpose(w2_4d, (2, 3, 1, 0)), (32, 2))
                )
            elif shell == "zero_mlx":
                w1_canon = as_jax(jnp.transpose(w1_trained, (1, 2, 3, 0)))
                w2_canon = as_jax(jnp.transpose(w2_trained))
            else:
                w1_canon = w1_trained
                w2_canon = w2_trained

            w2_restored = _checkpoint_roundtrip_weight(w2_canon)
            final_params: ParamDict = {
                "w1": w1_canon,
                "b1": canon_w.conv_b,
                "w2": w2_restored,
                "b2": canon_w.fc_b,
            }
            zero_chex.assert_tree_all_finite(loss_curve)
            zero_chex.assert_tree_all_finite(final_params)
        results[shell] = (loss_curve, final_params)
    return results


__all__ = [
    "run_multi_frontend_cnn_training",
    "run_multi_frontend_mlp_training",
    "t_mnist_edge_cases",
    "train_mnist_cnn",
    "train_mnist_mlp",
    "verify_deterministic_training",
]
