"""Reverse-mode `grad_proven` and `zero-{grain,optax,orbax,chex}` training tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import zero_chex
import zero_grain
import zero_jax
import zero_jax.numpy as jnp
import zero_optax
import zero_orbax.checkpoint as ocp
from ml_switcheroo_compiler.verification import extract_tensor_floats
from ml_switcheroo_ir.validation.grounding import audit_graph_grounding
from zero_jax._algebra import ZERO_JAX_DIALECT_CONTRACT
from zero_jax.numpy import ndarray as JaxArray

from tests.backends._harness import (
    get_cached_aligned_bundles,
    get_cached_verified_bundle,
)
from zero_zoo import (
    ALL_DIALECTS,
    unwrap_or_raise_compiler,
    unwrap_or_raise_zoo,
    verify_zoo_grad,
)


@pytest.mark.ir_sanity
def test_grad_proven_grounding_and_fd_parity_across_all_8_mlp_dialects() -> None:
    """Verify `verify_zoo_grad` across all 8 MLP dialects and on CNN."""
    mlp_bundles = get_cached_aligned_bundles("mlp")
    for dialect in ALL_DIALECTS:
        report = unwrap_or_raise_zoo(verify_zoo_grad(mlp_bundles[dialect]))
        assert report.workload == "mlp"
        assert report.dialect == dialect
        assert report.verdict.matched is True
        assert len(report.wrt_ids) >= 1
        bwd_grounding = audit_graph_grounding(report.grad_proven_graph.graph)
        assert bwd_grounding.hallucination_score == 0.0

    cnn_bundle = get_cached_verified_bundle("cnn", "zero_torch")
    cnn_grad = unwrap_or_raise_zoo(verify_zoo_grad(cnn_bundle))
    assert cnn_grad.verdict.matched is True
    assert (
        audit_graph_grounding(cnn_grad.grad_proven_graph.graph).hallucination_score
        == 0.0
    )


@pytest.mark.jax
def test_end_to_end_grain_optax_orbax_chex_training_and_checkpoint_roundtrip() -> None:
    """Train an MLP via `zero_grain` + `zero_optax` and save via `zero_orbax`."""
    loader = zero_grain.synthetic_batch_loader(
        num_records=16,
        batch_size=4,
        input_shape=(2,),
        target_shape=(2,),
        seed=42,
    )
    params: dict[str, JaxArray] = {
        "w1": jnp.asarray([[0.4, -0.3, 0.2, 0.5], [-0.2, 0.6, -0.4, 0.3]]),
        "b1": jnp.zeros((4,)),
        "w2": jnp.asarray([[0.5, -0.2], [-0.3, 0.4], [0.2, 0.5], [-0.4, 0.3]]),
        "b2": jnp.zeros((2,)),
    }
    optimizer = zero_optax.adam(learning_rate=0.05)
    opt_state = optimizer.init(params)

    batches = list(loader)
    assert len(batches) == 4
    fixed_x = batches[0]["inputs"]
    fixed_y = batches[0]["targets"]

    def loss_fn(cur_params: dict[str, JaxArray]) -> JaxArray:
        """Compute scalar MSE training loss on `(fixed_x, fixed_y)`.

        Args:
            cur_params: Dictionary of trainable MLP `JaxArray` parameters.

        Returns:
            Scalar MSE loss `JaxArray`.
        """
        hidden = zero_jax.nn.relu(
            jnp.matmul(fixed_x, cur_params["w1"]) + cur_params["b1"]
        )
        preds = jnp.matmul(hidden, cur_params["w2"]) + cur_params["b2"]
        diff = preds - fixed_y
        return jnp.mean(diff * diff)

    grad_step = zero_jax.value_and_grad(loss_fn)
    losses: list[float] = []
    for _ in range(6):
        loss_val, grads = grad_step(params)
        zero_chex.assert_tree_all_finite(grads)
        loss_sw = unwrap_or_raise_compiler(
            ZERO_JAX_DIALECT_CONTRACT.tensor_iso.to_target(loss_val),
            workload="mlp",
            dialect_or_backend="zero_jax",
        )
        losses.append(extract_tensor_floats(loss_sw)[0])
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = zero_optax.apply_updates(params, updates)

    assert losses[-1] < losses[0]
    zero_chex.assert_tree_all_finite(params)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "mlp_ckpt"
        checkpointer = ocp.PyTreeCheckpointer()
        checkpointer.save(ckpt_dir, params)
        restored = checkpointer.restore(ckpt_dir, item=params)
        zero_chex.assert_trees_all_close(restored, params, rtol=1e-6, atol=1e-6)
