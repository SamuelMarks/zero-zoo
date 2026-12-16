"""Tests for MNIST training loops and 7-frontend Eager/AoT IR determinism."""

from __future__ import annotations

import pytest
import zero_jax.numpy as jnp

from tests.backends._harness import get_cached_verified_ir, get_cached_workload_specs
from zero_zoo._algebra import FRONTEND_SHELLS
from zero_zoo._types import as_jax, to_compiler_tensor
from zero_zoo.matrix_runner import check_equivalence
from zero_zoo.mnist import (
    _execute_frontend_ir_training_steps,
    run_multi_frontend_cnn_training,
    run_multi_frontend_mlp_training,
    t_mnist_edge_cases,
    train_mnist_cnn,
    train_mnist_mlp,
    verify_deterministic_training,
)


def test_mnist() -> None:
    """Test MNIST MLP training, CNN training, edge cases, and determinism."""
    assert train_mnist_mlp()
    assert train_mnist_cnn()
    assert t_mnist_edge_cases()
    assert verify_deterministic_training()

    mlp_spec = get_cached_workload_specs("mlp")["zero_jax"]
    mlp_ir = get_cached_verified_ir("mlp", "zero_jax")
    param_ids = [
        pid for pid in mlp_ir.proven_graph.graph.inputs if pid.startswith("param_")
    ]
    target_sw = to_compiler_tensor(as_jax(jnp.zeros((4, 2))))
    with pytest.raises(RuntimeError, match="recorded 0 IR steps"):
        _execute_frontend_ir_training_steps(
            spec=mlp_spec,
            fwd_ir=mlp_ir,
            shell="zero_jax",
            w1_id=param_ids[0],
            w2_id=param_ids[-2],
            input_override_sw=None,
            target_sw=target_sw,
            steps=0,
            mode="eager",
            use_adam=False,
        )


def test_multi_frontend_mlp_and_cnn_eager_vs_aot_training() -> None:
    """Verify all 7 `zero-*` frontends match across Eager and AoT MLP/CNN training."""
    mlp_eager = run_multi_frontend_mlp_training(steps=2, seed=42, mode="eager")
    mlp_aot = run_multi_frontend_mlp_training(steps=2, seed=42, mode="aot")
    assert tuple(mlp_eager.keys()) == FRONTEND_SHELLS
    assert tuple(mlp_aot.keys()) == FRONTEND_SHELLS
    anchor_mlp_loss, anchor_mlp_params = mlp_eager["zero_flax"]
    for shell in FRONTEND_SHELLS:
        e_loss, e_params = mlp_eager[shell]
        a_loss, a_params = mlp_aot[shell]
        assert check_equivalence(anchor_mlp_loss, e_loss, rtol=1e-4, atol=1e-4)
        assert check_equivalence(e_loss, a_loss, rtol=1e-4, atol=1e-4)
        assert check_equivalence(anchor_mlp_params["w1"], e_params["w1"])
        assert check_equivalence(e_params["w2"], a_params["w2"])

    cnn_eager = run_multi_frontend_cnn_training(steps=2, seed=42, mode="eager")
    cnn_aot = run_multi_frontend_cnn_training(steps=2, seed=42, mode="aot")
    assert tuple(cnn_eager.keys()) == FRONTEND_SHELLS
    assert tuple(cnn_aot.keys()) == FRONTEND_SHELLS
    anchor_cnn_loss, anchor_cnn_params = cnn_eager["zero_flax"]
    for shell in FRONTEND_SHELLS:
        ce_loss, ce_params = cnn_eager[shell]
        ca_loss, ca_params = cnn_aot[shell]
        assert check_equivalence(anchor_cnn_loss, ce_loss, rtol=1e-4, atol=1e-4)
        assert check_equivalence(ce_loss, ca_loss, rtol=1e-4, atol=1e-4)
        assert check_equivalence(
            anchor_cnn_params["w1"],
            ce_params["w1"],
            rtol=1e-4,
            atol=1e-4,
        )
        assert check_equivalence(
            ce_params["w2"],
            ca_params["w2"],
            rtol=1e-4,
            atol=1e-4,
        )
