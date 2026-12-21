"""Direct eager execution tests for the 8-dialect MLP model suite."""

from __future__ import annotations

import pytest
import zero_jax.numpy as jnp
import zero_keras
import zero_mlx as zmx
import zero_tensorflow as ztf
import zero_torch
from zero_flax import nnx
from zero_jax import random
from zero_pax.types import Tensor as PaxTensor

from zero_zoo.mlp import (
    MLP_SEMANTIC_CONTRACT,
    ZeroFlaxLinenMLP,
    ZeroFlaxNNXMLP,
    ZeroKerasMLP,
    ZeroMlxMLP,
    ZeroPaxMLP,
    ZeroPyTorchMLP,
    ZeroTensorFlowMLP,
    _jax_mlp_forward,
    build_mlp_archive,
    build_mlp_suite,
)


@pytest.mark.torch
def test_pytorch_mlp_forward() -> None:
    """Verify `ZeroPyTorchMLP` eval-mode forward shape and suite hydration."""
    model = ZeroPyTorchMLP()
    model.eval()
    x = zero_torch.tensor([[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5], [2.0, -2.0]])
    out = model(x)
    assert out.shape == (4, 2)
    suite = build_mlp_suite(seed=11)
    assert suite.workload == "mlp"
    assert suite.semantic_contract == MLP_SEMANTIC_CONTRACT


@pytest.mark.tf
def test_keras_and_tensorflow_mlp_forward() -> None:
    """Verify `ZeroKerasMLP` and `ZeroTensorFlowMLP` eval-mode forward shapes."""
    k_mod = ZeroKerasMLP()
    x_k = zero_keras.ops.ones((4, 2))
    out_k = k_mod(x_k)
    assert zero_keras.ops.shape(out_k) == (4, 2)

    tf_mod = ZeroTensorFlowMLP()
    out_tf = tf_mod(ztf.ones((4, 2)))
    assert out_tf.shape == (4, 2)


@pytest.mark.jax
def test_flax_and_jax_mlp_forward() -> None:
    """Verify `ZeroFlaxNNXMLP`, `ZeroFlaxLinenMLP`, and `_jax_mlp_forward`."""
    x = jnp.ones((4, 2))
    nnx_mod = ZeroFlaxNNXMLP(rngs=nnx.Rngs(0))
    assert nnx_mod(x).shape == (4, 2)

    linen_mod = ZeroFlaxLinenMLP()
    variables = linen_mod.init(random.PRNGKey(0), x)
    out_linen = linen_mod.apply(variables, x)
    assert isinstance(out_linen, jnp.ndarray)
    assert out_linen.shape == (4, 2)

    params = {
        "w1": jnp.ones((2, 4)),
        "b1": jnp.zeros((4,)),
        "bn_scale": jnp.ones((4,)),
        "bn_bias": jnp.zeros((4,)),
        "bn_mean": jnp.zeros((4,)),
        "bn_var": jnp.ones((4,)),
        "w2": jnp.ones((4, 2)),
        "b2": jnp.zeros((2,)),
    }
    assert _jax_mlp_forward(params, x).shape == (4, 2)


@pytest.mark.mlx
def test_mlx_mlp_forward() -> None:
    """Verify `ZeroMlxMLP` eval-mode forward shape."""
    model = ZeroMlxMLP()
    model.eval()
    out = model(zmx.ones((4, 2)))
    assert out.shape == (4, 2)


@pytest.mark.pax
def test_pax_mlp_forward_and_archive() -> None:
    """Verify `ZeroPaxMLP` eval-mode forward shape and archive keys."""
    archive = build_mlp_archive(seed=7)
    assert "bn_var" in archive.to_dict()
    pax_mod = ZeroPaxMLP().eval()
    out = pax_mod(PaxTensor([1.0] * 8, (4, 2)))
    assert out.shape == (4, 2)
