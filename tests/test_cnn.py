"""Direct eager execution tests for the 8-dialect 2-D CNN model suite."""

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

from zero_zoo.cnn import (
    CNN_SEMANTIC_CONTRACT,
    ZeroFlaxLinenCNN,
    ZeroFlaxNNXCNN,
    ZeroKerasCNN,
    ZeroMlxCNN,
    ZeroPaxCNN,
    ZeroPyTorchCNN,
    ZeroTensorFlowCNN,
    _jax_cnn_forward,
    build_cnn_archive,
    build_cnn_suite,
)


@pytest.mark.torch
def test_pytorch_cnn_forward() -> None:
    """Verify `ZeroPyTorchCNN` (`NCHW`) eval-mode forward shape and suite setup."""
    model = ZeroPyTorchCNN()
    model.eval()
    out = model(zero_torch.ones((4, 1, 4, 4)))
    assert out.shape == (4, 2)
    suite = build_cnn_suite(seed=13)
    assert suite.workload == "cnn"
    assert suite.semantic_contract == CNN_SEMANTIC_CONTRACT


@pytest.mark.tf
def test_keras_and_tensorflow_cnn_forward() -> None:
    """Verify `ZeroKerasCNN` and `ZeroTensorFlowCNN` (`NHWC`) forward shapes."""
    k_mod = ZeroKerasCNN()
    out_k = k_mod(zero_keras.ops.ones((4, 4, 4, 1)))
    assert zero_keras.ops.shape(out_k) == (4, 2)

    tf_mod = ZeroTensorFlowCNN()
    out_tf = tf_mod(ztf.ones((4, 4, 4, 1)))
    assert out_tf.shape == (4, 2)


@pytest.mark.jax
def test_flax_and_jax_cnn_forward() -> None:
    """Verify `ZeroFlaxNNXCNN`, `ZeroFlaxLinenCNN`, and `_jax_cnn_forward`."""
    x = jnp.ones((4, 4, 4, 1))
    nnx_mod = ZeroFlaxNNXCNN(rngs=nnx.Rngs(0))
    assert nnx_mod(x).shape == (4, 2)

    linen_mod = ZeroFlaxLinenCNN()
    variables = linen_mod.init(random.PRNGKey(0), x)
    out_linen = linen_mod.apply(variables, x)
    assert isinstance(out_linen, jnp.ndarray)
    assert out_linen.shape == (4, 2)

    params = {
        "conv_w": jnp.ones((3, 3, 1, 2)),
        "conv_b": jnp.zeros((2,)),
        "bn_scale": jnp.ones((2,)),
        "bn_bias": jnp.zeros((2,)),
        "bn_mean": jnp.zeros((2,)),
        "bn_var": jnp.ones((2,)),
        "fc_w": jnp.ones((32, 2)),
        "fc_b": jnp.zeros((2,)),
    }
    assert _jax_cnn_forward(params, x).shape == (4, 2)


@pytest.mark.mlx
def test_mlx_cnn_forward() -> None:
    """Verify `ZeroMlxCNN` (`NHWC`) eval-mode forward shape."""
    model = ZeroMlxCNN()
    model.eval()
    out = model(zmx.ones((4, 4, 4, 1)))
    assert out.shape == (4, 2)


@pytest.mark.pax
def test_pax_cnn_forward_and_archive() -> None:
    """Verify `ZeroPaxCNN` (`NHWC`) eval-mode forward shape and archive keys."""
    archive = build_cnn_archive(seed=9)
    assert "conv_w" in archive.to_dict()
    pax_mod = ZeroPaxCNN().eval()
    out = pax_mod(PaxTensor([1.0] * 64, (4, 4, 4, 1)))
    assert out.shape == (4, 2)
