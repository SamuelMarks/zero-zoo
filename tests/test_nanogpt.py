"""Direct eager execution tests for the 8-dialect causal NanoGPT model suite."""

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

from zero_zoo.nanogpt import (
    NANOGPT_SEMANTIC_CONTRACT,
    ZeroFlaxLinenNanoGPT,
    ZeroFlaxNNXNanoGPT,
    ZeroKerasNanoGPT,
    ZeroMlxNanoGPT,
    ZeroPaxNanoGPT,
    ZeroPyTorchNanoGPT,
    ZeroTensorFlowNanoGPT,
    _jax_nanogpt_forward,
    build_nanogpt_archive,
    build_nanogpt_suite,
)


@pytest.mark.torch
def test_pytorch_nanogpt_forward() -> None:
    """Verify `ZeroPyTorchNanoGPT` forward shape and suite construction."""
    model = ZeroPyTorchNanoGPT()
    model.eval()
    tok = zero_torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=zero_torch.int32)
    assert model(tok).shape == (2, 5, 10)
    suite = build_nanogpt_suite(seed=19)
    assert suite.workload == "nanogpt"
    assert suite.semantic_contract == NANOGPT_SEMANTIC_CONTRACT


@pytest.mark.tf
def test_keras_and_tensorflow_nanogpt_forward() -> None:
    """Verify `ZeroKerasNanoGPT` and `ZeroTensorFlowNanoGPT` forward shapes."""
    k_mod = ZeroKerasNanoGPT()
    x_k = zero_keras.ops.convert_to_tensor(
        [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype="int32"
    )
    assert zero_keras.ops.shape(k_mod(x_k)) == (2, 5, 10)

    tf_mod = ZeroTensorFlowNanoGPT()
    x_tf = ztf.constant([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=ztf.int32)
    assert tf_mod(x_tf).shape == (2, 5, 10)


@pytest.mark.jax
def test_flax_and_jax_nanogpt_forward() -> None:
    """Verify Flax NNX, Flax Linen, and `_jax_nanogpt_forward` shapes."""
    tok = jnp.asarray([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=jnp.int32)
    nnx_mod = ZeroFlaxNNXNanoGPT(rngs=nnx.Rngs(0))
    assert nnx_mod(tok).shape == (2, 5, 10)

    linen_mod = ZeroFlaxLinenNanoGPT()
    variables = linen_mod.init(random.PRNGKey(0), tok)
    out_linen = linen_mod.apply(variables, tok)
    assert isinstance(out_linen, jnp.ndarray)
    assert out_linen.shape == (2, 5, 10)

    params = {
        "emb": jnp.ones((10, 4)),
        "wq": jnp.ones((4, 4)),
        "wk": jnp.ones((4, 4)),
        "wv": jnp.ones((4, 4)),
        "wo": jnp.ones((4, 4)),
        "ln_scale": jnp.ones((4,)),
        "ln_bias": jnp.zeros((4,)),
        "w_head": jnp.ones((4, 10)),
        "b_head": jnp.zeros((10,)),
    }
    assert _jax_nanogpt_forward(params, tok).shape == (2, 5, 10)


@pytest.mark.mlx
def test_mlx_nanogpt_forward() -> None:
    """Verify `ZeroMlxNanoGPT` forward shape."""
    model = ZeroMlxNanoGPT()
    model.eval()
    tok = zmx.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=zmx.int32)
    assert model(tok).shape == (2, 5, 10)


@pytest.mark.pax
def test_pax_nanogpt_forward_and_archive() -> None:
    """Verify `ZeroPaxNanoGPT` forward shape and archive keys."""
    archive = build_nanogpt_archive(seed=5)
    assert "wq" in archive.to_dict()
    pax_mod = ZeroPaxNanoGPT().eval()
    tok = PaxTensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], (2, 5))
    assert pax_mod(tok).shape == (2, 5, 10)
