"""Direct eager execution tests for the 8-dialect Gemma 4 decoder block suite."""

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

from zero_zoo.gemma import (
    GEMMA4_SEMANTIC_CONTRACT,
    ZeroFlaxLinenGemma4,
    ZeroFlaxNNXGemma4,
    ZeroKerasGemma4,
    ZeroMlxGemma4,
    ZeroPaxGemma4,
    ZeroPyTorchGemma4,
    ZeroTensorFlowGemma4,
    _jax_gemma4_forward,
    build_gemma4_archive,
    build_gemma4_suite,
)


@pytest.mark.torch
def test_pytorch_gemma4_forward() -> None:
    """Verify `ZeroPyTorchGemma4` forward shape and suite construction."""
    model = ZeroPyTorchGemma4()
    model.eval()
    tok = zero_torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=zero_torch.int32)
    assert model(tok).shape == (2, 4, 32)
    suite = build_gemma4_suite(seed=23)
    assert suite.workload == "gemma4"
    assert suite.semantic_contract == GEMMA4_SEMANTIC_CONTRACT


@pytest.mark.tf
def test_keras_and_tensorflow_gemma4_forward() -> None:
    """Verify `ZeroKerasGemma4` and `ZeroTensorFlowGemma4` forward shapes."""
    k_mod = ZeroKerasGemma4()
    x_k = zero_keras.ops.convert_to_tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype="int32")
    assert zero_keras.ops.shape(k_mod(x_k)) == (2, 4, 32)

    tf_mod = ZeroTensorFlowGemma4()
    x_tf = ztf.constant([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=ztf.int32)
    assert tf_mod(x_tf).shape == (2, 4, 32)


@pytest.mark.jax
def test_flax_and_jax_gemma4_forward() -> None:
    """Verify `ZeroFlaxNNXGemma4`, `ZeroFlaxLinenGemma4`, and `_jax_gemma4_forward`."""
    tok = jnp.asarray([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.int32)
    nnx_mod = ZeroFlaxNNXGemma4(rngs=nnx.Rngs(0))
    assert nnx_mod(tok).shape == (2, 4, 32)

    linen_mod = ZeroFlaxLinenGemma4()
    variables = linen_mod.init(random.PRNGKey(0), tok)
    out_linen = linen_mod.apply(variables, tok)
    assert isinstance(out_linen, jnp.ndarray)
    assert out_linen.shape == (2, 4, 32)

    params = {
        "emb": jnp.ones((32, 16)),
        "norm1_scale": jnp.zeros((16,)),
        "wq": jnp.ones((16, 16)),
        "wk": jnp.ones((16, 8)),
        "wv": jnp.ones((16, 8)),
        "wo": jnp.ones((16, 16)),
        "norm2_scale": jnp.zeros((16,)),
        "w_gate": jnp.ones((16, 32)),
        "w_up": jnp.ones((16, 32)),
        "w_down": jnp.ones((32, 16)),
        "w_lm": jnp.ones((16, 32)),
    }
    assert _jax_gemma4_forward(params, tok).shape == (2, 4, 32)


@pytest.mark.mlx
def test_mlx_gemma4_forward() -> None:
    """Verify `ZeroMlxGemma4` forward shape."""
    model = ZeroMlxGemma4()
    model.eval()
    tok = zmx.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=zmx.int32)
    assert model(tok).shape == (2, 4, 32)


@pytest.mark.pax
def test_pax_gemma4_forward_and_archive() -> None:
    """Verify `ZeroPaxGemma4` forward shape and archive keys."""
    archive = build_gemma4_archive(seed=3)
    assert "w_gate" in archive.to_dict()
    pax_mod = ZeroPaxGemma4().eval()
    tok = PaxTensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], (2, 4))
    assert pax_mod(tok).shape == (2, 4, 32)
