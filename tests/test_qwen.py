"""Direct eager execution tests for the 8-dialect Qwen 3 decoder block suite."""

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

from zero_zoo.qwen import (
    QWEN3_SEMANTIC_CONTRACT,
    ZeroFlaxLinenQwen3,
    ZeroFlaxNNXQwen3,
    ZeroKerasQwen3,
    ZeroMlxQwen3,
    ZeroPaxQwen3,
    ZeroPyTorchQwen3,
    ZeroTensorFlowQwen3,
    _jax_qwen3_forward,
    build_qwen3_archive,
    build_qwen3_suite,
)


@pytest.mark.torch
def test_pytorch_qwen3_forward() -> None:
    """Verify `ZeroPyTorchQwen3` forward shape and suite construction."""
    model = ZeroPyTorchQwen3()
    model.eval()
    tok = zero_torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=zero_torch.int32)
    assert model(tok).shape == (2, 4, 32)
    suite = build_qwen3_suite(seed=29)
    assert suite.workload == "qwen3"
    assert suite.semantic_contract == QWEN3_SEMANTIC_CONTRACT


@pytest.mark.tf
def test_keras_and_tensorflow_qwen3_forward() -> None:
    """Verify `ZeroKerasQwen3` and `ZeroTensorFlowQwen3` forward shapes."""
    k_mod = ZeroKerasQwen3()
    x_k = zero_keras.ops.convert_to_tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype="int32")
    assert zero_keras.ops.shape(k_mod(x_k)) == (2, 4, 32)

    tf_mod = ZeroTensorFlowQwen3()
    x_tf = ztf.constant([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=ztf.int32)
    assert tf_mod(x_tf).shape == (2, 4, 32)


@pytest.mark.jax
def test_flax_and_jax_qwen3_forward() -> None:
    """Verify `ZeroFlaxNNXQwen3`, `ZeroFlaxLinenQwen3`, and `_jax_qwen3_forward`."""
    tok = jnp.asarray([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.int32)
    nnx_mod = ZeroFlaxNNXQwen3(rngs=nnx.Rngs(0))
    assert nnx_mod(tok).shape == (2, 4, 32)

    linen_mod = ZeroFlaxLinenQwen3()
    variables = linen_mod.init(random.PRNGKey(0), tok)
    out_linen = linen_mod.apply(variables, tok)
    assert isinstance(out_linen, jnp.ndarray)
    assert out_linen.shape == (2, 4, 32)

    params = {
        "emb": jnp.ones((32, 16)),
        "norm1_scale": jnp.ones((16,)),
        "wq": jnp.ones((16, 16)),
        "wk": jnp.ones((16, 8)),
        "wv": jnp.ones((16, 8)),
        "wo": jnp.ones((16, 16)),
        "q_norm_scale": jnp.ones((4,)),
        "k_norm_scale": jnp.ones((4,)),
        "norm2_scale": jnp.ones((16,)),
        "w_gate": jnp.ones((16, 32)),
        "w_up": jnp.ones((16, 32)),
        "w_down": jnp.ones((32, 16)),
        "w_lm": jnp.ones((16, 32)),
    }
    assert _jax_qwen3_forward(params, tok).shape == (2, 4, 32)


@pytest.mark.mlx
def test_mlx_qwen3_forward() -> None:
    """Verify `ZeroMlxQwen3` forward shape."""
    model = ZeroMlxQwen3()
    model.eval()
    tok = zmx.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=zmx.int32)
    assert model(tok).shape == (2, 4, 32)


@pytest.mark.pax
def test_pax_qwen3_forward_and_archive() -> None:
    """Verify `ZeroPaxQwen3` forward shape and archive keys."""
    archive = build_qwen3_archive(seed=11)
    assert "q_norm_scale" in archive.to_dict()
    pax_mod = ZeroPaxQwen3().eval()
    tok = PaxTensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], (2, 4))
    assert pax_mod(tok).shape == (2, 4, 32)
