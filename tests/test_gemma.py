"""Tests for Gemma 4 architectures and weight serialization."""

from __future__ import annotations

import zero_jax.numpy as jnp
import zero_keras
import zero_mlx as zmx
import zero_tensorflow as ztf
import zero_torch
from zero_flax import nnx
from zero_jax import random
from zero_pax.types import Tensor as PaxTensor

from zero_zoo._types import as_jax
from zero_zoo.gemma import (
    Gemma4Config,
    ZeroGemma4Block,
    ZeroPaxGemma4Block,
    _build_jax_pure_gemma4_module,
    _dim_to_int,
    build_canonical_gemma4_weights,
    get_gemma4_native,
    get_gemma4_zero,
    get_zero_flax_linen_gemma4,
    get_zero_jax_gemma4,
    get_zero_keras_gemma4,
    get_zero_mlx_gemma4,
    get_zero_pax_gemma4,
    get_zero_pytorch_gemma4,
    get_zero_tensorflow_gemma4,
    load_gemma4_weights,
    t_gemma4_edge_cases,
    t_gemma4_inference,
)


def test_gemma() -> None:
    """Test Gemma 4 models, checkpoint loading, inference, and edge cases."""
    assert get_gemma4_native()
    assert get_gemma4_zero()
    assert load_gemma4_weights()
    assert t_gemma4_inference()
    assert t_gemma4_edge_cases()


def test_gemma_dialect_getters_and_mha_configs() -> None:
    """Test all 8 Gemma 4 dialect getters under MHA (`repeats=1`) and GQA (`kv>1`)."""
    assert _dim_to_int("B", 3) == 3
    mha_cfg = Gemma4Config(num_heads=2, num_kv_heads=2)
    tokens_jax = as_jax(jnp.asarray([[0, 1, 2, 3]], dtype=jnp.int32))

    nnx_mha = ZeroGemma4Block(mha_cfg, rngs=nnx.Rngs(0))
    assert nnx_mha(tokens_jax).shape == (1, 4, mha_cfg.vocab_size)

    linen_mha = get_zero_flax_linen_gemma4(mha_cfg)
    assert linen_mha(tokens_jax).shape == (1, 4, mha_cfg.vocab_size)

    init_fn, fwd_fn = get_zero_jax_gemma4(mha_cfg)
    jax_p = init_fn(as_jax(random.PRNGKey(0)))
    assert fwd_fn(jax_p, tokens_jax).shape == (1, 4, mha_cfg.vocab_size)

    pax_mha = get_zero_pax_gemma4(mha_cfg)
    pax_tokens = PaxTensor([0.0, 1.0, 2.0, 3.0], (1, 4))
    assert pax_mha(pax_tokens).shape == (1, 4, mha_cfg.vocab_size)
    assert ZeroPaxGemma4Block()(pax_tokens).shape == (1, 4, 32)

    keras_mha = get_zero_keras_gemma4(mha_cfg)
    assert keras_mha(zero_keras.ops.zeros((1, 4), dtype="int32")) is not None
    assert keras_mha(None) is not None
    assert keras_mha([zero_keras.ops.zeros((1, 4), dtype="int32")]) is not None
    gqa_multi_kv = Gemma4Config(num_heads=4, num_kv_heads=2)
    assert get_zero_keras_gemma4(gqa_multi_kv) is not None

    mlx_mha = get_zero_mlx_gemma4(mha_cfg)
    assert mlx_mha(zmx.zeros((1, 4), dtype=zmx.int32)).shape == (
        1,
        4,
        mha_cfg.vocab_size,
    )

    pt_mha = get_zero_pytorch_gemma4(mha_cfg)
    assert pt_mha(zero_torch.tensor([[0, 1, 2, 3]])).shape == (
        1,
        4,
        mha_cfg.vocab_size,
    )

    tf_mha = get_zero_tensorflow_gemma4(mha_cfg)
    assert tf_mha(ztf.zeros((1, 4), dtype="int32")).shape == (
        1,
        4,
        mha_cfg.vocab_size,
    )

    pure_g = _build_jax_pure_gemma4_module(
        build_canonical_gemma4_weights(),
        Gemma4Config(),
    )
    assert pure_g.forward_fn([], {}, ()).is_err()
