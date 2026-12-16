"""Tests for Qwen 3 architectures and weight serialization."""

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
from zero_zoo.qwen import (
    Qwen3Config,
    ZeroPaxQwen3Block,
    ZeroQwen3Block,
    _build_jax_pure_qwen3_module,
    _qwen_dim_to_int,
    build_canonical_qwen3_weights,
    get_qwen3_native,
    get_qwen3_zero,
    get_zero_flax_linen_qwen3,
    get_zero_jax_qwen3,
    get_zero_keras_qwen3,
    get_zero_mlx_qwen3,
    get_zero_pax_qwen3,
    get_zero_pytorch_qwen3,
    get_zero_tensorflow_qwen3,
    load_qwen3_weights,
    t_qwen3_edge_cases,
    t_qwen3_inference,
)


def test_qwen() -> None:
    """Test Qwen 3 native/zero models, checkpoint loading, inference, and edge cases."""
    assert get_qwen3_native()
    assert get_qwen3_zero()
    assert load_qwen3_weights()
    assert t_qwen3_inference()
    assert t_qwen3_edge_cases()


def test_qwen_dialect_getters_and_mha_configs() -> None:
    """Test all 8 Qwen 3 dialect getters under MHA (`repeats=1`) and GQA (`kv>1`)."""
    assert _qwen_dim_to_int("B", 3) == 3
    mha_cfg = Qwen3Config(num_heads=2, num_kv_heads=2)
    tokens_jax = as_jax(jnp.asarray([[0, 1, 2, 3]], dtype=jnp.int32))

    nnx_mha = ZeroQwen3Block(mha_cfg, rngs=nnx.Rngs(0))
    assert nnx_mha(tokens_jax).shape == (1, 4, mha_cfg.vocab_size)

    linen_mha = get_zero_flax_linen_qwen3(mha_cfg)
    assert linen_mha(tokens_jax).shape == (1, 4, mha_cfg.vocab_size)

    init_fn, fwd_fn = get_zero_jax_qwen3(mha_cfg)
    jax_p = init_fn(as_jax(random.PRNGKey(0)))
    assert fwd_fn(jax_p, tokens_jax).shape == (1, 4, mha_cfg.vocab_size)

    pax_mha = get_zero_pax_qwen3(mha_cfg)
    pax_tokens = PaxTensor([0.0, 1.0, 2.0, 3.0], (1, 4))
    assert pax_mha(pax_tokens).shape == (1, 4, mha_cfg.vocab_size)
    assert ZeroPaxQwen3Block()(pax_tokens).shape == (1, 4, 32)

    keras_mha = get_zero_keras_qwen3(mha_cfg)
    assert keras_mha(zero_keras.ops.zeros((1, 4), dtype="int32")) is not None
    assert keras_mha(None) is not None
    assert keras_mha([zero_keras.ops.zeros((1, 4), dtype="int32")]) is not None
    gqa_multi_kv = Qwen3Config(num_heads=4, num_kv_heads=2)
    assert get_zero_keras_qwen3(gqa_multi_kv) is not None

    mlx_mha = get_zero_mlx_qwen3(mha_cfg)
    assert mlx_mha(zmx.zeros((1, 4), dtype=zmx.int32)).shape == (
        1,
        4,
        mha_cfg.vocab_size,
    )

    pt_mha = get_zero_pytorch_qwen3(mha_cfg)
    assert pt_mha(zero_torch.tensor([[0, 1, 2, 3]])).shape == (
        1,
        4,
        mha_cfg.vocab_size,
    )

    tf_mha = get_zero_tensorflow_qwen3(mha_cfg)
    assert tf_mha(ztf.zeros((1, 4), dtype="int32")).shape == (
        1,
        4,
        mha_cfg.vocab_size,
    )

    pure_q = _build_jax_pure_qwen3_module(
        build_canonical_qwen3_weights(),
        Qwen3Config(),
    )
    assert pure_q.forward_fn([], {}, ()).is_err()
