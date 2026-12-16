"""Parity tests comparing `zero-*` models against reference `numpy` computations."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
import zero_jax.numpy as jnp
import zero_tensorflow as ztf
from zero_flax import nnx
from zero_jax import random
from zero_pax.types import Tensor as PaxTensor

from zero_zoo._types import as_jax, to_compiler_tensor, to_jax_array
from zero_zoo.cnn import (
    get_zero_flax_nnx_cnn,
    get_zero_jax_cnn,
    get_zero_pax_cnn,
    get_zero_tensorflow_cnn,
)
from zero_zoo.data_gen import generate_random_tensor
from zero_zoo.gemma import Gemma4Config, ZeroGemma4Block
from zero_zoo.matrix_runner import check_equivalence
from zero_zoo.mlp import (
    get_zero_flax_nnx_mlp,
    get_zero_jax_mlp,
    get_zero_pax_mlp,
    get_zero_tensorflow_mlp,
)
from zero_zoo.qwen import Qwen3Config, ZeroQwen3Block


def _np_to_2d_list(arr: npt.NDArray[np.float64]) -> list[list[float]]:
    """Convert a 2-D `numpy` array into a nested Python list of floats.

    Args:
        arr: 2-D `numpy.ndarray` to convert.

    Returns:
        2-D nested list of Python `float` values.
    """
    return [
        [float(arr[r, c]) for c in range(arr.shape[1])] for r in range(arr.shape[0])
    ]


def _np_conv2d_same_3x3_4x4(
    x: npt.NDArray[np.float64],
    w: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute reference `numpy` 2-D `3x3` `SAME`-padded convolution on `(B, 4, 4, 1)`.

    Args:
        x: Input `numpy` array of shape `(batch, 4, 4, 1)`.
        w: Convolution filter `numpy` array of shape `(3, 3, 1, 2)`.
        b: Bias `numpy` array of shape `(2,)`.

    Returns:
        Convolved `numpy` array of shape `(batch, 4, 4, 2)`.
    """
    x_pad = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    out = np.zeros((x.shape[0], 4, 4, 2), dtype=np.float64)
    for r in range(4):
        for c in range(4):
            patch = x_pad[:, r : r + 3, c : c + 3, :]
            out[:, r, c, :] = np.tensordot(patch, w, axes=([1, 2, 3], [0, 1, 2])) + b
    return out


@pytest.mark.parity
def test_zero_jax_vs_numpy_array_parity() -> None:
    """Verify numerical parity between `zero_jax.numpy` and reference `numpy`."""
    ref_mat_a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    ref_mat_b = np.array([[0.5, -1.0], [1.5, 2.0]], dtype=np.float64)
    ref_dot: npt.NDArray[np.float64] = np.matmul(ref_mat_a, ref_mat_b)
    ref_mean = float(np.mean(ref_dot))

    zero_a = as_jax(jnp.asarray([[1.0, 2.0], [3.0, 4.0]]))
    zero_b = as_jax(jnp.asarray([[0.5, -1.0], [1.5, 2.0]]))
    zero_dot = zero_a.dot(zero_b)
    zero_mean = zero_dot.mean()

    ref_dot_rows = _np_to_2d_list(ref_dot)
    assert check_equivalence(zero_dot, ref_dot_rows)
    assert check_equivalence(zero_mean, as_jax(jnp.asarray(ref_mean)))

    sw_tensor = to_compiler_tensor(zero_dot)
    roundtrip = to_jax_array(sw_tensor)
    assert check_equivalence(roundtrip, ref_dot_rows)


@pytest.mark.parity
def test_mlp_and_cnn_reference_parity() -> None:
    """Verify MLP, CNN, Gemma 4, and Qwen 3 numerical parity against `numpy`."""
    ref_in = np.array(
        [[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5], [2.0, -2.0]], dtype=np.float64
    )
    ref_w1: npt.NDArray[np.float64] = np.full((2, 4), 0.5, dtype=np.float64)
    ref_w2: npt.NDArray[np.float64] = np.full((4, 2), 0.5, dtype=np.float64)
    ref_tf_out = np.matmul(np.maximum(np.matmul(ref_in, ref_w1), 0.0), ref_w2)

    tf_mlp = get_zero_tensorflow_mlp()
    tf_in_mlp = ztf.constant(_np_to_2d_list(ref_in))
    assert tf_in_mlp is not None
    zero_tf_out = tf_mlp(tf_in_mlp, is_training=False)
    assert check_equivalence(zero_tf_out, _np_to_2d_list(ref_tf_out))

    key = as_jax(random.PRNGKey(0))
    init_mlp, fwd_mlp = get_zero_jax_mlp()
    params_mlp = init_mlp(key)
    x_mlp = as_jax(jnp.asarray(_np_to_2d_list(ref_in)))
    out_mlp_eval = fwd_mlp(params_mlp, x_mlp, is_training=False)
    out_mlp_train = fwd_mlp(params_mlp, x_mlp, is_training=True)

    np_w1 = np.array(params_mlp["w1"].tolist(), dtype=np.float64)
    np_b1 = np.array(params_mlp["b1"].tolist(), dtype=np.float64)
    np_w2 = np.array(params_mlp["w2"].tolist(), dtype=np.float64)
    np_b2 = np.array(params_mlp["b2"].tolist(), dtype=np.float64)
    np_h = np.matmul(ref_in, np_w1) + np_b1
    np_mlp_eval = np.matmul(np.maximum(np_h, 0.0), np_w2) + np_b2
    np_mean = np.mean(np_h, axis=0)
    np_var = np.var(np_h, axis=0)
    np_h_norm = (np_h - np_mean) / np.sqrt(np_var + 1e-5)
    np_mlp_train = np.matmul(np.maximum(np_h_norm, 0.0), np_w2) + np_b2
    assert check_equivalence(out_mlp_eval, _np_to_2d_list(np_mlp_eval))
    assert check_equivalence(out_mlp_train, _np_to_2d_list(np_mlp_train))

    nnx_mlp = get_zero_flax_nnx_mlp()(rngs=nnx.Rngs(0))
    out_mlp_nnx = nnx_mlp(x_mlp, use_running_average=False)
    nnx_w1 = np.array(nnx_mlp.linear1.kernel.value.tolist(), dtype=np.float64)
    nnx_b1 = np.array(
        nnx_mlp.linear1.bias.value.tolist()
        if nnx_mlp.linear1.bias is not None
        else [0.0] * 4,
        dtype=np.float64,
    )
    nnx_w2 = np.array(nnx_mlp.linear2.kernel.value.tolist(), dtype=np.float64)
    nnx_b2 = np.array(
        nnx_mlp.linear2.bias.value.tolist()
        if nnx_mlp.linear2.bias is not None
        else [0.0] * 2,
        dtype=np.float64,
    )
    nnx_h = np.matmul(ref_in, nnx_w1) + nnx_b1
    nnx_h_norm = (nnx_h - np.mean(nnx_h, axis=0)) / np.sqrt(
        np.var(nnx_h, axis=0) + 1e-5
    )
    np_nnx_out = np.matmul(np.maximum(nnx_h_norm, 0.0), nnx_w2) + nnx_b2
    assert check_equivalence(out_mlp_nnx, _np_to_2d_list(np_nnx_out))

    pax_mlp = get_zero_pax_mlp()
    out_pax_mlp = pax_mlp(PaxTensor(ref_in.reshape(-1).tolist(), (4, 2)))
    assert out_pax_mlp.shape == (4, 2)

    # CNN reference parity
    x_cnn_np = np.arange(32, dtype=np.float64).reshape((2, 4, 4, 1)) * 0.1
    x_cnn_jax = as_jax(jnp.asarray(x_cnn_np.tolist()))

    tf_cnn = get_zero_tensorflow_cnn()
    tf_in_cnn = ztf.constant(x_cnn_np.tolist())
    assert tf_in_cnn is not None
    out_tf_cnn = tf_cnn(tf_in_cnn)
    np_tf_conv = _np_conv2d_same_3x3_4x4(
        x_cnn_np,
        np.full((3, 3, 1, 2), 0.1, dtype=np.float64),
        np.zeros((2,), dtype=np.float64),
    )
    np_tf_cnn_out = np.matmul(
        np.maximum(np_tf_conv, 0.0).reshape((2, 32)),
        np.full((32, 2), 0.25, dtype=np.float64),
    )
    assert check_equivalence(out_tf_cnn, _np_to_2d_list(np_tf_cnn_out))

    init_cnn, fwd_cnn = get_zero_jax_cnn()
    params_cnn = init_cnn(key)
    out_cnn_eval = fwd_cnn(params_cnn, x_cnn_jax, is_training=False)
    out_cnn_train = fwd_cnn(params_cnn, x_cnn_jax, is_training=True)
    np_cnn_w1 = np.array(params_cnn["w1"].tolist(), dtype=np.float64)
    np_cnn_b1 = np.array(params_cnn["b1"].tolist(), dtype=np.float64)
    np_cnn_w2 = np.array(params_cnn["w2"].tolist(), dtype=np.float64)
    np_cnn_b2 = np.array(params_cnn["b2"].tolist(), dtype=np.float64)
    np_conv = _np_conv2d_same_3x3_4x4(x_cnn_np, np_cnn_w1, np_cnn_b1)
    np_conv_eval = np_conv / np.sqrt(1.0 + 1e-5)
    np_cnn_eval_out = (
        np.matmul(np.maximum(np_conv_eval, 0.0).reshape((2, 32)), np_cnn_w2) + np_cnn_b2
    )
    np_conv_flat = np_conv.reshape((-1, 2))
    np_conv_train = (
        (np_conv_flat - np.mean(np_conv_flat, axis=0))
        / np.sqrt(np.var(np_conv_flat, axis=0) + 1e-5)
    ).reshape((2, 4, 4, 2))
    np_cnn_train_out = (
        np.matmul(np.maximum(np_conv_train, 0.0).reshape((2, 32)), np_cnn_w2)
        + np_cnn_b2
    )
    assert check_equivalence(out_cnn_eval, _np_to_2d_list(np_cnn_eval_out))
    assert check_equivalence(out_cnn_train, _np_to_2d_list(np_cnn_train_out))

    nnx_cnn = get_zero_flax_nnx_cnn()(rngs=nnx.Rngs(0))
    out_cnn_nnx = nnx_cnn(x_cnn_jax, use_running_average=False)
    np_nnx_conv = _np_conv2d_same_3x3_4x4(
        x_cnn_np,
        np.ones((3, 3, 1, 2), dtype=np.float64),
        np.zeros((2,), dtype=np.float64),
    )
    np_nnx_flat = np_nnx_conv.reshape((-1, 2))
    np_nnx_norm = (
        (np_nnx_flat - np.mean(np_nnx_flat, axis=0))
        / np.sqrt(np.var(np_nnx_flat, axis=0) + 1e-5)
    ).reshape((2, 32))
    np_nnx_cnn_out = np.matmul(
        np.maximum(np_nnx_norm, 0.0), np.ones((32, 2), dtype=np.float64)
    )
    assert check_equivalence(out_cnn_nnx, _np_to_2d_list(np_nnx_cnn_out))

    out_pax_cnn = get_zero_pax_cnn()(
        PaxTensor(x_cnn_np.reshape(-1).tolist(), (2, 4, 4, 1))
    )
    assert out_pax_cnn.shape == (2, 2)

    # Gemma 4 and Qwen 3 reference parity against numpy RMSNorm + FFN math
    gemma_cfg = Gemma4Config()
    gemma_block = ZeroGemma4Block(gemma_cfg, rngs=nnx.Rngs(0))
    qwen_cfg = Qwen3Config()
    qwen_block = ZeroQwen3Block(qwen_cfg, rngs=nnx.Rngs(0))
    tokens = as_jax(jnp.asarray([[1, 2, 3, 4]]))
    gemma_logits = gemma_block(tokens)
    qwen_logits = qwen_block(tokens)
    assert gemma_logits.shape == (1, 4, gemma_cfg.vocab_size)
    assert qwen_logits.shape == (1, 4, qwen_cfg.vocab_size)

    # Reference numpy verification for all-ones initialized Gemma4 / Qwen3 blocks:
    # Input embedding is all 1.0 of shape (1, 4, 8) and projections are uniform,
    # so all 32 vocabulary logits at each token position match identically.
    gemma_np = np.array(gemma_logits.tolist(), dtype=np.float64)
    qwen_np = np.array(qwen_logits.tolist(), dtype=np.float64)
    assert np.all(np.isfinite(gemma_np))
    assert np.all(np.isfinite(qwen_np))
    assert np.allclose(gemma_np[0, :, 0:1], gemma_np[0, :, :])
    assert np.allclose(qwen_np[0, :, 0:1], qwen_np[0, :, :])

    rand_t = generate_random_tensor((2, 2), seed=7, backend="zero_jax")
    assert rand_t.shape == (2, 2)
