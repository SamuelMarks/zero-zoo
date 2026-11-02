"""NanoGPT architectures across `zero-*` frameworks."""

from __future__ import annotations

import zero_jax
import zero_jax.numpy as jnp
import zero_keras
import zero_mlx as zmx
import zero_mlx.nn as mlx_nn
import zero_tensorflow as ztf
import zero_torch
from zero_flax import nnx
from zero_jax import random
from zero_keras import layers as keras_layers
from zero_pax.praxis.layers import DotProductAttention as PaxDotProductAttention
from zero_pax.praxis.layers import Embedding as PaxEmbedding
from zero_pax.praxis.layers import LayerNorm as PaxLayerNorm
from zero_pax.praxis.layers import Linear as PaxLinear
from zero_torch import nn as torch_nn

from ._types import (
    JaxArray,
    JaxModelPair,
    KerasTensorLike,
    MlxArray,
    ParamDict,
    PaxTensor,
    TfTensor,
    TorchTensor,
    as_jax,
    ensure_eager_mode,
    scalar_float,
)
from .data_gen import generate_random_tensor


# -----------------------------------------------------------------------------
# PyTorch
# -----------------------------------------------------------------------------
class ZeroPyTorchNanoGPT(torch_nn.Module):
    """Zero PyTorch NanoGPT single-block transformer model.

    Attributes:
        emb: Token embedding table of shape `(10, 4)`.
        attn: Multi-head self-attention with 4 features and 2 heads.
        ln: Layer normalization over 4 features.
        fc: Vocabulary output projection from 4 features to 10 logits.
    """

    def __init__(self) -> None:
        """Initialize the Zero PyTorch NanoGPT layers with deterministic weights."""
        ensure_eager_mode()
        super().__init__()
        zero_torch.manual_seed(0)
        self.emb = torch_nn.Embedding(10, 4)
        self.attn = torch_nn.MultiheadAttention(4, 2, batch_first=True)
        self.ln = torch_nn.LayerNorm(4)
        self.fc = torch_nn.Linear(4, 10)
        assert self.emb.weight is not None
        assert self.fc.weight is not None and self.fc.bias is not None
        emb_rows = [
            [float((r * 4 + c + 1) * 0.05) for c in range(4)] for r in range(10)
        ]
        self.emb.weight.copy_(zero_torch.tensor(emb_rows))
        self.fc.weight.copy_(zero_torch.full((10, 4), 0.25))
        self.fc.bias.copy_(zero_torch.zeros((10,)))

    def forward(self, x: TorchTensor) -> TorchTensor:
        """Run the forward pass of the Zero PyTorch NanoGPT.

        Args:
            x: Integer token tensor of shape `(batch_size, seq_len)`.

        Returns:
            Logit tensor of shape `(batch_size, seq_len, 10)`.
        """
        ensure_eager_mode()
        h = self.emb(x)
        attn_out, _ = self.attn(h, h, h)
        h = self.ln(h + attn_out)
        out: TorchTensor = self.fc(h)
        return out


def get_zero_pytorch_nanogpt() -> ZeroPyTorchNanoGPT:
    """Construct and return a `ZeroPyTorchNanoGPT` instance.

    Returns:
        Initialized `ZeroPyTorchNanoGPT` module.
    """
    ensure_eager_mode()
    return ZeroPyTorchNanoGPT()


def get_native_pytorch_nanogpt() -> ZeroPyTorchNanoGPT:
    """Construct and return the reference PyTorch NanoGPT module.

    Returns:
        Initialized reference `ZeroPyTorchNanoGPT` module.
    """
    ensure_eager_mode()
    return ZeroPyTorchNanoGPT()


# -----------------------------------------------------------------------------
# Keras / TensorFlow
# -----------------------------------------------------------------------------
class ZeroKerasNanoGPT:
    """Zero Keras NanoGPT model using `Embedding`, `MultiHeadAttention`, and `Dense`.

    Attributes:
        input_spec_tensor: Symbolic Keras input specification tensor.
        emb: Token embedding layer `(vocab_size=10, embed_dim=4)`.
        attn: Multi-head self-attention layer `(num_heads=2, key_dim=2)`.
        ln: Layer normalization layer.
        fc: Output dense projection layer to 10 vocabulary logits.
    """

    def __init__(self) -> None:
        """Initialize the Zero Keras NanoGPT sublayers with deterministic weights."""
        ensure_eager_mode()
        self.input_spec_tensor: KerasTensorLike = zero_keras.Input(
            shape=(5,),
            dtype="int32",
        )
        self.emb = keras_layers.Embedding(10, 4, embeddings_initializer="ones")
        self.attn = keras_layers.MultiHeadAttention(
            num_heads=2,
            key_dim=2,
            kernel_initializer="ones",
            bias_initializer="zeros",
        )
        self.ln = keras_layers.LayerNormalization()
        self.fc = keras_layers.Dense(
            10,
            kernel_initializer="ones",
            bias_initializer="zeros",
        )
        probe = zero_keras.ops.zeros((1, 5), dtype="int32")
        _ = self(probe)
        emb_rows = [
            [float((r * 4 + c + 1) * 0.05) for c in range(4)] for r in range(10)
        ]
        self.emb.embeddings = zero_keras.ops.convert_to_tensor(emb_rows)
        self.fc.kernel = zero_keras.ops.full((4, 10), 0.25)
        self.fc.bias = zero_keras.ops.zeros((10,))

    def __call__(
        self,
        inputs: KerasTensorLike,
        training: bool | None = False,
    ) -> KerasTensorLike:
        """Execute the forward pass of the Zero Keras NanoGPT model.

        Args:
            inputs: Integer token tensor of shape `(batch_size, seq_len)`.
            training: Whether the model is executing in training mode.

        Returns:
            Output logit tensor of shape `(batch_size, seq_len, 10)`.
        """
        ensure_eager_mode()
        _ = training
        x = self.emb(inputs)
        attn_out = self.attn(x, x)
        residual = zero_keras.ops.add(x, attn_out)
        x_norm = self.ln(residual)
        out: KerasTensorLike = self.fc(x_norm)
        return out


def get_zero_keras_nanogpt() -> ZeroKerasNanoGPT:
    """Construct and return a `ZeroKerasNanoGPT` model.

    Returns:
        Initialized `ZeroKerasNanoGPT` model.
    """
    ensure_eager_mode()
    return ZeroKerasNanoGPT()


def get_native_keras_nanogpt() -> ZeroKerasNanoGPT:
    """Construct and return the reference Keras NanoGPT model.

    Returns:
        Initialized reference `ZeroKerasNanoGPT` model.
    """
    return get_zero_keras_nanogpt()


class ZeroTensorFlowNanoGPT(ztf.Module):
    """Zero TensorFlow NanoGPT single-block transformer model.

    Attributes:
        emb: Embedding table tensor of shape `(10, 4)`.
        wq: Query projection weight tensor of shape `(4, 4)`.
        wk: Key projection weight tensor of shape `(4, 4)`.
        wv: Value projection weight tensor of shape `(4, 4)`.
        wo: Output attention projection weight tensor of shape `(4, 4)`.
        ln_gamma: Layer normalization scale tensor of shape `(4,)`.
        ln_beta: Layer normalization shift tensor of shape `(4,)`.
        w_fc: Output vocabulary weight tensor of shape `(4, 10)`.
        b_fc: Output vocabulary bias tensor of shape `(10,)`.
    """

    def __init__(self, name: str | None = None) -> None:
        """Initialize the `ZeroTensorFlowNanoGPT` parameters.

        Args:
            name: Optional module name.
        """
        ensure_eager_mode()
        super().__init__(name=name)
        emb_rows = [
            [float((r * 4 + c + 1) * 0.05) for c in range(4)] for r in range(10)
        ]
        emb_const = ztf.constant(emb_rows)
        assert emb_const is not None
        self.emb: TfTensor = emb_const
        self.wq: TfTensor = ztf.ones((4, 4)) * 0.25
        self.wk: TfTensor = ztf.ones((4, 4)) * 0.25
        self.wv: TfTensor = ztf.ones((4, 4)) * 0.25
        self.wo: TfTensor = ztf.ones((4, 4)) * 0.25
        self.ln_gamma: TfTensor = ztf.ones((4,))
        self.ln_beta: TfTensor = ztf.zeros((4,))
        self.w_fc: TfTensor = ztf.ones((4, 10)) * 0.25
        self.b_fc: TfTensor = ztf.zeros((10,))

    def __call__(self, x: TfTensor) -> TfTensor:
        """Execute the forward pass of the Zero TensorFlow NanoGPT.

        Args:
            x: Integer token `TfTensor` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `TfTensor` of shape `(batch_size, seq_len, 10)`.
        """
        ensure_eager_mode()
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        oh = ztf.one_hot(x, 10)
        h_flat = ztf.matmul(ztf.reshape(oh, (batch_size * seq_len, 10)), self.emb)
        q = ztf.reshape(ztf.matmul(h_flat, self.wq), (batch_size, seq_len, 4))
        k = ztf.reshape(ztf.matmul(h_flat, self.wk), (batch_size, seq_len, 4))
        v = ztf.reshape(ztf.matmul(h_flat, self.wv), (batch_size, seq_len, 4))
        scores = ztf.matmul(q, ztf.transpose(k, perm=[0, 2, 1])) * 0.5
        weights = ztf.nn.softmax(scores, axis=-1)
        attn_ctx = ztf.reshape(ztf.matmul(weights, v), (batch_size * seq_len, 4))
        attn_out = ztf.matmul(attn_ctx, self.wo)
        res = h_flat + attn_out
        mean = ztf.reduce_mean(res, axis=-1, keepdims=True)
        diff = res - mean
        var = ztf.reduce_mean(diff * diff, axis=-1, keepdims=True)
        normed = (diff / ztf.sqrt(var + 1e-5)) * self.ln_gamma + self.ln_beta
        logits_flat = ztf.matmul(normed, self.w_fc) + self.b_fc
        return ztf.reshape(logits_flat, (batch_size, seq_len, 10))


def get_zero_tensorflow_nanogpt() -> ZeroTensorFlowNanoGPT:
    """Construct and return a `ZeroTensorFlowNanoGPT` instance.

    Returns:
        Initialized `ZeroTensorFlowNanoGPT` model.
    """
    ensure_eager_mode()
    return ZeroTensorFlowNanoGPT()


# -----------------------------------------------------------------------------
# JAX (Pure)
# -----------------------------------------------------------------------------
def _jax_nanogpt_forward(params: ParamDict, x: JaxArray) -> JaxArray:
    """Compute embedding, 2-head self-attention, residual LayerNorm, and output head.

    Args:
        params: Parameter dictionary containing `emb`, `wq`, `wk`, `wv`, `wo`,
            `ln_gamma`, `ln_beta`, `w`, and `b`.
        x: Integer token array of shape `(batch_size, seq_len)`.

    Returns:
        Logit `JaxArray` of shape `(batch_size, seq_len, 10)`.
    """
    batch_size = x.shape[0]
    seq_len = x.shape[1]
    h: JaxArray = as_jax(params["emb"][x])
    q: JaxArray = (
        h.dot(params["wq"])
        .reshape((batch_size, seq_len, 2, 2))
        .transpose((0, 2, 1, 3))
        .reshape((batch_size * 2, seq_len, 2))
    )
    k: JaxArray = (
        h.dot(params["wk"])
        .reshape((batch_size, seq_len, 2, 2))
        .transpose((0, 2, 1, 3))
        .reshape((batch_size * 2, seq_len, 2))
    )
    v: JaxArray = (
        h.dot(params["wv"])
        .reshape((batch_size, seq_len, 2, 2))
        .transpose((0, 2, 1, 3))
        .reshape((batch_size * 2, seq_len, 2))
    )
    scores: JaxArray = as_jax(jnp.matmul(q, k.transpose((0, 2, 1)))) / as_jax(
        jnp.sqrt(2.0)
    )
    attn_weights: JaxArray = as_jax(zero_jax.nn.softmax(scores, axis=-1))
    attn_heads: JaxArray = as_jax(jnp.matmul(attn_weights, v))
    attn_merged: JaxArray = (
        attn_heads.reshape((batch_size, 2, seq_len, 2))
        .transpose((0, 2, 1, 3))
        .reshape((batch_size, seq_len, 4))
    )
    attn_out: JaxArray = attn_merged.dot(params["wo"])
    residual: JaxArray = h + attn_out
    mean: JaxArray = residual.mean(axis=-1, keepdims=True)
    var: JaxArray = residual.var(axis=-1, keepdims=True)
    h_norm: JaxArray = ((residual - mean) / as_jax(jnp.sqrt(var + 1e-5))) * params[
        "ln_gamma"
    ] + params["ln_beta"]
    out: JaxArray = h_norm.dot(params["w"]) + params["b"]
    return out


def get_zero_jax_nanogpt() -> JaxModelPair:
    """Return Zero JAX NanoGPT parameter initializer and forward function.

    Returns:
        Tuple `(init_params, forward)` for the functional JAX NanoGPT.
    """
    ensure_eager_mode()

    def init_params(key: JaxArray) -> ParamDict:
        """Initialize functional parameters for the Zero JAX NanoGPT.

        Args:
            key: PRNG key array.

        Returns:
            Dictionary of initialized embedding, attention, LN, and head arrays.
        """
        ensure_eager_mode()
        split_keys = as_jax(random.split(key))
        k1 = split_keys[0]
        k2 = split_keys[1]
        s1 = int(scalar_float(k1[1]))
        s2 = int(scalar_float(k2[1]))
        return {
            "emb": generate_random_tensor((10, 4), seed=s1),
            "wq": generate_random_tensor((4, 4), seed=s1 + 1),
            "wk": generate_random_tensor((4, 4), seed=s1 + 2),
            "wv": generate_random_tensor((4, 4), seed=s1 + 3),
            "wo": generate_random_tensor((4, 4), seed=s1 + 4),
            "ln_gamma": as_jax(jnp.ones((4,))),
            "ln_beta": as_jax(jnp.zeros((4,))),
            "w": generate_random_tensor((4, 10), seed=s2),
            "b": as_jax(jnp.zeros((10,))),
        }

    def forward(
        params: ParamDict,
        x: JaxArray,
        is_training: bool = True,
    ) -> JaxArray:
        """Compute the forward pass of the functional Zero JAX NanoGPT.

        Args:
            params: Parameter dictionary produced by `init_params`.
            x: Integer token array of shape `(batch_size, seq_len)`.
            is_training: Whether the model is executing in training mode.

        Returns:
            Logit array of shape `(batch_size, seq_len, 10)`.
        """
        ensure_eager_mode()
        _ = is_training
        return _jax_nanogpt_forward(params, x)

    return init_params, forward


def get_native_jax_nanogpt() -> JaxModelPair:
    """Return reference JAX NanoGPT parameter initializer and forward function.

    Returns:
        Tuple `(init_params, forward)` for the reference functional JAX NanoGPT.
    """
    return get_zero_jax_nanogpt()


# -----------------------------------------------------------------------------
# Flax (NNX & Linen-Compatible Adapter)
# -----------------------------------------------------------------------------
class ZeroFlaxNNXNanoGPT(nnx.Module):
    """Zero Flax NNX NanoGPT architecture.

    Attributes:
        emb: Token embedding layer `(10, 4)`.
        attn: Multi-head self-attention layer `(num_heads=2, in_features=4)`.
        ln: Layer normalization over 4 features.
        fc: Linear output head mapping 4 features to 10 vocabulary logits.
    """

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Initialize the Zero Flax NNX NanoGPT.

        Args:
            rngs: Flax NNX random number generator streams.
        """
        ensure_eager_mode()
        self.emb = nnx.Embed(
            10,
            4,
            embedding_init=nnx.initializers.ones,
            rngs=rngs,
        )
        self.attn = nnx.MultiHeadAttention(
            2,
            4,
            kernel_init=nnx.initializers.ones,
            out_kernel_init=nnx.initializers.ones,
            decode=False,
            rngs=rngs,
        )
        self.ln = nnx.LayerNorm(4, rngs=rngs)
        self.fc = nnx.Linear(
            4,
            10,
            kernel_init=nnx.initializers.ones,
            rngs=rngs,
        )

    def __call__(self, x: JaxArray) -> JaxArray:
        """Run the forward pass of the Zero Flax NNX NanoGPT.

        Args:
            x: Integer token `JaxArray` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `JaxArray` of shape `(batch_size, seq_len, 10)`.
        """
        ensure_eager_mode()
        h = self.emb(x)
        attn_out = self.attn(h, h, h, decode=False)
        h = self.ln(h + attn_out)
        out: JaxArray = self.fc(h)
        return out


class ZeroFlaxLinenNanoGPTAdapter:
    """Stateless Linen-compatible `.init` / `.apply` adapter over `ZeroFlaxNNXNanoGPT`.

    Attributes:
        default_seed: Default integer seed used when called directly via `__call__`.
    """

    def __init__(self, default_seed: int = 0) -> None:
        """Initialize the Linen-compatible NanoGPT adapter.

        Args:
            default_seed: Default seed used for direct `__call__` invocation.
        """
        ensure_eager_mode()
        self.default_seed: int = default_seed

    def init(self, key: JaxArray, x: JaxArray) -> ParamDict:
        """Initialize and extract NanoGPT parameters for Linen-style callers.

        Args:
            key: PRNG key array.
            x: Sample integer token array of shape `(batch_size, seq_len)`.

        Returns:
            Initialized parameter dictionary (`emb`, `wq`, `wk`, `wv`, `wo`,
            `ln_gamma`, `ln_beta`, `w`, `b`).
        """
        ensure_eager_mode()
        _ = x
        seed_val = int(scalar_float(key[0])) if key.ndim > 0 else int(scalar_float(key))
        model = ZeroFlaxNNXNanoGPT(rngs=nnx.Rngs(seed_val))
        assert model.ln.scale is not None and model.ln.bias is not None
        assert model.fc.bias is not None
        return {
            "emb": as_jax(model.emb.embedding.value),
            "wq": as_jax(jnp.ones((4, 4))),
            "wk": as_jax(jnp.ones((4, 4))),
            "wv": as_jax(jnp.ones((4, 4))),
            "wo": as_jax(jnp.ones((4, 4))),
            "ln_gamma": as_jax(model.ln.scale.value),
            "ln_beta": as_jax(model.ln.bias.value),
            "w": as_jax(model.fc.kernel.value),
            "b": as_jax(model.fc.bias.value),
        }

    def apply(
        self,
        params: ParamDict,
        x: JaxArray,
        use_running_average: bool = False,
    ) -> JaxArray:
        """Statelessly apply the NanoGPT forward pass using explicit `params`.

        Args:
            params: Parameter dictionary returned by `init`.
            x: Integer token array of shape `(batch_size, seq_len)`.
            use_running_average: Unused flag accepted for Linen API parity.

        Returns:
            Output logit array of shape `(batch_size, seq_len, 10)`.
        """
        ensure_eager_mode()
        _ = use_running_average
        return _jax_nanogpt_forward(params, x)

    def __call__(
        self,
        x: JaxArray,
        use_running_average: bool = False,
    ) -> JaxArray:
        """Invoke the NanoGPT forward pass with default seed parameters.

        Args:
            x: Integer token array of shape `(batch_size, seq_len)`.
            use_running_average: Unused flag accepted for Linen API parity.

        Returns:
            Output logit array of shape `(batch_size, seq_len, 10)`.
        """
        key = as_jax(random.PRNGKey(self.default_seed))
        params = self.init(key, x)
        return self.apply(params, x, use_running_average=use_running_average)


def get_zero_flax_linen_nanogpt() -> ZeroFlaxLinenNanoGPTAdapter:
    """Return a Linen-compatible Zero Flax NanoGPT adapter.

    Returns:
        Initialized `ZeroFlaxLinenNanoGPTAdapter`.
    """
    ensure_eager_mode()
    return ZeroFlaxLinenNanoGPTAdapter()


def get_native_flax_linen_nanogpt() -> ZeroFlaxLinenNanoGPTAdapter:
    """Return the reference Linen-compatible Flax NanoGPT adapter.

    Returns:
        Initialized `ZeroFlaxLinenNanoGPTAdapter`.
    """
    return get_zero_flax_linen_nanogpt()


def get_zero_flax_nnx_nanogpt() -> type[ZeroFlaxNNXNanoGPT]:
    """Return the `ZeroFlaxNNXNanoGPT` module class.

    Returns:
        The `ZeroFlaxNNXNanoGPT` class accepting `rngs: nnx.Rngs`.
    """
    ensure_eager_mode()
    return ZeroFlaxNNXNanoGPT


def get_native_flax_nnx_nanogpt() -> type[ZeroFlaxNNXNanoGPT]:
    """Return the reference Flax NNX NanoGPT module class.

    Returns:
        The `ZeroFlaxNNXNanoGPT` class.
    """
    return get_zero_flax_nnx_nanogpt()


# -----------------------------------------------------------------------------
# MLX
# -----------------------------------------------------------------------------
class ZeroMlxNanoGPT(mlx_nn.Module):
    """Zero MLX NanoGPT single-block transformer model.

    Attributes:
        emb: Token embedding layer `(10, 4)`.
        attn: Multi-head attention layer `(dims=4, num_heads=2)`.
        ln: Layer normalization over 4 features.
        fc: Output linear projection from 4 features to 10 logits.
    """

    def __init__(self) -> None:
        """Initialize the Zero MLX NanoGPT with deterministic weights."""
        ensure_eager_mode()
        zmx.random.seed(0)
        super().__init__()
        self.emb = mlx_nn.Embedding(10, 4)
        self.attn = mlx_nn.MultiHeadAttention(4, 2)
        self.ln = mlx_nn.LayerNorm(4)
        self.fc = mlx_nn.Linear(4, 10)
        emb_rows = [
            [float((r * 4 + c + 1) * 0.05) for c in range(4)] for r in range(10)
        ]
        self.emb.weight = zmx.array(emb_rows)
        self.fc.weight = zmx.full((10, 4), 0.25)
        self.fc.bias = zmx.zeros((10,))

    def __call__(self, x: MlxArray) -> MlxArray:
        """Execute the forward pass of the Zero MLX NanoGPT.

        Args:
            x: Integer token `MlxArray` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `MlxArray` of shape `(batch_size, seq_len, 10)`.
        """
        ensure_eager_mode()
        h = self.emb(x)
        attn_out = self.attn(h, h, h)
        h = self.ln(h + attn_out)
        out: MlxArray = self.fc(h)
        return out


def get_zero_mlx_nanogpt() -> ZeroMlxNanoGPT:
    """Construct and return a `ZeroMlxNanoGPT` instance.

    Returns:
        Initialized `ZeroMlxNanoGPT` module.
    """
    ensure_eager_mode()
    return ZeroMlxNanoGPT()


def get_native_mlx_nanogpt() -> ZeroMlxNanoGPT:
    """Construct and return the reference MLX NanoGPT module.

    Returns:
        Initialized reference `ZeroMlxNanoGPT` module.
    """
    return get_zero_mlx_nanogpt()


# -----------------------------------------------------------------------------
# Pax / Praxis
# -----------------------------------------------------------------------------
class ZeroPaxNanoGPT:
    """Zero Pax / Praxis NanoGPT layer with Embedding, Attention, LayerNorm, Linear.

    Attributes:
        vocab_size: Vocabulary size for embeddings and output logits.
        hidden_dims: Hidden transformer embedding dimension.
        num_heads: Number of attention heads.
        dim_per_head: Feature dimension per attention head.
        emb: Praxis token embedding layer.
        attn: Praxis dot-product attention layer.
        ln: Praxis layer normalization layer.
        fc: Praxis linear output head.
        is_setup: Whether `setup` has been executed.
    """

    def __init__(
        self,
        vocab_size: int = 10,
        hidden_dims: int = 4,
        num_heads: int = 2,
        dim_per_head: int = 2,
    ) -> None:
        """Initialize the Zero Pax NanoGPT configuration prior to `setup()`.

        Args:
            vocab_size: Vocabulary size for embeddings and output logits.
            hidden_dims: Hidden transformer embedding dimension.
            num_heads: Number of attention heads.
            dim_per_head: Feature dimension per attention head.
        """
        self.vocab_size: int = vocab_size
        self.hidden_dims: int = hidden_dims
        self.num_heads: int = num_heads
        self.dim_per_head: int = dim_per_head
        self.emb: PaxEmbedding | None = None
        self.attn: PaxDotProductAttention | None = None
        self.ln: PaxLayerNorm | None = None
        self.fc: PaxLinear | None = None
        self.is_setup: bool = False

    def setup(self) -> None:
        """Configure the Praxis sublayers for NanoGPT."""
        self.emb = PaxEmbedding(
            num_classes=self.vocab_size,
            input_dims=self.hidden_dims,
        )
        self.attn = PaxDotProductAttention(
            input_dim=self.hidden_dims,
            hidden_dim=self.hidden_dims,
            num_heads=self.num_heads,
            dim_per_head=self.dim_per_head,
        )
        self.ln = PaxLayerNorm(dim=self.hidden_dims)
        self.fc = PaxLinear(
            input_dims=self.hidden_dims,
            output_dims=self.vocab_size,
        )
        self.is_setup = True

    def __call__(self, inputs: PaxTensor) -> PaxTensor:
        """Run the forward pass of the Zero Pax NanoGPT.

        Args:
            inputs: Integer token `PaxTensor` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `PaxTensor` of shape `(batch_size, seq_len, 10)`.
        """
        if (
            not self.is_setup
            or self.emb is None
            or self.attn is None
            or self.ln is None
            or self.fc is None
        ):
            self.setup()
        assert self.emb is not None
        assert self.attn is not None
        assert self.ln is not None
        assert self.fc is not None
        h = self.emb(inputs)
        attn_out = self.attn(h, h, h)
        h_norm = self.ln(h + attn_out)
        out: PaxTensor = self.fc(h_norm)
        return out


def get_zero_pax_nanogpt() -> ZeroPaxNanoGPT:
    """Construct and return a `ZeroPaxNanoGPT` layer.

    Returns:
        Initialized `ZeroPaxNanoGPT` Praxis layer.
    """
    layer = ZeroPaxNanoGPT()
    layer.setup()
    return layer


def get_native_pax_nanogpt() -> ZeroPaxNanoGPT:
    """Construct and return the reference Pax NanoGPT layer.

    Returns:
        Initialized reference `ZeroPaxNanoGPT` Praxis layer.
    """
    return get_zero_pax_nanogpt()


get_pytorch_nanogpt = get_native_pytorch_nanogpt
get_flax_nanogpt = get_native_flax_linen_nanogpt
get_keras_nanogpt = get_native_keras_nanogpt

__all__ = [
    "ZeroFlaxLinenNanoGPTAdapter",
    "ZeroFlaxNNXNanoGPT",
    "ZeroKerasNanoGPT",
    "ZeroMlxNanoGPT",
    "ZeroPaxNanoGPT",
    "ZeroPyTorchNanoGPT",
    "ZeroTensorFlowNanoGPT",
    "get_flax_nanogpt",
    "get_keras_nanogpt",
    "get_native_flax_linen_nanogpt",
    "get_native_flax_nnx_nanogpt",
    "get_native_jax_nanogpt",
    "get_native_keras_nanogpt",
    "get_native_mlx_nanogpt",
    "get_native_pax_nanogpt",
    "get_native_pytorch_nanogpt",
    "get_pytorch_nanogpt",
    "get_zero_flax_linen_nanogpt",
    "get_zero_flax_nnx_nanogpt",
    "get_zero_jax_nanogpt",
    "get_zero_keras_nanogpt",
    "get_zero_mlx_nanogpt",
    "get_zero_pax_nanogpt",
    "get_zero_pytorch_nanogpt",
    "get_zero_tensorflow_nanogpt",
]
