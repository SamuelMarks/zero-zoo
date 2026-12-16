"""NanoGPT architectures and 8-dialect canonical Eager/AoT IR specs across `zero-*`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import zero_jax
import zero_jax.numpy as jnp
import zero_keras
import zero_mlx as zmx
import zero_mlx.nn as mlx_nn
import zero_tensorflow as ztf
import zero_torch
from ml_switcheroo_compiler.contracts import TensorTree
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_ir import Err, LogicalGraph, Ok, Result
from zero_flax import linen, nnx
from zero_flax.core import FrozenDict, freeze
from zero_jax import random
from zero_jax._algebra.dialect import PurePyTreeModule
from zero_keras import layers as keras_layers
from zero_pax._algebra.dialect import ZERO_PAX_TENSOR_ISO
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.layers import DotProductAttention as PaxDotProductAttention
from zero_pax.praxis.layers import Embedding as PaxEmbedding
from zero_pax.praxis.layers import GroupedQueryAttention as PaxGroupedQueryAttention
from zero_pax.praxis.layers import LayerNorm as PaxLayerNorm
from zero_pax.praxis.layers import Linear as PaxLinear
from zero_pax.types import TensorOrScalar as PaxTensorOrScalar
from zero_tensorflow.core_tensor import _wrap_tensor as wrap_tf_tensor
from zero_torch import nn as torch_nn

from ._algebra import (
    KERAS_FRONTEND_CONTRACT,
    TENSORFLOW_FRONTEND_CONTRACT,
    ZERO_FLAX_DIALECT_CONTRACT,
    ZERO_JAX_DIALECT_CONTRACT,
    ZERO_MLX_DIALECT_CONTRACT,
    ZERO_PAX_DIALECT_CONTRACT,
    ZERO_TORCH_DIALECT_CONTRACT,
    FrontendDialectId,
    FrozenTensorArchive,
    ZeroZooDomainError,
    concrete_jax_shape,
    param_dict_to_frozen_archive,
    raise_on_zoo_err,
    require_initialized,
)
from ._types import (
    EagerExecutionScope,
    JaxArray,
    JaxModelPair,
    KerasConfigValue,
    KerasTensor,
    KerasTensorLike,
    MlxArray,
    ParamDict,
    PaxTensor,
    TfTensor,
    TorchTensor,
    as_jax,
    assign_keras_var,
    extract_linen_leaf,
    flax_ones_init,
    scalar_float,
    to_compiler_tensor,
    to_jax_array,
)
from .compiler_bridge import (
    IrSemanticContract,
    ZooWorkloadDialectSpec,
    trace_module_with_dialect_contract,
)
from .data_gen import generate_random_tensor

NANOGPT_SEMANTIC_CONTRACT: IrSemanticContract = IrSemanticContract(
    workload="nanogpt",
    required_op_families=(
        frozenset({"Gather", "Take", "GetItem", "Embedding"}),
        frozenset({"MatMul", "Dot", "Gemm", "Einsum", "BatchMatMul", "Linear"}),
        frozenset({"Softmax", "Exp"}),
    ),
    forbidden_op_patterns=("onehot",),
    min_input_arity=6,
    min_node_count=6,
    max_node_count=320,
    expected_output_shape=(2, 5, 10),
)


@dataclass(frozen=True)
class CanonicalNanoGptWeights:
    """Canonical shared weights for 8-dialect NanoGPT (`vocab=10, d=4, heads=2`) parity.

    Attributes:
        emb: Token embedding table of shape `(10, 4)`.
        wq: Query projection matrix of shape `(4, 4)`.
        wk: Key projection matrix of shape `(4, 4)`.
        wv: Value projection matrix of shape `(4, 4)`.
        wo: Attention output projection matrix of shape `(4, 4)`.
        ln_scale: LayerNorm affine scale of shape `(4,)`.
        ln_bias: LayerNorm affine offset of shape `(4,)`.
        w_head: Vocabulary output projection matrix of shape `(4, 10)`.
        b_head: Vocabulary output bias vector of shape `(10,)`.
        archive: Deterministic `FrozenTensorArchive` witness over all NanoGPT weights.
    """

    emb: JaxArray
    wq: JaxArray
    wk: JaxArray
    wv: JaxArray
    wo: JaxArray
    ln_scale: JaxArray
    ln_bias: JaxArray
    w_head: JaxArray
    b_head: JaxArray
    archive: FrozenTensorArchive


def build_canonical_nanogpt_weights(seed: int = 42) -> CanonicalNanoGptWeights:
    """Synthesize deterministic `CanonicalNanoGptWeights` with `FrozenTensorArchive`.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Populated `CanonicalNanoGptWeights` instance.
    """
    with EagerExecutionScope(True):
        emb = generate_random_tensor((10, 4), seed=seed) * 0.4
        wq = generate_random_tensor((4, 4), seed=seed + 1) * 0.3
        wk = generate_random_tensor((4, 4), seed=seed + 2) * 0.3
        wv = generate_random_tensor((4, 4), seed=seed + 3) * 0.3
        wo = generate_random_tensor((4, 4), seed=seed + 4) * 0.3
        ln_scale = (
            as_jax(jnp.ones((4,))) + generate_random_tensor((4,), seed=seed + 5) * 0.1
        )
        ln_bias = generate_random_tensor((4,), seed=seed + 6) * 0.1
        w_head = generate_random_tensor((4, 10), seed=seed + 7) * 0.3
        b_head = generate_random_tensor((10,), seed=seed + 8) * 0.1
        archive = param_dict_to_frozen_archive(
            {
                "emb": emb,
                "wq": wq,
                "wk": wk,
                "wv": wv,
                "wo": wo,
                "ln_scale": ln_scale,
                "ln_bias": ln_bias,
                "w_head": w_head,
                "b_head": b_head,
            }
        )
        return CanonicalNanoGptWeights(
            emb=emb,
            wq=wq,
            wk=wk,
            wv=wv,
            wo=wo,
            ln_scale=ln_scale,
            ln_bias=ln_bias,
            w_head=w_head,
            b_head=b_head,
            archive=archive,
        )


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

    def __init__(self, attn_bias: bool = True) -> None:
        """Initialize the Zero PyTorch NanoGPT layers with deterministic weights.

        Args:
            attn_bias: Whether attention projections allocate bias parameters.
        """
        with EagerExecutionScope(True):
            super().__init__()
            zero_torch.manual_seed(0)
            self.emb = torch_nn.Embedding(10, 4)
            self.attn = torch_nn.MultiheadAttention(
                4,
                2,
                bias=attn_bias,
                batch_first=True,
            )
            self.ln = torch_nn.LayerNorm(4, eps=1e-5)
            self.fc = torch_nn.Linear(4, 10)
            emb_w = raise_on_zoo_err(
                require_initialized(self.emb.weight, "ZeroPyTorchNanoGPT.emb.weight")
            )
            fc_w = raise_on_zoo_err(
                require_initialized(self.fc.weight, "ZeroPyTorchNanoGPT.fc.weight")
            )
            fc_b = raise_on_zoo_err(
                require_initialized(self.fc.bias, "ZeroPyTorchNanoGPT.fc.bias")
            )
            emb_rows = [
                [float((r * 4 + c + 1) * 0.05) for c in range(4)] for r in range(10)
            ]
            emb_w.copy_(zero_torch.tensor(emb_rows))
            fc_w.copy_(zero_torch.full((10, 4), 0.25))
            fc_b.copy_(zero_torch.zeros((10,)))

    def forward(self, x: TorchTensor) -> TorchTensor:
        """Run the forward pass of the Zero PyTorch NanoGPT in Eager or AoT mode.

        Args:
            x: Integer token tensor of shape `(batch_size, seq_len)`.

        Returns:
            Logit tensor of shape `(batch_size, seq_len, 10)`.
        """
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
    with EagerExecutionScope(True):
        return ZeroPyTorchNanoGPT()


def get_native_pytorch_nanogpt() -> ZeroPyTorchNanoGPT:
    """Construct and return the reference PyTorch NanoGPT module.

    Returns:
        Initialized reference `ZeroPyTorchNanoGPT` module.
    """
    return get_zero_pytorch_nanogpt()


# -----------------------------------------------------------------------------
# Keras / TensorFlow
# -----------------------------------------------------------------------------
class ZeroKerasNanoGPT(zero_keras.Layer):
    """Zero Keras NanoGPT `Layer` using `Embedding`, `MultiHeadAttention`, and `Dense`.

    Attributes:
        input_spec_tensor: Symbolic Keras input specification tensor.
        emb: Token embedding layer `(vocab_size=10, embed_dim=4)`.
        attn: Multi-head self-attention layer `(num_heads=2, key_dim=2)`.
        ln: Layer normalization layer.
        fc: Output dense projection layer to 10 vocabulary logits.
    """

    def __init__(self, use_attn_bias: bool = True) -> None:
        """Initialize the Zero Keras NanoGPT sublayers with deterministic weights.

        Args:
            use_attn_bias: Whether `MultiHeadAttention` allocates projection biases.
        """
        with EagerExecutionScope(True):
            super().__init__()
            self.input_spec_tensor: KerasTensorLike = zero_keras.Input(
                shape=(5,),
                dtype="int32",
            )
            self.emb = keras_layers.Embedding(10, 4, embeddings_initializer="ones")
            self.attn = keras_layers.MultiHeadAttention(
                num_heads=2,
                key_dim=2,
                use_bias=use_attn_bias,
                kernel_initializer="ones",
                bias_initializer="zeros",
            )
            self.ln = keras_layers.LayerNormalization(epsilon=1e-5)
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
            assign_keras_var(
                self.emb.embeddings,
                zero_keras.ops.convert_to_tensor(emb_rows),
            )
            assign_keras_var(self.fc.kernel, zero_keras.ops.full((4, 10), 0.25))
            assign_keras_var(self.fc.bias, zero_keras.ops.zeros((10,)))

    def call(
        self,
        inputs: KerasTensorLike
        | Mapping[str, KerasTensorLike]
        | Sequence[KerasTensorLike]
        | None,
        *args: KerasTensorLike,
        **kwargs: KerasConfigValue | KerasTensorLike,
    ) -> KerasTensorLike:
        """Execute the forward pass of the Zero Keras NanoGPT layer.

        Args:
            inputs: Integer token tensor of shape `(batch_size, seq_len)`.
            *args: Unused additional positional tensor operands.
            **kwargs: Unused additional keyword layer configuration operands.

        Returns:
            Output logit tensor of shape `(batch_size, seq_len, 10)`.
        """
        _ = args, kwargs
        token_in: KerasTensorLike = (
            zero_keras.ops.zeros((1, 5), dtype="int32")
            if inputs is None or isinstance(inputs, Mapping)
            else (
                inputs[0]
                if isinstance(inputs, (list, tuple))
                and len(inputs) > 0
                and not isinstance(inputs[0], (int, float))
                else inputs
            )
        )
        x = self.emb(token_in)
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
    with EagerExecutionScope(True):
        return ZeroKerasNanoGPT()


def get_native_keras_nanogpt() -> ZeroKerasNanoGPT:
    """Construct and return the reference Keras NanoGPT model.

    Returns:
        Initialized reference `ZeroKerasNanoGPT` model.
    """
    return get_zero_keras_nanogpt()


class ZeroTensorFlowNanoGPT(ztf.Module):
    """Zero TensorFlow NanoGPT single-block transformer model using `ztf.gather`.

    Attributes:
        emb: Embedding table variable of shape `(10, 4)`.
        wq: Query projection weight variable of shape `(4, 4)`.
        wk: Key projection weight variable of shape `(4, 4)`.
        wv: Value projection weight variable of shape `(4, 4)`.
        wo: Output attention projection weight variable of shape `(4, 4)`.
        ln_gamma: Layer normalization scale variable of shape `(4,)`.
        ln_beta: Layer normalization shift variable of shape `(4,)`.
        w_fc: Output vocabulary weight variable of shape `(4, 10)`.
        b_fc: Output vocabulary bias variable of shape `(10,)`.
    """

    def __init__(self, name: str | None = None) -> None:
        """Initialize the `ZeroTensorFlowNanoGPT` parameters.

        Args:
            name: Optional module name.
        """
        with EagerExecutionScope(True):
            super().__init__(name=name)
            emb_rows = [
                [float((r * 4 + c + 1) * 0.05) for c in range(4)] for r in range(10)
            ]
            emb_const = raise_on_zoo_err(
                require_initialized(ztf.constant(emb_rows), "ZeroTensorFlowNanoGPT.emb")
            )
            self.emb = ztf.Variable(emb_const)
            self.wq = ztf.Variable(ztf.ones((4, 4)) * 0.25)
            self.wk = ztf.Variable(ztf.ones((4, 4)) * 0.25)
            self.wv = ztf.Variable(ztf.ones((4, 4)) * 0.25)
            self.wo = ztf.Variable(ztf.ones((4, 4)) * 0.25)
            self.ln_gamma = ztf.Variable(ztf.ones((4,)))
            self.ln_beta = ztf.Variable(ztf.zeros((4,)))
            self.w_fc = ztf.Variable(ztf.ones((4, 10)) * 0.25)
            self.b_fc = ztf.Variable(ztf.zeros((10,)))

    def __call__(self, x: TfTensor) -> TfTensor:
        """Execute the forward pass of the Zero TensorFlow NanoGPT via `ztf.gather`.

        Args:
            x: Integer token `TfTensor` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `TfTensor` of shape `(batch_size, seq_len, 10)`.
        """
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        h = ztf.gather(self.emb, x, axis=0)
        h_flat = ztf.reshape(h, (batch_size * seq_len, 4))
        q = ztf.transpose(
            ztf.reshape(ztf.matmul(h_flat, self.wq), (batch_size, seq_len, 2, 2)),
            perm=[0, 2, 1, 3],
        )
        k = ztf.transpose(
            ztf.reshape(ztf.matmul(h_flat, self.wk), (batch_size, seq_len, 2, 2)),
            perm=[0, 2, 1, 3],
        )
        v = ztf.transpose(
            ztf.reshape(ztf.matmul(h_flat, self.wv), (batch_size, seq_len, 2, 2)),
            perm=[0, 2, 1, 3],
        )
        scale = float(2.0**-0.5)
        scores = ztf.matmul(q, ztf.transpose(k, perm=[0, 1, 3, 2])) * scale
        weights = ztf.nn.softmax(scores, axis=-1)
        attn_heads = ztf.matmul(weights, v)
        attn_merged = ztf.reshape(
            ztf.transpose(attn_heads, perm=[0, 2, 1, 3]),
            (batch_size * seq_len, 4),
        )
        attn_out = ztf.matmul(attn_merged, self.wo)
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
    with EagerExecutionScope(True):
        return ZeroTensorFlowNanoGPT()


# -----------------------------------------------------------------------------
# JAX (Pure)
# -----------------------------------------------------------------------------
def _jax_nanogpt_forward(params: ParamDict, x: JaxArray) -> JaxArray:
    """Compute embedding (`params["emb"][x]`), 2-head attention, LayerNorm, and head.

    Args:
        params: Parameter dictionary containing `emb`, `wq`, `wk`, `wv`, `wo`,
            `ln_gamma`, `ln_beta`, `w`, and `b`.
        x: Integer token array of shape `(batch_size, seq_len)`.

    Returns:
        Logit `JaxArray` of shape `(batch_size, seq_len, 10)`.
    """
    x_shape = concrete_jax_shape(x)
    batch_size = x_shape[0] if len(x_shape) > 0 else 1
    seq_len = x_shape[1] if len(x_shape) > 1 else 1
    h: JaxArray = as_jax(params["emb"][x])
    h_2d = h.reshape((batch_size * seq_len, 4))
    q: JaxArray = (
        h_2d.dot(params["wq"])
        .reshape((batch_size, seq_len, 2, 2))
        .transpose((0, 2, 1, 3))
        .reshape((batch_size * 2, seq_len, 2))
    )
    k: JaxArray = (
        h_2d.dot(params["wk"])
        .reshape((batch_size, seq_len, 2, 2))
        .transpose((0, 2, 1, 3))
        .reshape((batch_size * 2, seq_len, 2))
    )
    v: JaxArray = (
        h_2d.dot(params["wv"])
        .reshape((batch_size, seq_len, 2, 2))
        .transpose((0, 2, 1, 3))
        .reshape((batch_size * 2, seq_len, 2))
    )
    scores: JaxArray = as_jax(jnp.matmul(q, k.transpose((0, 2, 1)))) * float(2.0**-0.5)
    attn_weights: JaxArray = as_jax(zero_jax.nn.softmax(scores, axis=-1))
    attn_heads: JaxArray = as_jax(jnp.matmul(attn_weights, v))
    attn_merged: JaxArray = (
        attn_heads.reshape((batch_size, 2, seq_len, 2))
        .transpose((0, 2, 1, 3))
        .reshape((batch_size * seq_len, 4))
    )
    attn_out: JaxArray = attn_merged.dot(params["wo"]).reshape((batch_size, seq_len, 4))
    residual: JaxArray = h + attn_out
    mean: JaxArray = as_jax(jnp.sum(residual, axis=-1, keepdims=True)) * 0.25
    diff: JaxArray = residual - mean
    var: JaxArray = as_jax(jnp.sum(diff * diff, axis=-1, keepdims=True)) * 0.25
    h_norm: JaxArray = (diff / as_jax(jnp.sqrt(var + 1e-5))) * params[
        "ln_gamma"
    ] + params["ln_beta"]
    out: JaxArray = (
        h_norm.reshape((batch_size * seq_len, 4))
        .dot(params["w"])
        .reshape((batch_size, seq_len, 10))
        + params["b"]
    )
    return out


def get_zero_jax_nanogpt() -> JaxModelPair:
    """Return Zero JAX NanoGPT parameter initializer and forward function.

    Returns:
        Tuple `(init_params, forward)` for the functional JAX NanoGPT.
    """

    def init_params(key: JaxArray) -> ParamDict:
        """Initialize functional parameters for the Zero JAX NanoGPT.

        Args:
            key: PRNG key array.

        Returns:
            Dictionary of initialized embedding, attention, LN, and head arrays.
        """
        with EagerExecutionScope(True):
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
# Flax (NNX & Real `zero_flax.linen.Module`)
# -----------------------------------------------------------------------------
class ZeroFlaxNNXNanoGPT(nnx.Module):
    """Zero Flax NNX NanoGPT architecture.

    Attributes:
        emb: Token embedding layer `(10, 4)`.
        attn: Multi-head self-attention layer `(num_heads=2, in_features=4)`.
        ln: Layer normalization over 4 features.
        fc: Linear output head mapping 4 features to 10 vocabulary logits.
    """

    def __init__(self, rngs: nnx.Rngs, use_attn_bias: bool = True) -> None:
        """Initialize the Zero Flax NNX NanoGPT.

        Args:
            rngs: Flax NNX random number generator streams.
            use_attn_bias: Whether `MultiHeadAttention` allocates projection biases.
        """
        with EagerExecutionScope(True):
            super().__init__()
            self.emb = self.register_child(
                "emb",
                nnx.Embed(
                    10,
                    4,
                    embedding_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.attn = self.register_child(
                "attn",
                nnx.MultiHeadAttention(
                    2,
                    4,
                    use_bias=use_attn_bias,
                    kernel_init=flax_ones_init,
                    out_kernel_init=flax_ones_init,
                    decode=False,
                    rngs=rngs,
                ),
            )
            self.ln = self.register_child(
                "ln",
                nnx.LayerNorm(4, epsilon=1e-5, rngs=rngs),
            )
            self.fc = self.register_child(
                "fc",
                nnx.Linear(
                    4,
                    10,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.finish_init()

    def __call__(self, x: JaxArray) -> JaxArray:
        """Run the forward pass of the Zero Flax NNX NanoGPT in Eager or AoT mode.

        Args:
            x: Integer token `JaxArray` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `JaxArray` of shape `(batch_size, seq_len, 10)`.
        """
        h = self.emb(x)
        attn_out = self.attn(h, h, h, decode=False)
        h = self.ln(h + attn_out)
        out: JaxArray = self.fc(h)
        return out


class ZeroFlaxLinenNanoGPT(linen.Module):
    """Stateless `zero_flax.linen.Module` NanoGPT single-block transformer.

    Attributes:
        vocab_size: Vocabulary size.
        embed_dim: Hidden embedding dimension.
        num_heads: Number of query/key/value heads.
        use_attn_bias: Whether attention projections include bias parameters.
    """

    vocab_size: int = 10
    embed_dim: int = 4
    num_heads: int = 2
    use_attn_bias: bool = False

    def __init__(
        self,
        vocab_size: int = 10,
        embed_dim: int = 4,
        num_heads: int = 2,
        use_attn_bias: bool = False,
        name: str | None = None,
    ) -> None:
        """Initialize the stateless Linen NanoGPT module.

        Args:
            vocab_size: Vocabulary size.
            embed_dim: Hidden embedding dimension.
            num_heads: Number of query/key/value heads.
            use_attn_bias: Whether attention projections include bias parameters.
            name: Optional module scope name.
        """
        super().__init__(name=name)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.use_attn_bias = use_attn_bias

    @linen.compact
    def __call__(self, x: JaxArray) -> JaxArray:
        """Apply `Embed -> MultiHeadDotProductAttention -> LayerNorm -> Dense`.

        Args:
            x: Integer token `JaxArray` of shape `(batch_size, seq_len)`.

        Returns:
            Logit `JaxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        emb = linen.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            embedding_init=flax_ones_init,
            name="emb",
        )
        attn = linen.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.embed_dim,
            out_features=self.embed_dim,
            use_bias=self.use_attn_bias,
            kernel_init=flax_ones_init,
            out_kernel_init=flax_ones_init,
            decode=False,
            name="attn",
        )
        ln = linen.LayerNorm(epsilon=1e-5, name="ln")
        fc = linen.Dense(
            features=self.vocab_size,
            kernel_init=flax_ones_init,
            name="fc",
        )
        h = emb(x)
        attn_out = attn(h, h, h)
        normed = ln(h + attn_out)
        return as_jax(fc(normed))


def _param_dict_to_linen_nanogpt_variables(params: ParamDict) -> FrozenDict:
    """Pack flat `ParamDict` NanoGPT entries into a Linen `FrozenDict` variable tree.

    Args:
        params: Flat NanoGPT parameter dictionary (`emb`, `wq`, `wk`, `wv`, `wo`,
            `ln_gamma`, `ln_beta`, `w`, `b`).

    Returns:
        `FrozenDict` structured for `ZeroFlaxLinenNanoGPT.apply` and `.bind`.
    """
    return freeze(
        {
            "params": {
                "emb": {"embedding": params["emb"]},
                "attn": {
                    "query": {"kernel": params["wq"]},
                    "key": {"kernel": params["wk"]},
                    "value": {"kernel": params["wv"]},
                    "out": {"kernel": params["wo"]},
                },
                "ln": {"scale": params["ln_gamma"], "bias": params["ln_beta"]},
                "fc": {"kernel": params["w"], "bias": params["b"]},
            }
        }
    )


class ZeroFlaxLinenNanoGPTAdapter:
    """Stateless `.init` / `.apply` adapter backed by real `ZeroFlaxLinenNanoGPT`.

    Attributes:
        default_seed: Default integer seed used when called directly via `__call__`.
        linen_module: Underlying `ZeroFlaxLinenNanoGPT` (`zero_flax.linen.Module`).
    """

    def __init__(self, default_seed: int = 0) -> None:
        """Initialize the Linen NanoGPT adapter.

        Args:
            default_seed: Default seed used for direct `__call__` invocation.
        """
        with EagerExecutionScope(True):
            self.default_seed: int = default_seed
            self.linen_module: ZeroFlaxLinenNanoGPT = ZeroFlaxLinenNanoGPT(
                use_attn_bias=False
            )

    def init(self, key: JaxArray, x: JaxArray) -> ParamDict:
        """Initialize NanoGPT parameters via `ZeroFlaxLinenNanoGPT.init`.

        Args:
            key: PRNG key array.
            x: Sample integer token array of shape `(batch_size, seq_len)`.

        Returns:
            Initialized parameter dictionary (`emb`, `wq`, `wk`, `wv`, `wo`,
            `ln_gamma`, `ln_beta`, `w`, `b`).
        """
        with EagerExecutionScope(True):
            variables = self.linen_module.init(key, x)
            return {
                "emb": extract_linen_leaf(
                    variables, ("params", "emb", "embedding"), as_jax(jnp.ones((10, 4)))
                ),
                "wq": extract_linen_leaf(
                    variables,
                    ("params", "attn", "query", "kernel"),
                    as_jax(jnp.ones((4, 4))),
                ),
                "wk": extract_linen_leaf(
                    variables,
                    ("params", "attn", "key", "kernel"),
                    as_jax(jnp.ones((4, 4))),
                ),
                "wv": extract_linen_leaf(
                    variables,
                    ("params", "attn", "value", "kernel"),
                    as_jax(jnp.ones((4, 4))),
                ),
                "wo": extract_linen_leaf(
                    variables,
                    ("params", "attn", "out", "kernel"),
                    as_jax(jnp.ones((4, 4))),
                ),
                "ln_gamma": extract_linen_leaf(
                    variables, ("params", "ln", "scale"), as_jax(jnp.ones((4,)))
                ),
                "ln_beta": extract_linen_leaf(
                    variables, ("params", "ln", "bias"), as_jax(jnp.zeros((4,)))
                ),
                "w": extract_linen_leaf(
                    variables, ("params", "fc", "kernel"), as_jax(jnp.ones((4, 10)))
                ),
                "b": extract_linen_leaf(
                    variables, ("params", "fc", "bias"), as_jax(jnp.zeros((10,)))
                ),
            }

    def apply(
        self,
        params: ParamDict,
        x: JaxArray,
        use_running_average: bool = False,
    ) -> JaxArray:
        """Statelessly apply `ZeroFlaxLinenNanoGPT.apply` using explicit `params`.

        Args:
            params: Parameter dictionary returned by `init`.
            x: Integer token array of shape `(batch_size, seq_len)`.
            use_running_average: Unused flag accepted for Linen API parity.

        Returns:
            Output logit array of shape `(batch_size, seq_len, 10)`.
        """
        _ = use_running_average
        linen_vars = _param_dict_to_linen_nanogpt_variables(params)
        out = self.linen_module.apply(linen_vars, x, mutable=False)
        return as_jax(out[0] if isinstance(out, tuple) else out)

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
        with EagerExecutionScope(True):
            key = as_jax(random.PRNGKey(self.default_seed))
            params = self.init(key, x)
        return self.apply(params, x, use_running_average=use_running_average)


def get_zero_flax_linen_nanogpt() -> ZeroFlaxLinenNanoGPTAdapter:
    """Return a Linen-compatible Zero Flax NanoGPT adapter.

    Returns:
        Initialized `ZeroFlaxLinenNanoGPTAdapter`.
    """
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

    def __init__(self, attn_bias: bool = False) -> None:
        """Initialize the Zero MLX NanoGPT with deterministic weights.

        Args:
            attn_bias: Whether `MultiHeadAttention` allocates projection biases.
        """
        with EagerExecutionScope(True):
            zmx.random.seed(0)
            super().__init__()
            self.emb = mlx_nn.Embedding(10, 4)
            self.attn = mlx_nn.MultiHeadAttention(4, 2, bias=attn_bias)
            self.ln = mlx_nn.LayerNorm(4, eps=1e-5)
            self.fc = mlx_nn.Linear(4, 10)
            emb_rows = [
                [float((r * 4 + c + 1) * 0.05) for c in range(4)] for r in range(10)
            ]
            self.emb.weight = zmx.array(emb_rows)
            self.fc.weight = zmx.full((10, 4), 0.25)
            self.fc.bias = zmx.zeros((10,))

    def __call__(self, x: MlxArray) -> MlxArray:
        """Execute the forward pass of the Zero MLX NanoGPT in Eager or AoT mode.

        Args:
            x: Integer token `MlxArray` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `MlxArray` of shape `(batch_size, seq_len, 10)`.
        """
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
    with EagerExecutionScope(True):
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
@dataclass(frozen=True)
class _PaxNanoGptSublayers:
    """Immutable product type bundling initialized Praxis NanoGPT sublayers.

    Attributes:
        emb: Praxis token embedding layer.
        attn: Praxis multi-head attention layer.
        ln: Praxis layer normalization layer.
        fc: Praxis linear output head.
    """

    emb: PaxEmbedding
    attn: PaxDotProductAttention | PaxGroupedQueryAttention
    ln: PaxLayerNorm
    fc: PaxLinear


class ZeroPaxNanoGPT(BasePraxisLayer):
    """Zero Pax / Praxis NanoGPT layer subclassing `BasePraxisLayer`.

    Attributes:
        vocab_size: Vocabulary size for embeddings and output logits.
        hidden_dims: Hidden transformer embedding dimension.
        num_heads: Number of attention heads.
        dim_per_head: Feature dimension per attention head.
        direct_ln_scale: Whether `PaxLayerNorm` multiplies by `scale` directly.
        use_gqa_kernel: Whether to use `PaxGroupedQueryAttention` for exact QKV parity.
        emb: Praxis token embedding layer.
        attn: Praxis attention sublayer.
        ln: Praxis layer normalization layer.
        fc: Praxis linear output head.
    """

    vocab_size: int = 10
    hidden_dims: int = 4
    num_heads: int = 2
    dim_per_head: int = 2
    direct_ln_scale: bool = False
    use_gqa_kernel: bool = False
    emb: PaxEmbedding | None = None
    attn: PaxDotProductAttention | PaxGroupedQueryAttention | None = None
    ln: PaxLayerNorm | None = None
    fc: PaxLinear | None = None

    @property
    def is_setup(self) -> bool:
        """Return whether `setup` has been executed on this Praxis NanoGPT.

        Returns:
            `True` once all four sublayers have been instantiated.
        """
        return self.emb is not None

    def _ensure_sublayers(self) -> _PaxNanoGptSublayers:
        """Return the initialized `_PaxNanoGptSublayers` bundle, running `setup()`.

        Returns:
            Concrete `_PaxNanoGptSublayers` record with all four Praxis sublayers.
        """
        if (
            self.emb is not None
            and self.attn is not None
            and self.ln is not None
            and self.fc is not None
        ):
            return _PaxNanoGptSublayers(
                emb=self.emb,
                attn=self.attn,
                ln=self.ln,
                fc=self.fc,
            )
        attn_layer: PaxDotProductAttention | PaxGroupedQueryAttention = (
            PaxGroupedQueryAttention(
                input_dim=self.hidden_dims,
                hidden_dim=self.hidden_dims,
                num_heads=self.num_heads,
                num_kv_heads=self.num_heads,
                dim_per_head=self.dim_per_head,
                use_bias=False,
            )
            if self.use_gqa_kernel
            else PaxDotProductAttention(
                input_dim=self.hidden_dims,
                hidden_dim=self.hidden_dims,
                num_heads=self.num_heads,
                dim_per_head=self.dim_per_head,
            )
        )
        created = _PaxNanoGptSublayers(
            emb=PaxEmbedding(
                num_classes=self.vocab_size,
                input_dims=self.hidden_dims,
            ),
            attn=attn_layer,
            ln=PaxLayerNorm(
                dim=self.hidden_dims,
                direct_scale=self.direct_ln_scale,
                epsilon=1e-5,
            ),
            fc=PaxLinear(
                input_dims=self.hidden_dims,
                output_dims=self.vocab_size,
            ),
        )
        self.emb = created.emb
        self.attn = created.attn
        self.ln = created.ln
        self.fc = created.fc
        self._is_setup = True
        self._sync_declared_sublayers()
        return created

    def setup(self) -> None:
        """Configure the Praxis sublayers for NanoGPT."""
        _ = self._ensure_sublayers()

    def __call__(
        self,
        inputs: PaxTensorOrScalar,
        *args: PaxTensorOrScalar,
        **kwargs: PaxTensorOrScalar,
    ) -> PaxTensor:
        """Run the forward pass of the Zero Pax NanoGPT in Eager or AoT mode.

        Args:
            inputs: Integer token `PaxTensor` of shape `(batch_size, seq_len)`.
            *args: Unused additional positional operands.
            **kwargs: Unused additional keyword operands.

        Returns:
            Output logit `PaxTensor` of shape `(batch_size, seq_len, 10)`.
        """
        _ = args, kwargs
        sub = self._ensure_sublayers()
        ids_t = self._to_tensor(inputs)
        b_head = self.get_variable("b_head", (self.vocab_size,))
        h = sub.emb(ids_t)
        attn_out = sub.attn(h, h, h)
        h_norm = sub.ln(h + attn_out)
        out: PaxTensor = sub.fc(h_norm) + b_head
        return out


def get_zero_pax_nanogpt() -> ZeroPaxNanoGPT:
    """Construct and return a `ZeroPaxNanoGPT` layer.

    Returns:
        Initialized `ZeroPaxNanoGPT` Praxis layer.
    """
    with EagerExecutionScope(True):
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


def _jax_to_pax_gpt(arr: JaxArray) -> PaxTensor:
    """Convert a `JaxArray` into a `PaxTensor` via `ZERO_PAX_TENSOR_ISO`.

    Args:
        arr: Source `JaxArray`.

    Returns:
        Zero-copy wrapped `PaxTensor`.
    """
    _ = ZERO_PAX_TENSOR_ISO
    return PaxTensor.from_compiler_tensor(to_compiler_tensor(arr))


def _jax_to_keras_gpt(arr: JaxArray, dtype: str = "float32") -> KerasTensor:
    """Convert a `JaxArray` into a `KerasTensor` via `KERAS_FRONTEND_CONTRACT`.

    Args:
        arr: Source `JaxArray`.
        dtype: Target Keras dtype string.

    Returns:
        Concrete `KerasTensor` wrapping `arr`'s compiler tensor.
    """
    return KerasTensor(
        shape=concrete_jax_shape(arr),
        dtype=dtype,
        data=to_compiler_tensor(arr),
    )


def _build_jax_pure_nanogpt_module(
    weights: CanonicalNanoGptWeights,
) -> PurePyTreeModule:
    """Build a `PurePyTreeModule` wrapping pure `zero_jax` NanoGPT forward pass.

    Args:
        weights: Canonical NanoGPT weight bundle.

    Returns:
        `PurePyTreeModule` ready for `ZERO_JAX_DIALECT_CONTRACT` AoT tracing.
    """
    params_tree: dict[str, SwitcherooTensor] = {
        "emb": to_compiler_tensor(weights.emb),
        "wq": to_compiler_tensor(weights.wq),
        "wk": to_compiler_tensor(weights.wk),
        "wv": to_compiler_tensor(weights.wv),
        "wo": to_compiler_tensor(weights.wo),
        "ln_gamma": to_compiler_tensor(weights.ln_scale),
        "ln_beta": to_compiler_tensor(weights.ln_bias),
        "w": to_compiler_tensor(weights.w_head),
        "b": to_compiler_tensor(weights.b_head),
    }

    def pure_forward(
        p_tree: TensorTree,
        b_tree: TensorTree,
        inputs: tuple[SwitcherooTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute pure `zero_jax` NanoGPT forward pass on compiler `Tensor` trees.

        Args:
            p_tree: Mapping of NanoGPT parameter `SwitcherooTensor` leaves.
            b_tree: Non-trainable buffer `TensorTree`.
            inputs: Single-element input tuple `(token_ids_tensor,)`.

        Returns:
            `Ok((output_tensor, b_tree))` or `Err(InvariantViolationFault)`.
        """
        if not isinstance(p_tree, Mapping) or len(inputs) == 0:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_zoo.nanogpt.jax",
                    invariant="valid_pytree_inputs",
                    context="Expected mapping params and non-empty inputs.",
                )
            )
        jax_params: ParamDict = {
            k: JaxArray(v) for k, v in p_tree.items() if isinstance(v, SwitcherooTensor)
        }
        out_jax = _jax_nanogpt_forward(jax_params, JaxArray(inputs[0]))
        return Ok((to_compiler_tensor(out_jax), b_tree))

    return PurePyTreeModule(params=params_tree, buffers={}, forward_fn=pure_forward)


def build_canonical_nanogpt_specs(
    seed: int = 42,
) -> dict[FrontendDialectId, ZooWorkloadDialectSpec]:
    """Build 8-dialect dual-mode (Eager + AoT) NanoGPT specs with shared weights.

    Injects identical embeddings, 2-head attention projections, LayerNorm, and LM head
    weights across all 8 dialects (`flax_nnx`, `flax_linen`, `zero_pax`, `zero_jax`,
    `zero_keras`, `zero_mlx`, `zero_torch`, `zero_tensorflow`).

    Args:
        seed: Deterministic integer seed for weights.

    Returns:
        Mapping from each `FrontendDialectId` to its `ZooWorkloadDialectSpec`.
    """
    with EagerExecutionScope(True):
        weights = build_canonical_nanogpt_weights(seed=seed)
        tokens_jax = as_jax(
            jnp.asarray([[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]], dtype=jnp.int32)
        )
        tokens_sw = to_compiler_tensor(tokens_jax)

        wq_3d = as_jax(jnp.reshape(weights.wq, (4, 2, 2)))
        wk_3d = as_jax(jnp.reshape(weights.wk, (4, 2, 2)))
        wv_3d = as_jax(jnp.reshape(weights.wv, (4, 2, 2)))
        wo_3d = as_jax(jnp.reshape(weights.wo, (2, 2, 4)))

        # 1. Flax NNX
        nnx_model = ZeroFlaxNNXNanoGPT(rngs=nnx.Rngs(seed), use_attn_bias=False)
        nnx_model.emb.embedding.value = weights.emb
        nnx_model.attn.query.kernel.value = wq_3d
        nnx_model.attn.key.kernel.value = wk_3d
        nnx_model.attn.value.kernel.value = wv_3d
        nnx_model.attn.out.kernel.value = wo_3d
        nnx_ln_s = raise_on_zoo_err(
            require_initialized(nnx_model.ln.scale, "nnx.ln.scale")
        )
        nnx_ln_b = raise_on_zoo_err(
            require_initialized(nnx_model.ln.bias, "nnx.ln.bias")
        )
        nnx_fc_b = raise_on_zoo_err(
            require_initialized(nnx_model.fc.bias, "nnx.fc.bias")
        )
        nnx_ln_s.value = weights.ln_scale
        nnx_ln_b.value = weights.ln_bias
        nnx_model.fc.kernel.value = weights.w_head
        nnx_fc_b.value = weights.b_head

        # 2. Flax Linen bound module
        linen_mod = ZeroFlaxLinenNanoGPT(use_attn_bias=False)
        linen_vars = _param_dict_to_linen_nanogpt_variables(
            {
                "emb": weights.emb,
                "wq": weights.wq,
                "wk": weights.wk,
                "wv": weights.wv,
                "wo": weights.wo,
                "ln_gamma": weights.ln_scale,
                "ln_beta": weights.ln_bias,
                "w": weights.w_head,
                "b": weights.b_head,
            }
        )
        linen_bound = linen_mod.bind(linen_vars)

        # 3. Pax / Praxis
        pax_model = ZeroPaxNanoGPT(direct_ln_scale=True, use_gqa_kernel=True)
        pax_model.setup()
        tokens_pax = _jax_to_pax_gpt(tokens_jax)
        _ = pax_model(tokens_pax)
        pax_sub = pax_model._ensure_sublayers()
        pax_sub.emb.register_parameter("w", _jax_to_pax_gpt(weights.emb))
        pax_sub.attn.register_parameter("w_q", _jax_to_pax_gpt(wq_3d))
        pax_sub.attn.register_parameter("w_k", _jax_to_pax_gpt(wk_3d))
        pax_sub.attn.register_parameter("w_v", _jax_to_pax_gpt(wv_3d))
        pax_sub.attn.register_parameter("w_o", _jax_to_pax_gpt(wo_3d))
        pax_sub.ln.register_parameter("scale", _jax_to_pax_gpt(weights.ln_scale))
        pax_sub.ln.register_parameter("bias", _jax_to_pax_gpt(weights.ln_bias))
        pax_sub.fc.register_parameter("w", _jax_to_pax_gpt(weights.w_head))
        pax_model.register_parameter("b_head", _jax_to_pax_gpt(weights.b_head))

        # 4. Pure JAX
        jax_params: ParamDict = {
            "emb": weights.emb,
            "wq": weights.wq,
            "wk": weights.wk,
            "wv": weights.wv,
            "wo": weights.wo,
            "ln_gamma": weights.ln_scale,
            "ln_beta": weights.ln_bias,
            "w": weights.w_head,
            "b": weights.b_head,
        }
        jax_pure_mod = _build_jax_pure_nanogpt_module(weights)

        # 5. Keras
        keras_model = ZeroKerasNanoGPT(use_attn_bias=False)
        tokens_keras = _jax_to_keras_gpt(tokens_jax, dtype="int32")
        _ = keras_model(tokens_keras)
        assign_keras_var(keras_model.emb.embeddings, _jax_to_keras_gpt(weights.emb))
        qd = raise_on_zoo_err(
            require_initialized(keras_model.attn.query_dense, "keras.attn.query_dense")
        )
        kd = raise_on_zoo_err(
            require_initialized(keras_model.attn.key_dense, "keras.attn.key_dense")
        )
        vd = raise_on_zoo_err(
            require_initialized(keras_model.attn.value_dense, "keras.attn.value_dense")
        )
        od = raise_on_zoo_err(
            require_initialized(
                keras_model.attn.output_dense, "keras.attn.output_dense"
            )
        )
        assign_keras_var(qd.kernel, _jax_to_keras_gpt(wq_3d))
        assign_keras_var(kd.kernel, _jax_to_keras_gpt(wk_3d))
        assign_keras_var(vd.kernel, _jax_to_keras_gpt(wv_3d))
        assign_keras_var(od.kernel, _jax_to_keras_gpt(wo_3d))
        assign_keras_var(keras_model.ln.gamma, _jax_to_keras_gpt(weights.ln_scale))
        assign_keras_var(keras_model.ln.beta, _jax_to_keras_gpt(weights.ln_bias))
        assign_keras_var(keras_model.fc.kernel, _jax_to_keras_gpt(weights.w_head))
        assign_keras_var(keras_model.fc.bias, _jax_to_keras_gpt(weights.b_head))

        # 6. MLX
        mlx_model = ZeroMlxNanoGPT(attn_bias=False)
        mlx_model.emb.weight = MlxArray(to_compiler_tensor(weights.emb))
        mlx_qp = mlx_nn.Linear(4, 4, bias=False)
        mlx_kp = mlx_nn.Linear(4, 4, bias=False)
        mlx_vp = mlx_nn.Linear(4, 4, bias=False)
        mlx_op = mlx_nn.Linear(4, 4, bias=False)
        mlx_qp.weight = MlxArray(to_compiler_tensor(as_jax(jnp.transpose(weights.wq))))
        mlx_kp.weight = MlxArray(to_compiler_tensor(as_jax(jnp.transpose(weights.wk))))
        mlx_vp.weight = MlxArray(to_compiler_tensor(as_jax(jnp.transpose(weights.wv))))
        mlx_op.weight = MlxArray(to_compiler_tensor(as_jax(jnp.transpose(weights.wo))))
        mlx_model.attn.query_proj = mlx_qp
        mlx_model.attn.key_proj = mlx_kp
        mlx_model.attn.value_proj = mlx_vp
        mlx_model.attn.out_proj = mlx_op
        mlx_model.ln.weight = MlxArray(to_compiler_tensor(weights.ln_scale))
        mlx_model.ln.bias = MlxArray(to_compiler_tensor(weights.ln_bias))
        mlx_model.fc.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.w_head)))
        )
        mlx_model.fc.bias = MlxArray(to_compiler_tensor(weights.b_head))
        tokens_mlx = MlxArray(tokens_sw)

        # 7. PyTorch
        torch_model = ZeroPyTorchNanoGPT(attn_bias=False)
        torch_model.eval()
        pt_emb = raise_on_zoo_err(
            require_initialized(torch_model.emb.weight, "pt.emb.weight")
        )
        pt_in_proj = raise_on_zoo_err(
            require_initialized(
                torch_model.attn.in_proj_weight, "pt.attn.in_proj_weight"
            )
        )
        pt_out_proj = raise_on_zoo_err(
            require_initialized(
                torch_model.attn.out_proj.weight, "pt.attn.out_proj.weight"
            )
        )
        pt_ln_w = raise_on_zoo_err(
            require_initialized(torch_model.ln.weight, "pt.ln.weight")
        )
        pt_ln_b = raise_on_zoo_err(
            require_initialized(torch_model.ln.bias, "pt.ln.bias")
        )
        pt_fc_w = raise_on_zoo_err(
            require_initialized(torch_model.fc.weight, "pt.fc.weight")
        )
        pt_fc_b = raise_on_zoo_err(
            require_initialized(torch_model.fc.bias, "pt.fc.bias")
        )
        qkv_concat = as_jax(
            jnp.concatenate(
                [
                    jnp.transpose(weights.wq),
                    jnp.transpose(weights.wk),
                    jnp.transpose(weights.wv),
                ],
                axis=0,
            )
        )
        pt_emb.copy_(TorchTensor(to_compiler_tensor(weights.emb)))
        pt_in_proj.copy_(TorchTensor(to_compiler_tensor(qkv_concat)))
        pt_out_proj.copy_(
            TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.wo))))
        )
        pt_ln_w.copy_(TorchTensor(to_compiler_tensor(weights.ln_scale)))
        pt_ln_b.copy_(TorchTensor(to_compiler_tensor(weights.ln_bias)))
        pt_fc_w.copy_(
            TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.w_head))))
        )
        pt_fc_b.copy_(TorchTensor(to_compiler_tensor(weights.b_head)))
        tokens_torch = TorchTensor(tokens_sw)

        # 8. TensorFlow
        tf_model = ZeroTensorFlowNanoGPT()
        tf_model.emb.assign(wrap_tf_tensor(to_compiler_tensor(weights.emb)))
        tf_model.wq.assign(wrap_tf_tensor(to_compiler_tensor(weights.wq)))
        tf_model.wk.assign(wrap_tf_tensor(to_compiler_tensor(weights.wk)))
        tf_model.wv.assign(wrap_tf_tensor(to_compiler_tensor(weights.wv)))
        tf_model.wo.assign(wrap_tf_tensor(to_compiler_tensor(weights.wo)))
        tf_model.ln_gamma.assign(wrap_tf_tensor(to_compiler_tensor(weights.ln_scale)))
        tf_model.ln_beta.assign(wrap_tf_tensor(to_compiler_tensor(weights.ln_bias)))
        tf_model.w_fc.assign(wrap_tf_tensor(to_compiler_tensor(weights.w_head)))
        tf_model.b_fc.assign(wrap_tf_tensor(to_compiler_tensor(weights.b_head)))
        tokens_tf = wrap_tf_tensor(tokens_sw)

    def _run_nnx() -> JaxArray:
        """Execute Flax NNX NanoGPT eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 5, 10)`.
        """
        return nnx_model(tokens_jax)

    def _trace_nnx() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace Flax NNX NanoGPT to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_nnx()
        return trace_module_with_dialect_contract(
            ZERO_FLAX_DIALECT_CONTRACT,
            nnx_model,
            (tokens_sw,),
            ref,
            "nanogpt",
            "flax_nnx",
        )

    def _run_linen() -> JaxArray:
        """Execute bound Flax Linen NanoGPT eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 5, 10)`.
        """
        return as_jax(linen_bound(tokens_jax))

    def _trace_linen() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace bound Flax Linen NanoGPT to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_linen()
        return trace_module_with_dialect_contract(
            ZERO_FLAX_DIALECT_CONTRACT,
            linen_bound,
            (tokens_sw,),
            ref,
            "nanogpt",
            "flax_linen",
        )

    def _run_pax() -> JaxArray:
        """Execute Praxis NanoGPT eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 5, 10)`.
        """
        return to_jax_array(pax_model(tokens_pax))

    def _trace_pax() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace Praxis NanoGPT to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_pax()
        return trace_module_with_dialect_contract(
            ZERO_PAX_DIALECT_CONTRACT,
            pax_model,
            (tokens_sw,),
            ref,
            "nanogpt",
            "zero_pax",
        )

    def _run_jax() -> JaxArray:
        """Execute pure `zero_jax` NanoGPT eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 5, 10)`.
        """
        return _jax_nanogpt_forward(jax_params, tokens_jax)

    def _trace_jax() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace pure `zero_jax` NanoGPT to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_jax()
        return trace_module_with_dialect_contract(
            ZERO_JAX_DIALECT_CONTRACT,
            jax_pure_mod,
            (tokens_sw,),
            ref,
            "nanogpt",
            "zero_jax",
        )

    def _run_keras() -> JaxArray:
        """Execute `zero_keras` NanoGPT eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 5, 10)`.
        """
        return to_jax_array(keras_model(tokens_keras))

    def _trace_keras() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_keras` NanoGPT to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_keras()
        return trace_module_with_dialect_contract(
            KERAS_FRONTEND_CONTRACT,
            keras_model,
            (tokens_sw,),
            ref,
            "nanogpt",
            "zero_keras",
        )

    def _run_mlx() -> JaxArray:
        """Execute `zero_mlx` NanoGPT eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 5, 10)`.
        """
        return to_jax_array(mlx_model(tokens_mlx))

    def _trace_mlx() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_mlx` NanoGPT to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_mlx()
        return trace_module_with_dialect_contract(
            ZERO_MLX_DIALECT_CONTRACT,
            mlx_model,
            (tokens_sw,),
            ref,
            "nanogpt",
            "zero_mlx",
        )

    def _run_torch() -> JaxArray:
        """Execute `zero_torch` NanoGPT eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 5, 10)`.
        """
        return to_jax_array(torch_model(tokens_torch))

    def _trace_torch() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_torch` NanoGPT to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_torch()
        return trace_module_with_dialect_contract(
            ZERO_TORCH_DIALECT_CONTRACT,
            torch_model,
            (tokens_sw,),
            ref,
            "nanogpt",
            "zero_torch",
        )

    def _run_tf() -> JaxArray:
        """Execute `zero_tensorflow` NanoGPT eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 5, 10)`.
        """
        return to_jax_array(tf_model(tokens_tf))

    def _trace_tf() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_tensorflow` NanoGPT to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_tf()
        return trace_module_with_dialect_contract(
            TENSORFLOW_FRONTEND_CONTRACT,
            tf_model,
            (tokens_sw,),
            ref,
            "nanogpt",
            "zero_tensorflow",
        )

    return {
        "flax_nnx": ZooWorkloadDialectSpec(
            workload="nanogpt",
            dialect="flax_nnx",
            eager_runner=_run_nnx,
            aot_tracer=_trace_nnx,
            semantic_contract=NANOGPT_SEMANTIC_CONTRACT,
        ),
        "flax_linen": ZooWorkloadDialectSpec(
            workload="nanogpt",
            dialect="flax_linen",
            eager_runner=_run_linen,
            aot_tracer=_trace_linen,
            semantic_contract=NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_pax": ZooWorkloadDialectSpec(
            workload="nanogpt",
            dialect="zero_pax",
            eager_runner=_run_pax,
            aot_tracer=_trace_pax,
            semantic_contract=NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_jax": ZooWorkloadDialectSpec(
            workload="nanogpt",
            dialect="zero_jax",
            eager_runner=_run_jax,
            aot_tracer=_trace_jax,
            semantic_contract=NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_keras": ZooWorkloadDialectSpec(
            workload="nanogpt",
            dialect="zero_keras",
            eager_runner=_run_keras,
            aot_tracer=_trace_keras,
            semantic_contract=NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_mlx": ZooWorkloadDialectSpec(
            workload="nanogpt",
            dialect="zero_mlx",
            eager_runner=_run_mlx,
            aot_tracer=_trace_mlx,
            semantic_contract=NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_torch": ZooWorkloadDialectSpec(
            workload="nanogpt",
            dialect="zero_torch",
            eager_runner=_run_torch,
            aot_tracer=_trace_torch,
            semantic_contract=NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_tensorflow": ZooWorkloadDialectSpec(
            workload="nanogpt",
            dialect="zero_tensorflow",
            eager_runner=_run_tf,
            aot_tracer=_trace_tf,
            semantic_contract=NANOGPT_SEMANTIC_CONTRACT,
        ),
    }


__all__ = [
    "CanonicalNanoGptWeights",
    "NANOGPT_SEMANTIC_CONTRACT",
    "ZeroFlaxLinenNanoGPT",
    "ZeroFlaxLinenNanoGPTAdapter",
    "ZeroFlaxNNXNanoGPT",
    "ZeroKerasNanoGPT",
    "ZeroMlxNanoGPT",
    "ZeroPaxNanoGPT",
    "ZeroPyTorchNanoGPT",
    "ZeroTensorFlowNanoGPT",
    "build_canonical_nanogpt_specs",
    "build_canonical_nanogpt_weights",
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
