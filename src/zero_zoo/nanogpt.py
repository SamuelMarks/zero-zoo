"""Canonical 8-dialect causal NanoGPT (`Embed -> MHA -> LayerNorm -> Linear`) suite."""

from __future__ import annotations

import zero_jax.nn as jnn
import zero_jax.numpy as jnp
import zero_keras
import zero_mlx.nn as mlx_nn
import zero_tensorflow as ztf
from ml_switcheroo_compiler.serialization.codecs import FrozenTensorArchive
from ml_switcheroo_compiler.verification import (
    IrSemanticContract,
    build_seeded_tensor_archive,
    generate_seeded_int_tensor,
)
from ml_switcheroo_types import SpatialLayout
from zero_flax import linen, nnx
from zero_flax._algebra import (
    ZERO_FLAX_DIALECT_CONTRACT,
    hydrate_linen_variables_from_archive,
    hydrate_nnx_module_from_archive,
)
from zero_jax import lax as jlax
from zero_jax._algebra import (
    ZERO_JAX_DIALECT_CONTRACT,
    hydrate_jax_params_from_archive,
    wrap_jax_model_pair,
)
from zero_jax.numpy import ndarray as JaxArray
from zero_keras import layers as keras_layers
from zero_keras.contracts import (
    KERAS_FRONTEND_CONTRACT,
    hydrate_keras_layer_from_archive,
)
from zero_keras.core_layers import NestedTensorLike
from zero_keras.types import ConfigValue, TensorLike
from zero_mlx._contracts import (
    ZERO_MLX_DIALECT_CONTRACT,
    hydrate_mlx_module_from_archive,
)
from zero_mlx.array import array as MlxArray
from zero_pax._algebra import (
    ZERO_PAX_DIALECT_CONTRACT,
    hydrate_pax_layer_from_archive,
)
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.layers import Bias as PaxBias
from zero_pax.praxis.layers import Embedding as PaxEmbedding
from zero_pax.praxis.layers import GroupedQueryAttention as PaxGroupedQueryAttention
from zero_pax.praxis.layers import LayerNorm as PaxLayerNorm
from zero_pax.praxis.layers import Linear as PaxLinear
from zero_pax.types import Tensor as PaxTensor
from zero_pax.types import TensorOrScalar as PaxTensorOrScalar
from zero_tensorflow.contracts import (
    TENSORFLOW_FRONTEND_CONTRACT,
    hydrate_tf_module_from_archive,
)
from zero_tensorflow.core_tensor import Tensor as TfTensor
from zero_torch import nn as torch_nn
from zero_torch._algebra import (
    ZERO_TORCH_DIALECT_CONTRACT,
    hydrate_torch_module_from_archive,
)
from zero_torch.tensor import Tensor as TorchTensor

from ._errors import unwrap_or_raise_compiler
from ._registry import DialectId, ZooDialectWorkload, ZooModelSuite, ZooWorkloadEntry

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

_NANOGPT_WEIGHT_SPECS: dict[str, tuple[int, ...]] = {
    "emb": (10, 4),
    "wq": (4, 4),
    "wk": (4, 4),
    "wv": (4, 4),
    "wo": (4, 4),
    "ln_scale": (4,),
    "ln_bias": (4,),
    "w_head": (4, 10),
    "b_head": (10,),
}


def build_nanogpt_archive(seed: int = 42) -> FrozenTensorArchive:
    """Build a deterministic `FrozenTensorArchive` for the 8-dialect NanoGPT workload.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Canonical `FrozenTensorArchive` for NanoGPT (`vocab=10, d=4, heads=2`).
    """
    base = build_seeded_tensor_archive(_NANOGPT_WEIGHT_SPECS, seed=seed, scale=0.3)
    raw = dict(base.to_dict())
    raw["ln_scale"] = tuple(1.0 + v * 0.25 for v in raw["ln_scale"])
    return FrozenTensorArchive.from_dict(raw)


class ZeroFlaxNNXNanoGPT(nnx.Module):
    """Causal NanoGPT decoder block implemented in `zero_flax.nnx`."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Construct `ZeroFlaxNNXNanoGPT` sublayers.

        Args:
            rngs: `nnx.Rngs` PRNG container.
        """
        super().__init__()
        self.emb = self.register_child("emb", nnx.Embed(10, 4, rngs=rngs))
        self.attn = self.register_child(
            "attn",
            nnx.MultiHeadAttention(
                num_heads=2,
                in_features=4,
                qkv_features=4,
                out_features=4,
                use_bias=False,
                is_causal=True,
                rngs=rngs,
            ),
        )
        self.ln = self.register_child("ln", nnx.LayerNorm(4, epsilon=1e-5, rngs=rngs))
        self.head = self.register_child("head", nnx.Linear(4, 10, rngs=rngs))

    def __call__(self, token_ids: JaxArray) -> JaxArray:
        """Run NanoGPT forward pass on `(B, T)` integer `token_ids`.

        Args:
            token_ids: Integer token ID `JaxArray` of shape `(B, T)`.

        Returns:
            Output vocabulary logits `JaxArray` of shape `(B, T, 10)`.
        """
        x = self.emb(token_ids)
        h = x + self.attn(x, is_causal=True)
        return self.head(self.ln(h))


class ZeroFlaxLinenNanoGPT(linen.Module):
    """Causal NanoGPT decoder block implemented in `zero_flax.linen`."""

    @linen.compact
    def __call__(self, token_ids: JaxArray) -> JaxArray:
        """Run Linen NanoGPT forward pass on `(B, T)` integer `token_ids`.

        Args:
            token_ids: Integer token ID `JaxArray` of shape `(B, T)`.

        Returns:
            Output vocabulary logits `JaxArray` of shape `(B, T, 10)`.
        """
        x = linen.Embed(num_embeddings=10, features=4, name="emb")(token_ids)
        attn_out = linen.MultiHeadDotProductAttention(
            num_heads=2,
            qkv_features=4,
            out_features=4,
            use_bias=False,
            is_causal=True,
            name="attn",
        )(x, is_causal=True)
        h = linen.LayerNorm(epsilon=1e-5, name="ln")(x + attn_out)
        return linen.Dense(10, name="head")(h)


class ZeroPaxNanoGPT(BasePraxisLayer):
    """Causal NanoGPT decoder block implemented in `zero_pax.praxis`."""

    def setup(self) -> None:
        """Register eager Praxis embedding, causal attention, LayerNorm, and LM head."""
        self.register_sublayer("emb", PaxEmbedding(num_classes=10, input_dims=4))
        self.register_sublayer(
            "attn",
            PaxGroupedQueryAttention(
                input_dim=4,
                hidden_dim=4,
                num_heads=2,
                num_kv_heads=2,
                dim_per_head=2,
                use_bias=False,
                is_causal=True,
            ),
        )
        self.register_sublayer(
            "ln",
            PaxLayerNorm(dim=4, epsilon=1e-5, direct_scale=True),
        )
        self.register_sublayer("head", PaxLinear(input_dims=4, output_dims=10))
        self.register_sublayer("head_bias", PaxBias(dims=10))

    def __call__(
        self,
        inputs: PaxTensorOrScalar,
        *args: PaxTensorOrScalar,
        **kwargs: PaxTensorOrScalar,
    ) -> PaxTensor:
        """Run Praxis NanoGPT forward pass on `(B, T)` integer `inputs`.

        Args:
            inputs: Integer token ID `PaxTensor` of shape `(B, T)`.
            *args: Unused variadic positional Praxis arguments.
            **kwargs: Unused variadic keyword Praxis arguments.

        Returns:
            Output vocabulary logits `PaxTensor` of shape `(B, T, 10)`.
        """
        _ = (args, kwargs)
        x = self.sublayers["emb"](inputs)
        h = x + self.sublayers["attn"](x)
        return self.sublayers["head_bias"](
            self.sublayers["head"](self.sublayers["ln"](h))
        )


def _jax_nanogpt_forward(
    params: dict[str, JaxArray],
    token_ids: JaxArray,
) -> JaxArray:
    """Pure functional `zero_jax` NanoGPT forward pass on `(B, T)` `token_ids`.

    Args:
        params: Parameter dictionary hydrated from `FrozenTensorArchive`.
        token_ids: Integer token ID `JaxArray` of shape `(B, T)`.

    Returns:
        Output vocabulary logits `JaxArray` of shape `(B, T, 10)`.
    """
    batch, seq_len = token_ids.concrete_shape
    x = params["emb"][token_ids]
    q = jnp.reshape(jnp.matmul(x, params["wq"]), (batch, seq_len, 2, 2))
    k = jnp.reshape(jnp.matmul(x, params["wk"]), (batch, seq_len, 2, 2))
    v = jnp.reshape(jnp.matmul(x, params["wv"]), (batch, seq_len, 2, 2))
    ctx = jnp.reshape(
        jnn.dot_product_attention(q, k, v, is_causal=True),
        (batch, seq_len, 4),
    )
    h = x + jnp.matmul(ctx, params["wo"])
    mean = jnp.mean(h, axis=-1, keepdims=True)
    diff = h - mean
    var = jnp.mean(diff * diff, axis=-1, keepdims=True)
    normed = diff * jlax.rsqrt(var + 1e-5) * params["ln_scale"] + params["ln_bias"]
    return jnp.matmul(normed, params["w_head"]) + params["b_head"]


class ZeroKerasNanoGPT(keras_layers.Layer):
    """Causal NanoGPT decoder block implemented in `zero_keras`."""

    def __init__(self) -> None:
        """Construct `ZeroKerasNanoGPT` sublayers."""
        super().__init__(name="zero_keras_nanogpt")
        self.emb = keras_layers.Embedding(10, 4, name="emb")
        self.attn = keras_layers.GroupedQueryAttention(
            head_dim=2,
            num_query_heads=2,
            num_key_value_heads=2,
            use_bias=False,
            max_seq_len=16,
            use_causal_mask=True,
            name="attn",
        )
        self.ln = keras_layers.LayerNormalization(epsilon=1e-5, name="ln")
        self.head = keras_layers.Dense(10, name="head")

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run Keras NanoGPT forward pass on `(B, T)` integer `inputs`.

        Args:
            inputs: Integer token ID tensor of shape `(B, T)`.
            *args: Unused positional Keras arguments.
            **kwargs: Unused keyword Keras arguments.

        Returns:
            Output vocabulary logits tensor of shape `(B, T, 10)`.
        """
        _ = (args, kwargs)
        x = self.emb(inputs)
        h = zero_keras.ops.add(x, self.attn(x, x))
        return self.head(self.ln(h))


class ZeroMlxNanoGPT(mlx_nn.Module):
    """Causal NanoGPT decoder block implemented in `zero_mlx.nn`."""

    def __init__(self) -> None:
        """Construct `ZeroMlxNanoGPT` sublayers."""
        super().__init__()
        self.emb = mlx_nn.Embedding(10, 4)
        self.attn = mlx_nn.GroupedQueryAttention(
            4,
            2,
            num_kv_heads=2,
            head_dim=2,
            bias=False,
            max_seq_len=16,
            is_causal=True,
        )
        self.ln = mlx_nn.LayerNorm(4, eps=1e-5)
        self.head = mlx_nn.Linear(4, 10)

    def __call__(self, token_ids: MlxArray) -> MlxArray:
        """Run MLX NanoGPT forward pass on `(B, T)` integer `token_ids`.

        Args:
            token_ids: Integer token ID `MlxArray` of shape `(B, T)`.

        Returns:
            Output vocabulary logits `MlxArray` of shape `(B, T, 10)`.
        """
        x = self.emb(token_ids)
        return self.head(self.ln(x + self.attn(x)))


class ZeroPyTorchNanoGPT(torch_nn.Module):
    """Causal NanoGPT decoder block implemented in `zero_torch.nn`."""

    def __init__(self) -> None:
        """Construct `ZeroPyTorchNanoGPT` sublayers."""
        super().__init__()
        self.emb = torch_nn.Embedding(10, 4)
        self.attn = torch_nn.GroupedQueryAttention(
            4,
            2,
            num_kv_heads=2,
            head_dim=2,
            bias=False,
            max_seq_len=16,
            is_causal=True,
        )
        self.ln = torch_nn.LayerNorm(4, eps=1e-5)
        self.head = torch_nn.Linear(4, 10)

    def forward(self, token_ids: TorchTensor) -> TorchTensor:
        """Run PyTorch NanoGPT forward pass on `(B, T)` integer `token_ids`.

        Args:
            token_ids: Integer token ID `TorchTensor` of shape `(B, T)`.

        Returns:
            Output vocabulary logits `TorchTensor` of shape `(B, T, 10)`.
        """
        x = self.emb(token_ids)
        return self.head(self.ln(x + self.attn(x)))


class ZeroTensorFlowNanoGPT(ztf.Module):
    """Causal NanoGPT decoder block implemented in `zero_tensorflow`."""

    def __init__(self) -> None:
        """Construct `ZeroTensorFlowNanoGPT` with `TfTensor`-typed Keras layers."""
        super().__init__(name="zero_tf_nanogpt")
        self.emb = ztf.keras.layers.Embedding(10, 4, name="emb")
        self.attn = ztf.keras.layers.GroupedQueryAttention(
            head_dim=2,
            num_query_heads=2,
            num_key_value_heads=2,
            use_bias=False,
            max_seq_len=16,
            use_causal_mask=True,
            name="attn",
        )
        self.ln = ztf.keras.layers.LayerNormalization(epsilon=1e-5, name="ln")
        self.head = ztf.keras.layers.Dense(10, name="head")

    def __call__(self, token_ids: TfTensor) -> TfTensor:
        """Run TensorFlow NanoGPT forward pass on `(B, T)` integer `token_ids`.

        Args:
            token_ids: Integer token ID `TfTensor` of shape `(B, T)`.

        Returns:
            Output vocabulary logits `TfTensor` of shape `(B, T, 10)`.
        """
        x = self.emb(token_ids)
        return self.head(self.ln(x + self.attn(x, x)))


def build_nanogpt_suite(*, seed: int = 42) -> ZooModelSuite:
    """Build the 8-dialect `ZooModelSuite` for the canonical NanoGPT workload.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Hydrated 8-dialect `ZooModelSuite` for `'nanogpt'`.
    """
    archive = build_nanogpt_archive(seed=seed)
    tok_sample = (generate_seeded_int_tensor((2, 5), seed=seed + 303, low=0, high=10),)

    nnx_mod = ZeroFlaxNNXNanoGPT(rngs=nnx.Rngs(0))
    hydrate_nnx_module_from_archive(
        nnx_mod,
        archive,
        {
            "emb.embedding": "emb",
            "attn.query.kernel": "wq",
            "attn.key.kernel": "wk",
            "attn.value.kernel": "wv",
            "attn.out.kernel": "wo",
            "ln.scale": "ln_scale",
            "ln.bias": "ln_bias",
            "head.kernel": "w_head",
            "head.bias": "b_head",
        },
    )

    linen_mod = ZeroFlaxLinenNanoGPT()
    linen_vars = hydrate_linen_variables_from_archive(
        archive,
        {
            ("params", "emb", "embedding"): "emb",
            ("params", "attn", "query", "kernel"): "wq",
            ("params", "attn", "key", "kernel"): "wk",
            ("params", "attn", "value", "kernel"): "wv",
            ("params", "attn", "out", "kernel"): "wo",
            ("params", "ln", "scale"): "ln_scale",
            ("params", "ln", "bias"): "ln_bias",
            ("params", "head", "kernel"): "w_head",
            ("params", "head", "bias"): "b_head",
        },
        shapes={
            ("params", "emb", "embedding"): (10, 4),
            ("params", "attn", "query", "kernel"): (4, 4),
            ("params", "attn", "key", "kernel"): (4, 4),
            ("params", "attn", "value", "kernel"): (4, 4),
            ("params", "attn", "out", "kernel"): (4, 4),
            ("params", "ln", "scale"): (4,),
            ("params", "ln", "bias"): (4,),
            ("params", "head", "kernel"): (4, 10),
            ("params", "head", "bias"): (10,),
        },
    )

    pax_mod = ZeroPaxNanoGPT().eval()
    hydrate_pax_layer_from_archive(
        pax_mod,
        archive,
        {
            "emb/w": "emb",
            "attn/w_q": "wq",
            "attn/w_k": "wk",
            "attn/w_v": "wv",
            "attn/w_o": "wo",
            "ln/scale": "ln_scale",
            "ln/bias": "ln_bias",
            "head/w": "w_head",
            "head_bias/b": "b_head",
        },
    )

    jax_params = hydrate_jax_params_from_archive(archive, shapes=_NANOGPT_WEIGHT_SPECS)
    jax_mod = wrap_jax_model_pair(jax_params, _jax_nanogpt_forward)

    keras_slot_map = {
        "emb.embeddings": "emb",
        "attn.query_dense.kernel": "wq",
        "attn.key_dense.kernel": "wk",
        "attn.value_dense.kernel": "wv",
        "attn.output_dense.kernel": "wo",
        "ln.gamma": "ln_scale",
        "ln.beta": "ln_bias",
        "head.kernel": "w_head",
        "head.bias": "b_head",
    }
    keras_raw = ZeroKerasNanoGPT()
    _ = keras_raw(zero_keras.ops.ones((2, 5), dtype="int32"))
    keras_mod = unwrap_or_raise_compiler(
        hydrate_keras_layer_from_archive(keras_raw, archive, keras_slot_map),
        workload="nanogpt",
        dialect_or_backend="zero_keras",
    )

    mlx_raw = ZeroMlxNanoGPT()
    mlx_raw.eval()
    mlx_mod = unwrap_or_raise_compiler(
        hydrate_mlx_module_from_archive(
            mlx_raw,
            archive,
            {
                "emb.weight": "emb",
                "attn.query_proj.weight": "wq",
                "attn.key_proj.weight": "wk",
                "attn.value_proj.weight": "wv",
                "attn.out_proj.weight": "wo",
                "ln.weight": "ln_scale",
                "ln.bias": "ln_bias",
                "head.weight": "w_head",
                "head.bias": "b_head",
            },
            transpose_linear=(
                "attn.query_proj.weight",
                "attn.key_proj.weight",
                "attn.value_proj.weight",
                "attn.out_proj.weight",
                "head.weight",
            ),
        ),
        workload="nanogpt",
        dialect_or_backend="zero_mlx",
    )
    mlx_mod.eval()

    torch_raw = ZeroPyTorchNanoGPT()
    torch_raw.eval()
    torch_mod = unwrap_or_raise_compiler(
        hydrate_torch_module_from_archive(
            torch_raw,
            archive,
            {
                "emb.weight": "emb",
                "attn.q_proj.weight": "wq",
                "attn.k_proj.weight": "wk",
                "attn.v_proj.weight": "wv",
                "attn.o_proj.weight": "wo",
                "ln.weight": "ln_scale",
                "ln.bias": "ln_bias",
                "head.weight": "w_head",
                "head.bias": "b_head",
            },
            transpose_linear=("wq", "wk", "wv", "wo", "w_head"),
        ),
        workload="nanogpt",
        dialect_or_backend="zero_torch",
    )
    torch_mod.eval()

    tf_raw = ZeroTensorFlowNanoGPT()
    _ = tf_raw(ztf.ones((2, 5), dtype="int32"))
    tf_mod = unwrap_or_raise_compiler(
        hydrate_tf_module_from_archive(tf_raw, archive, keras_slot_map),
        workload="nanogpt",
        dialect_or_backend="zero_tensorflow",
    )

    dialects: dict[DialectId, ZooWorkloadEntry] = {
        "flax_nnx": ZooDialectWorkload(
            "nanogpt",
            "flax_nnx",
            ZERO_FLAX_DIALECT_CONTRACT,
            nnx_mod,
            tok_sample,
            SpatialLayout.NHWC,
            NANOGPT_SEMANTIC_CONTRACT,
        ),
        "flax_linen": ZooDialectWorkload(
            "nanogpt",
            "flax_linen",
            ZERO_FLAX_DIALECT_CONTRACT,
            (linen_mod, linen_vars),
            tok_sample,
            SpatialLayout.NHWC,
            NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_pax": ZooDialectWorkload(
            "nanogpt",
            "zero_pax",
            ZERO_PAX_DIALECT_CONTRACT,
            pax_mod,
            tok_sample,
            SpatialLayout.NHWC,
            NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_jax": ZooDialectWorkload(
            "nanogpt",
            "zero_jax",
            ZERO_JAX_DIALECT_CONTRACT,
            jax_mod,
            tok_sample,
            SpatialLayout.NHWC,
            NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_keras": ZooDialectWorkload(
            "nanogpt",
            "zero_keras",
            KERAS_FRONTEND_CONTRACT,
            keras_mod,
            tok_sample,
            SpatialLayout.NHWC,
            NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_mlx": ZooDialectWorkload(
            "nanogpt",
            "zero_mlx",
            ZERO_MLX_DIALECT_CONTRACT,
            mlx_mod,
            tok_sample,
            SpatialLayout.NHWC,
            NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_torch": ZooDialectWorkload(
            "nanogpt",
            "zero_torch",
            ZERO_TORCH_DIALECT_CONTRACT,
            torch_mod,
            tok_sample,
            SpatialLayout.NHWC,
            NANOGPT_SEMANTIC_CONTRACT,
        ),
        "zero_tensorflow": ZooDialectWorkload(
            "nanogpt",
            "zero_tensorflow",
            TENSORFLOW_FRONTEND_CONTRACT,
            tf_mod,
            tok_sample,
            SpatialLayout.NHWC,
            NANOGPT_SEMANTIC_CONTRACT,
        ),
    }
    return ZooModelSuite(
        workload="nanogpt",
        semantic_contract=NANOGPT_SEMANTIC_CONTRACT,
        canonical_archive=archive,
        dialects=dialects,
    )


__all__ = [
    "NANOGPT_SEMANTIC_CONTRACT",
    "ZeroFlaxLinenNanoGPT",
    "ZeroFlaxNNXNanoGPT",
    "ZeroKerasNanoGPT",
    "ZeroMlxNanoGPT",
    "ZeroPaxNanoGPT",
    "ZeroPyTorchNanoGPT",
    "ZeroTensorFlowNanoGPT",
    "build_nanogpt_archive",
    "build_nanogpt_suite",
]
