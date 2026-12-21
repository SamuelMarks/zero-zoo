"""Canonical 8-dialect Qwen 3 (`RMSNorm -> QK-RMSNorm RoPE GQA -> SwiGLU`) zoo suite."""

from __future__ import annotations

import zero_jax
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
from zero_jax._algebra import (
    ZERO_JAX_DIALECT_CONTRACT,
    apply_rotary_embedding,
    hydrate_jax_params_from_archive,
    rms_norm,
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
from zero_pax.praxis.layers import Embedding as PaxEmbedding
from zero_pax.praxis.layers import GroupedQueryAttention as PaxGroupedQueryAttention
from zero_pax.praxis.layers import Linear as PaxLinear
from zero_pax.praxis.layers import RmsNorm as PaxRmsNorm
from zero_pax.praxis.layers.activations import SiLU as PaxSiLU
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

QWEN3_SEMANTIC_CONTRACT: IrSemanticContract = IrSemanticContract(
    workload="qwen3",
    required_op_families=(
        frozenset({"Gather", "Take", "GetItem", "Embedding"}),
        frozenset({"RMSNorm", "RmsNorm", "Sqrt", "Rsqrt"}),
        frozenset({"RoPE", "Rope", "Sin", "Cos", "Concatenate", "Concat", "Slice"}),
        frozenset({"MatMul", "Dot", "Gemm", "Einsum", "BatchMatMul", "Linear"}),
        frozenset({"Silu", "SiLU", "Swish", "Sigmoid", "Exp"}),
    ),
    forbidden_op_patterns=("onehot",),
    min_input_arity=12,
    min_node_count=14,
    max_node_count=680,
    expected_output_shape=(2, 4, 32),
)

_QWEN3_ROPE_THETA: float = 1000000.0

_QWEN3_WEIGHT_SPECS: dict[str, tuple[int, ...]] = {
    "emb": (32, 16),
    "norm1_scale": (16,),
    "wq": (16, 16),
    "wk": (16, 8),
    "wv": (16, 8),
    "wo": (16, 16),
    "q_norm_scale": (4,),
    "k_norm_scale": (4,),
    "norm2_scale": (16,),
    "w_gate": (16, 32),
    "w_up": (16, 32),
    "w_down": (32, 16),
    "w_lm": (16, 32),
}


def build_qwen3_archive(seed: int = 42) -> FrozenTensorArchive:
    """Build a deterministic `FrozenTensorArchive` for the 8-dialect Qwen 3 workload.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Canonical `FrozenTensorArchive` (`vocab=32, d=16, q_heads=4, kv_heads=2`).
    """
    base = build_seeded_tensor_archive(_QWEN3_WEIGHT_SPECS, seed=seed, scale=0.25)
    raw = dict(base.to_dict())
    for scale_key in ("norm1_scale", "norm2_scale", "q_norm_scale", "k_norm_scale"):
        raw[scale_key] = tuple(1.0 + v * 0.25 for v in raw[scale_key])
    return FrozenTensorArchive.from_dict(raw)


class ZeroFlaxNNXQwen3(nnx.Module):
    """Qwen 3 decoder block implemented in `zero_flax.nnx`."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Construct `ZeroFlaxNNXQwen3` sublayers.

        Args:
            rngs: `nnx.Rngs` PRNG container.
        """
        super().__init__()
        self.emb = self.register_child("emb", nnx.Embed(32, 16, rngs=rngs))
        self.norm1 = self.register_child(
            "norm1", nnx.RMSNorm(16, epsilon=1e-6, rngs=rngs)
        )
        self.attn = self.register_child(
            "attn",
            nnx.MultiHeadAttention(
                num_heads=4,
                in_features=16,
                qkv_features=16,
                out_features=16,
                num_kv_heads=2,
                use_bias=False,
                normalize_qk=True,
                qk_norm_type="rmsnorm",
                qk_norm_epsilon=1e-6,
                use_rotary_embedding=True,
                rope_theta=_QWEN3_ROPE_THETA,
                is_causal=True,
                rngs=rngs,
            ),
        )
        self.norm2 = self.register_child(
            "norm2", nnx.RMSNorm(16, epsilon=1e-6, rngs=rngs)
        )
        self.gate_proj = self.register_child(
            "gate_proj", nnx.Linear(16, 32, use_bias=False, rngs=rngs)
        )
        self.up_proj = self.register_child(
            "up_proj", nnx.Linear(16, 32, use_bias=False, rngs=rngs)
        )
        self.down_proj = self.register_child(
            "down_proj", nnx.Linear(32, 16, use_bias=False, rngs=rngs)
        )
        self.lm_head = self.register_child(
            "lm_head", nnx.Linear(16, 32, use_bias=False, rngs=rngs)
        )

    def __call__(self, token_ids: JaxArray) -> JaxArray:
        """Run Qwen 3 forward pass on `(B, T)` integer `token_ids`.

        Args:
            token_ids: Integer token ID `JaxArray` of shape `(B, T)`.

        Returns:
            Output vocabulary logits `JaxArray` of shape `(B, T, 32)`.
        """
        h = self.emb(token_ids)
        h = h + self.attn(self.norm1(h), is_causal=True)
        ff = self.norm2(h)
        swiglu = zero_jax.nn.silu(self.gate_proj(ff)) * self.up_proj(ff)
        return self.lm_head(h + self.down_proj(swiglu))


class ZeroFlaxLinenQwen3(linen.Module):
    """Qwen 3 decoder block implemented in `zero_flax.linen`."""

    @linen.compact
    def __call__(self, token_ids: JaxArray) -> JaxArray:
        """Run Linen Qwen 3 forward pass on `(B, T)` integer `token_ids`.

        Args:
            token_ids: Integer token ID `JaxArray` of shape `(B, T)`.

        Returns:
            Output vocabulary logits `JaxArray` of shape `(B, T, 32)`.
        """
        h = linen.Embed(num_embeddings=32, features=16, name="emb")(token_ids)
        h_norm = linen.RMSNorm(epsilon=1e-6, name="norm1")(h)
        attn_out = linen.MultiHeadDotProductAttention(
            num_heads=4,
            qkv_features=16,
            out_features=16,
            num_kv_heads=2,
            use_bias=False,
            normalize_qk=True,
            qk_norm_type="rmsnorm",
            qk_norm_epsilon=1e-6,
            use_rotary_embedding=True,
            rope_theta=_QWEN3_ROPE_THETA,
            is_causal=True,
            name="attn",
        )(h_norm, is_causal=True)
        h = h + attn_out
        ff = linen.RMSNorm(epsilon=1e-6, name="norm2")(h)
        gate = linen.Dense(32, use_bias=False, name="gate_proj")(ff)
        up = linen.Dense(32, use_bias=False, name="up_proj")(ff)
        swiglu = zero_jax.nn.silu(gate) * up
        h = h + linen.Dense(16, use_bias=False, name="down_proj")(swiglu)
        return linen.Dense(32, use_bias=False, name="lm_head")(h)


class ZeroPaxQwen3(BasePraxisLayer):
    """Qwen 3 decoder block implemented in `zero_pax.praxis`."""

    def setup(self) -> None:
        """Register eager Praxis Qwen 3 sublayers."""
        self.register_sublayer("emb", PaxEmbedding(num_classes=32, input_dims=16))
        self.register_sublayer(
            "norm1",
            PaxRmsNorm(dim=16, epsilon=1e-6, direct_scale=True),
        )
        self.register_sublayer(
            "attn",
            PaxGroupedQueryAttention(
                input_dim=16,
                hidden_dim=16,
                num_heads=4,
                num_kv_heads=2,
                dim_per_head=4,
                use_bias=False,
                use_qk_norm=True,
                qk_norm_epsilon=1e-6,
                qk_direct_scale=True,
                use_rotary_position_emb=True,
                rope_theta=_QWEN3_ROPE_THETA,
                is_causal=True,
            ),
        )
        self.register_sublayer(
            "norm2",
            PaxRmsNorm(dim=16, epsilon=1e-6, direct_scale=True),
        )
        self.register_sublayer("gate_proj", PaxLinear(input_dims=16, output_dims=32))
        self.register_sublayer("up_proj", PaxLinear(input_dims=16, output_dims=32))
        self.register_sublayer("down_proj", PaxLinear(input_dims=32, output_dims=16))
        self.register_sublayer("silu", PaxSiLU())
        self.register_sublayer("lm_head", PaxLinear(input_dims=16, output_dims=32))

    def __call__(
        self,
        inputs: PaxTensorOrScalar,
        *args: PaxTensorOrScalar,
        **kwargs: PaxTensorOrScalar,
    ) -> PaxTensor:
        """Run Praxis Qwen 3 forward pass on `(B, T)` integer `inputs`.

        Args:
            inputs: Integer token ID `PaxTensor` of shape `(B, T)`.
            *args: Unused variadic positional Praxis arguments.
            **kwargs: Unused variadic keyword Praxis arguments.

        Returns:
            Output vocabulary logits `PaxTensor` of shape `(B, T, 32)`.
        """
        _ = (args, kwargs)
        h = self.sublayers["emb"](inputs)
        h = h + self.sublayers["attn"](self.sublayers["norm1"](h))
        ff = self.sublayers["norm2"](h)
        gate = self.sublayers["silu"](self.sublayers["gate_proj"](ff))
        swiglu = gate * self.sublayers["up_proj"](ff)
        return self.sublayers["lm_head"](h + self.sublayers["down_proj"](swiglu))


def _jax_qwen3_forward(
    params: dict[str, JaxArray],
    token_ids: JaxArray,
) -> JaxArray:
    """Pure functional `zero_jax` Qwen 3 forward pass on `(B, T)` `token_ids`.

    Args:
        params: Parameter dictionary hydrated from `FrozenTensorArchive`.
        token_ids: Integer token ID `JaxArray` of shape `(B, T)`.

    Returns:
        Output vocabulary logits `JaxArray` of shape `(B, T, 32)`.
    """
    batch, seq_len = token_ids.concrete_shape
    h = params["emb"][token_ids]
    h_norm = rms_norm(h, params["norm1_scale"], eps=1e-6)
    q = apply_rotary_embedding(
        rms_norm(
            jnp.reshape(jnp.matmul(h_norm, params["wq"]), (batch, seq_len, 4, 4)),
            params["q_norm_scale"],
            eps=1e-6,
        ),
        theta=_QWEN3_ROPE_THETA,
    )
    k = apply_rotary_embedding(
        rms_norm(
            jnp.reshape(jnp.matmul(h_norm, params["wk"]), (batch, seq_len, 2, 4)),
            params["k_norm_scale"],
            eps=1e-6,
        ),
        theta=_QWEN3_ROPE_THETA,
    )
    v = jnp.reshape(jnp.matmul(h_norm, params["wv"]), (batch, seq_len, 2, 4))
    ctx = jnp.reshape(
        jnn.dot_product_attention(q, k, v, is_causal=True),
        (batch, seq_len, 16),
    )
    h = h + jnp.matmul(ctx, params["wo"])
    ff = rms_norm(h, params["norm2_scale"], eps=1e-6)
    swiglu = jnn.silu(jnp.matmul(ff, params["w_gate"])) * jnp.matmul(ff, params["w_up"])
    return jnp.matmul(h + jnp.matmul(swiglu, params["w_down"]), params["w_lm"])


class ZeroKerasQwen3(keras_layers.Layer):
    """Qwen 3 decoder block implemented in `zero_keras`."""

    def __init__(self) -> None:
        """Construct `ZeroKerasQwen3` sublayers."""
        super().__init__(name="zero_keras_qwen3")
        self.emb = keras_layers.Embedding(32, 16, name="emb")
        self.norm1 = keras_layers.RMSNormalization(epsilon=1e-6, name="norm1")
        self.attn = keras_layers.GroupedQueryAttention(
            head_dim=4,
            num_query_heads=4,
            num_key_value_heads=2,
            use_bias=False,
            use_qk_norm=True,
            qk_norm_epsilon=1e-6,
            rope_theta=_QWEN3_ROPE_THETA,
            max_seq_len=16,
            use_causal_mask=True,
            name="attn",
        )
        self.norm2 = keras_layers.RMSNormalization(epsilon=1e-6, name="norm2")
        self.gate_proj = keras_layers.Dense(32, use_bias=False, name="gate_proj")
        self.up_proj = keras_layers.Dense(32, use_bias=False, name="up_proj")
        self.down_proj = keras_layers.Dense(16, use_bias=False, name="down_proj")
        self.lm_head = keras_layers.Dense(32, use_bias=False, name="lm_head")

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run Keras Qwen 3 forward pass on `(B, T)` integer `inputs`.

        Args:
            inputs: Integer token ID tensor of shape `(B, T)`.
            *args: Unused positional Keras arguments.
            **kwargs: Unused keyword Keras arguments.

        Returns:
            Output vocabulary logits tensor of shape `(B, T, 32)`.
        """
        _ = (args, kwargs)
        h = self.emb(inputs)
        h_norm = self.norm1(h)
        h = zero_keras.ops.add(h, self.attn(h_norm, h_norm))
        ff = self.norm2(h)
        swiglu = zero_keras.ops.multiply(
            zero_keras.ops.silu(self.gate_proj(ff)),
            self.up_proj(ff),
        )
        return self.lm_head(zero_keras.ops.add(h, self.down_proj(swiglu)))


class ZeroMlxQwen3(mlx_nn.Module):
    """Qwen 3 decoder block implemented in `zero_mlx.nn`."""

    def __init__(self) -> None:
        """Construct `ZeroMlxQwen3` sublayers."""
        super().__init__()
        self.emb = mlx_nn.Embedding(32, 16)
        self.norm1 = mlx_nn.RMSNorm(16, eps=1e-6)
        self.attn = mlx_nn.GroupedQueryAttention(
            16,
            4,
            num_kv_heads=2,
            head_dim=4,
            bias=False,
            use_qk_norm=True,
            qk_norm_eps=1e-6,
            rope_theta=_QWEN3_ROPE_THETA,
            max_seq_len=16,
            is_causal=True,
        )
        self.norm2 = mlx_nn.RMSNorm(16, eps=1e-6)
        self.gate_proj = mlx_nn.Linear(16, 32, bias=False)
        self.up_proj = mlx_nn.Linear(16, 32, bias=False)
        self.down_proj = mlx_nn.Linear(32, 16, bias=False)
        self.lm_head = mlx_nn.Linear(16, 32, bias=False)

    def __call__(self, token_ids: MlxArray) -> MlxArray:
        """Run MLX Qwen 3 forward pass on `(B, T)` integer `token_ids`.

        Args:
            token_ids: Integer token ID `MlxArray` of shape `(B, T)`.

        Returns:
            Output vocabulary logits `MlxArray` of shape `(B, T, 32)`.
        """
        h = self.emb(token_ids)
        h = h + self.attn(self.norm1(h))
        ff = self.norm2(h)
        swiglu = mlx_nn.silu(self.gate_proj(ff)) * self.up_proj(ff)
        return self.lm_head(h + self.down_proj(swiglu))


class ZeroPyTorchQwen3(torch_nn.Module):
    """Qwen 3 decoder block implemented in `zero_torch.nn`."""

    def __init__(self) -> None:
        """Construct `ZeroPyTorchQwen3` sublayers."""
        super().__init__()
        self.emb = torch_nn.Embedding(32, 16)
        self.norm1 = torch_nn.RMSNorm(16, eps=1e-6)
        self.attn = torch_nn.GroupedQueryAttention(
            16,
            4,
            num_kv_heads=2,
            head_dim=4,
            bias=False,
            use_qk_norm=True,
            qk_norm_eps=1e-6,
            rope_theta=_QWEN3_ROPE_THETA,
            max_seq_len=16,
            is_causal=True,
        )
        self.norm2 = torch_nn.RMSNorm(16, eps=1e-6)
        self.gate_proj = torch_nn.Linear(16, 32, bias=False)
        self.up_proj = torch_nn.Linear(16, 32, bias=False)
        self.down_proj = torch_nn.Linear(32, 16, bias=False)
        self.silu = torch_nn.SiLU()
        self.lm_head = torch_nn.Linear(16, 32, bias=False)

    def forward(self, token_ids: TorchTensor) -> TorchTensor:
        """Run PyTorch Qwen 3 forward pass on `(B, T)` integer `token_ids`.

        Args:
            token_ids: Integer token ID `TorchTensor` of shape `(B, T)`.

        Returns:
            Output vocabulary logits `TorchTensor` of shape `(B, T, 32)`.
        """
        h = self.emb(token_ids)
        h = h + self.attn(self.norm1(h))
        ff = self.norm2(h)
        swiglu = self.silu(self.gate_proj(ff)) * self.up_proj(ff)
        return self.lm_head(h + self.down_proj(swiglu))


class ZeroTensorFlowQwen3(ztf.Module):
    """Qwen 3 decoder block implemented in `zero_tensorflow`."""

    def __init__(self) -> None:
        """Construct `ZeroTensorFlowQwen3` with `TfTensor`-typed Keras layers."""
        super().__init__(name="zero_tf_qwen3")
        self.emb = ztf.keras.layers.Embedding(32, 16, name="emb")
        self.norm1 = ztf.keras.layers.RMSNormalization(epsilon=1e-6, name="norm1")
        self.attn = ztf.keras.layers.GroupedQueryAttention(
            head_dim=4,
            num_query_heads=4,
            num_key_value_heads=2,
            use_bias=False,
            use_qk_norm=True,
            qk_norm_epsilon=1e-6,
            rope_theta=_QWEN3_ROPE_THETA,
            max_seq_len=16,
            use_causal_mask=True,
            name="attn",
        )
        self.norm2 = ztf.keras.layers.RMSNormalization(epsilon=1e-6, name="norm2")
        self.gate_proj = ztf.keras.layers.Dense(32, use_bias=False, name="gate_proj")
        self.up_proj = ztf.keras.layers.Dense(32, use_bias=False, name="up_proj")
        self.down_proj = ztf.keras.layers.Dense(16, use_bias=False, name="down_proj")
        self.silu = ztf.keras.layers.Activation("silu", name="silu")
        self.lm_head = ztf.keras.layers.Dense(32, use_bias=False, name="lm_head")

    def __call__(self, token_ids: TfTensor) -> TfTensor:
        """Run TensorFlow Qwen 3 forward pass on `(B, T)` integer `token_ids`.

        Args:
            token_ids: Integer token ID `TfTensor` of shape `(B, T)`.

        Returns:
            Output vocabulary logits `TfTensor` of shape `(B, T, 32)`.
        """
        h = self.emb(token_ids)
        h_norm = self.norm1(h)
        h = h + self.attn(h_norm, h_norm)
        ff = self.norm2(h)
        swiglu = self.silu(self.gate_proj(ff)) * self.up_proj(ff)
        return self.lm_head(h + self.down_proj(swiglu))


def build_qwen3_suite(*, seed: int = 42) -> ZooModelSuite:
    """Build the 8-dialect `ZooModelSuite` for the canonical Qwen 3 workload.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Hydrated 8-dialect `ZooModelSuite` for `'qwen3'`.
    """
    archive = build_qwen3_archive(seed=seed)
    tok_sample = (generate_seeded_int_tensor((2, 4), seed=seed + 505, low=0, high=32),)

    nnx_mod = ZeroFlaxNNXQwen3(rngs=nnx.Rngs(0))
    hydrate_nnx_module_from_archive(
        nnx_mod,
        archive,
        {
            "emb.embedding": "emb",
            "norm1.scale": "norm1_scale",
            "attn.query.kernel": "wq",
            "attn.key.kernel": "wk",
            "attn.value.kernel": "wv",
            "attn.out.kernel": "wo",
            "attn.query_ln.scale": "q_norm_scale",
            "attn.key_ln.scale": "k_norm_scale",
            "norm2.scale": "norm2_scale",
            "gate_proj.kernel": "w_gate",
            "up_proj.kernel": "w_up",
            "down_proj.kernel": "w_down",
            "lm_head.kernel": "w_lm",
        },
    )

    linen_mod = ZeroFlaxLinenQwen3()
    linen_vars = hydrate_linen_variables_from_archive(
        archive,
        {
            ("params", "emb", "embedding"): "emb",
            ("params", "norm1", "scale"): "norm1_scale",
            ("params", "attn", "query", "kernel"): "wq",
            ("params", "attn", "key", "kernel"): "wk",
            ("params", "attn", "value", "kernel"): "wv",
            ("params", "attn", "out", "kernel"): "wo",
            ("params", "attn", "query_ln", "scale"): "q_norm_scale",
            ("params", "attn", "key_ln", "scale"): "k_norm_scale",
            ("params", "norm2", "scale"): "norm2_scale",
            ("params", "gate_proj", "kernel"): "w_gate",
            ("params", "up_proj", "kernel"): "w_up",
            ("params", "down_proj", "kernel"): "w_down",
            ("params", "lm_head", "kernel"): "w_lm",
        },
        shapes={
            ("params", "emb", "embedding"): (32, 16),
            ("params", "norm1", "scale"): (16,),
            ("params", "attn", "query", "kernel"): (16, 16),
            ("params", "attn", "key", "kernel"): (16, 8),
            ("params", "attn", "value", "kernel"): (16, 8),
            ("params", "attn", "out", "kernel"): (16, 16),
            ("params", "attn", "query_ln", "scale"): (4,),
            ("params", "attn", "key_ln", "scale"): (4,),
            ("params", "norm2", "scale"): (16,),
            ("params", "gate_proj", "kernel"): (16, 32),
            ("params", "up_proj", "kernel"): (16, 32),
            ("params", "down_proj", "kernel"): (32, 16),
            ("params", "lm_head", "kernel"): (16, 32),
        },
    )

    pax_mod = ZeroPaxQwen3().eval()
    hydrate_pax_layer_from_archive(
        pax_mod,
        archive,
        {
            "emb/w": "emb",
            "norm1/scale": "norm1_scale",
            "attn/w_q": "wq",
            "attn/w_k": "wk",
            "attn/w_v": "wv",
            "attn/w_o": "wo",
            "attn/q_norm/scale": "q_norm_scale",
            "attn/k_norm/scale": "k_norm_scale",
            "norm2/scale": "norm2_scale",
            "gate_proj/w": "w_gate",
            "up_proj/w": "w_up",
            "down_proj/w": "w_down",
            "lm_head/w": "w_lm",
        },
    )

    jax_params = hydrate_jax_params_from_archive(archive, shapes=_QWEN3_WEIGHT_SPECS)
    jax_mod = wrap_jax_model_pair(jax_params, _jax_qwen3_forward)

    keras_slot_map = {
        "emb.embeddings": "emb",
        "norm1.gamma": "norm1_scale",
        "attn.query_dense.kernel": "wq",
        "attn.key_dense.kernel": "wk",
        "attn.value_dense.kernel": "wv",
        "attn.output_dense.kernel": "wo",
        "attn.query_norm.gamma": "q_norm_scale",
        "attn.key_norm.gamma": "k_norm_scale",
        "norm2.gamma": "norm2_scale",
        "gate_proj.kernel": "w_gate",
        "up_proj.kernel": "w_up",
        "down_proj.kernel": "w_down",
        "lm_head.kernel": "w_lm",
    }
    keras_raw = ZeroKerasQwen3()
    _ = keras_raw(zero_keras.ops.ones((2, 4), dtype="int32"))
    keras_mod = unwrap_or_raise_compiler(
        hydrate_keras_layer_from_archive(keras_raw, archive, keras_slot_map),
        workload="qwen3",
        dialect_or_backend="zero_keras",
    )

    mlx_raw = ZeroMlxQwen3()
    mlx_raw.eval()
    mlx_mod = unwrap_or_raise_compiler(
        hydrate_mlx_module_from_archive(
            mlx_raw,
            archive,
            {
                "emb.weight": "emb",
                "norm1.weight": "norm1_scale",
                "attn.query_proj.weight": "wq",
                "attn.key_proj.weight": "wk",
                "attn.value_proj.weight": "wv",
                "attn.out_proj.weight": "wo",
                "attn.q_norm.weight": "q_norm_scale",
                "attn.k_norm.weight": "k_norm_scale",
                "norm2.weight": "norm2_scale",
                "gate_proj.weight": "w_gate",
                "up_proj.weight": "w_up",
                "down_proj.weight": "w_down",
                "lm_head.weight": "w_lm",
            },
            transpose_linear=(
                "attn.query_proj.weight",
                "attn.key_proj.weight",
                "attn.value_proj.weight",
                "attn.out_proj.weight",
                "gate_proj.weight",
                "up_proj.weight",
                "down_proj.weight",
                "lm_head.weight",
            ),
        ),
        workload="qwen3",
        dialect_or_backend="zero_mlx",
    )
    mlx_mod.eval()

    torch_raw = ZeroPyTorchQwen3()
    torch_raw.eval()
    torch_mod = unwrap_or_raise_compiler(
        hydrate_torch_module_from_archive(
            torch_raw,
            archive,
            {
                "emb.weight": "emb",
                "norm1.weight": "norm1_scale",
                "attn.q_proj.weight": "wq",
                "attn.k_proj.weight": "wk",
                "attn.v_proj.weight": "wv",
                "attn.o_proj.weight": "wo",
                "attn.q_norm.weight": "q_norm_scale",
                "attn.k_norm.weight": "k_norm_scale",
                "norm2.weight": "norm2_scale",
                "gate_proj.weight": "w_gate",
                "up_proj.weight": "w_up",
                "down_proj.weight": "w_down",
                "lm_head.weight": "w_lm",
            },
            transpose_linear=(
                "wq",
                "wk",
                "wv",
                "wo",
                "w_gate",
                "w_up",
                "w_down",
                "w_lm",
            ),
        ),
        workload="qwen3",
        dialect_or_backend="zero_torch",
    )
    torch_mod.eval()

    tf_raw = ZeroTensorFlowQwen3()
    _ = tf_raw(ztf.ones((2, 4), dtype="int32"))
    tf_mod = unwrap_or_raise_compiler(
        hydrate_tf_module_from_archive(tf_raw, archive, keras_slot_map),
        workload="qwen3",
        dialect_or_backend="zero_tensorflow",
    )

    dialects: dict[DialectId, ZooWorkloadEntry] = {
        "flax_nnx": ZooDialectWorkload(
            "qwen3",
            "flax_nnx",
            ZERO_FLAX_DIALECT_CONTRACT,
            nnx_mod,
            tok_sample,
            SpatialLayout.NHWC,
            QWEN3_SEMANTIC_CONTRACT,
        ),
        "flax_linen": ZooDialectWorkload(
            "qwen3",
            "flax_linen",
            ZERO_FLAX_DIALECT_CONTRACT,
            (linen_mod, linen_vars),
            tok_sample,
            SpatialLayout.NHWC,
            QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_pax": ZooDialectWorkload(
            "qwen3",
            "zero_pax",
            ZERO_PAX_DIALECT_CONTRACT,
            pax_mod,
            tok_sample,
            SpatialLayout.NHWC,
            QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_jax": ZooDialectWorkload(
            "qwen3",
            "zero_jax",
            ZERO_JAX_DIALECT_CONTRACT,
            jax_mod,
            tok_sample,
            SpatialLayout.NHWC,
            QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_keras": ZooDialectWorkload(
            "qwen3",
            "zero_keras",
            KERAS_FRONTEND_CONTRACT,
            keras_mod,
            tok_sample,
            SpatialLayout.NHWC,
            QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_mlx": ZooDialectWorkload(
            "qwen3",
            "zero_mlx",
            ZERO_MLX_DIALECT_CONTRACT,
            mlx_mod,
            tok_sample,
            SpatialLayout.NHWC,
            QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_torch": ZooDialectWorkload(
            "qwen3",
            "zero_torch",
            ZERO_TORCH_DIALECT_CONTRACT,
            torch_mod,
            tok_sample,
            SpatialLayout.NHWC,
            QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_tensorflow": ZooDialectWorkload(
            "qwen3",
            "zero_tensorflow",
            TENSORFLOW_FRONTEND_CONTRACT,
            tf_mod,
            tok_sample,
            SpatialLayout.NHWC,
            QWEN3_SEMANTIC_CONTRACT,
        ),
    }
    return ZooModelSuite(
        workload="qwen3",
        semantic_contract=QWEN3_SEMANTIC_CONTRACT,
        canonical_archive=archive,
        dialects=dialects,
    )


__all__ = [
    "QWEN3_SEMANTIC_CONTRACT",
    "ZeroFlaxLinenQwen3",
    "ZeroFlaxNNXQwen3",
    "ZeroKerasQwen3",
    "ZeroMlxQwen3",
    "ZeroPaxQwen3",
    "ZeroPyTorchQwen3",
    "ZeroTensorFlowQwen3",
    "build_qwen3_archive",
    "build_qwen3_suite",
]
