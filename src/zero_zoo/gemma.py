"""Gemma 4 architectures, 8-dialect Eager/AoT IR specs, and weight serialization."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import SupportsInt

import zero_chex
import zero_jax
import zero_jax.numpy as jnp
import zero_keras
import zero_mlx as zmx
import zero_mlx.nn as mlx_nn
import zero_orbax.checkpoint as ocp
import zero_tensorflow as ztf
import zero_torch
from ml_switcheroo_compiler.contracts import TensorTree
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_ir import (
    Err,
    LogicalGraph,
    Ok,
    Result,
    SymbolicIntWrapperProtocol,
    SymbolicNodeProtocol,
    SymInt,
    SymNode,
)
from zero_flax import linen, nnx
from zero_flax.core import FrozenDict, freeze
from zero_jax import random
from zero_jax._algebra.dialect import PurePyTreeModule
from zero_keras import layers as keras_layers
from zero_pax._algebra.dialect import ZERO_PAX_TENSOR_ISO
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.layers import Embedding as PaxEmbedding
from zero_pax.praxis.layers import GroupedQueryAttention as PaxGroupedQueryAttention
from zero_pax.praxis.layers import Linear as PaxLinear
from zero_pax.praxis.layers import RmsNorm as PaxRmsNorm
from zero_pax.praxis.layers.activations import GELU as PaxGELU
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
    encode_param_archive_bytes,
    param_dict_to_frozen_archive,
    raise_on_zoo_err,
    require_initialized,
    verify_all_checks,
    verify_archive_bytes_match,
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
    as_restored_jax,
    assign_keras_var,
    ensure_eager_mode,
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
from .matrix_runner import check_equivalence

GEMMA4_SEMANTIC_CONTRACT: IrSemanticContract = IrSemanticContract(
    workload="gemma4",
    required_op_families=(
        frozenset({"Gather", "Take", "GetItem", "Embedding"}),
        frozenset({"RMSNorm", "RmsNorm", "Sqrt", "Rsqrt"}),
        frozenset({"RoPE", "Rope", "Sin", "Cos", "Concatenate", "Concat"}),
        frozenset({"MatMul", "Dot", "Gemm", "Einsum", "BatchMatMul", "Linear"}),
        frozenset({"Gelu", "GELU", "Erf", "Tanh"}),
    ),
    forbidden_op_patterns=("onehot",),
    min_input_arity=10,
    min_node_count=12,
    max_node_count=640,
    expected_output_shape=(2, 4, 32),
)


def _dim_to_int(
    raw_dim: (
        SupportsInt
        | SymNode
        | SymInt
        | SymbolicNodeProtocol
        | SymbolicIntWrapperProtocol
        | int
        | str
        | None
    ),
    fallback: int = 1,
) -> int:
    """Extract a concrete Python `int` from an eager or symbolic dimension size.

    Args:
        raw_dim: Candidate dimension size (`int`, `SymInt`, or optional symbolic value).
        fallback: Fallback positive integer when `raw_dim` cannot be converted.

    Returns:
        Concrete positive integer dimension size.
    """
    return (
        int(raw_dim)
        if isinstance(raw_dim, (int, SupportsInt)) and not isinstance(raw_dim, bool)
        else fallback
    )


def _build_rope_angles_btnh(
    seq_len: int,
    head_dim: int,
    rope_theta: float,
) -> list[list[list[list[float]]]]:
    """Build half-split RoPE radian angles of shape `(1, seq_len, 1, head_dim // 2)`.

    Args:
        seq_len: Sequence length `T`.
        head_dim: Per-head projection dimension `H` (even).
        rope_theta: Base wavelength `theta`.

    Returns:
        Nested 4-D float list of shape `(1, seq_len, 1, head_dim // 2)`.
    """
    half = max(1, head_dim // 2)
    inv_freqs = [
        1.0 / (float(rope_theta) ** (2.0 * float(idx) / float(head_dim)))
        for idx in range(half)
    ]
    return [[[[float(pos) * freq for freq in inv_freqs]] for pos in range(seq_len)]]


def _build_rope_angles_bnth(
    seq_len: int,
    head_dim: int,
    rope_theta: float,
) -> list[list[list[list[float]]]]:
    """Build half-split RoPE radian angles of shape `(1, 1, seq_len, head_dim // 2)`.

    Args:
        seq_len: Sequence length `T`.
        head_dim: Per-head projection dimension `H` (even).
        rope_theta: Base wavelength `theta`.

    Returns:
        Nested 4-D float list of shape `(1, 1, seq_len, head_dim // 2)`.
    """
    half = max(1, head_dim // 2)
    inv_freqs = [
        1.0 / (float(rope_theta) ** (2.0 * float(idx) / float(head_dim)))
        for idx in range(half)
    ]
    return [[[[float(pos) * freq for freq in inv_freqs] for pos in range(seq_len)]]]


class Gemma4Config:
    """Hyperparameter configuration for the Gemma 4 transformer block.

    Attributes:
        vocab_size: Number of tokens in the vocabulary.
        hidden_size: Model hidden embedding dimension.
        intermediate_size: GeGLU feed-forward intermediate dimension.
        num_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads for GQA.
        head_dim: Per-head projection dimension.
        rope_theta: Base period for Rotary Position Embeddings.
    """

    def __init__(
        self,
        vocab_size: int = 32,
        hidden_size: int = 8,
        intermediate_size: int = 16,
        num_heads: int = 2,
        num_kv_heads: int = 1,
        head_dim: int = 4,
        rope_theta: float = 10000.0,
    ) -> None:
        """Initialize the Gemma 4 configuration.

        Args:
            vocab_size: Number of tokens in the vocabulary.
            hidden_size: Model hidden embedding dimension.
            intermediate_size: GeGLU feed-forward intermediate dimension.
            num_heads: Number of query attention heads.
            num_kv_heads: Number of key/value attention heads for GQA.
            head_dim: Per-head projection dimension.
            rope_theta: Base period for Rotary Position Embeddings.
        """
        self.vocab_size: int = vocab_size
        self.hidden_size: int = hidden_size
        self.intermediate_size: int = intermediate_size
        self.num_heads: int = num_heads
        self.num_kv_heads: int = num_kv_heads
        self.head_dim: int = head_dim
        self.rope_theta: float = rope_theta


@dataclass(frozen=True)
class CanonicalGemma4Weights:
    """Canonical shared weights for 8-dialect Gemma 4 equivalence and IR verification.

    Attributes:
        emb: Token embedding table of shape `(vocab_size, hidden_size)`.
        norm1_scale: Pre-attention RMSNorm scale vector of shape `(hidden_size,)`.
        wq: Query projection matrix of shape `(hidden_size, num_heads * head_dim)`.
        wk: Key projection matrix of shape `(hidden_size, num_kv_heads * head_dim)`.
        wv: Value projection matrix of shape `(hidden_size, num_kv_heads * head_dim)`.
        wo: Output projection matrix of shape `(num_heads * head_dim, hidden_size)`.
        norm2_scale: Pre-FFN RMSNorm scale vector of shape `(hidden_size,)`.
        w_gate: GeGLU gate matrix of shape `(hidden_size, intermediate_size)`.
        w_up: GeGLU up projection matrix of shape `(hidden_size, intermediate_size)`.
        w_down: GeGLU down matrix of shape `(intermediate_size, hidden_size)`.
        w_lm: Output vocabulary projection matrix of shape `(hidden_size, vocab_size)`.
        archive: Deterministic `FrozenTensorArchive` witness over all Gemma 4 weights.
    """

    emb: JaxArray
    norm1_scale: JaxArray
    wq: JaxArray
    wk: JaxArray
    wv: JaxArray
    wo: JaxArray
    norm2_scale: JaxArray
    w_gate: JaxArray
    w_up: JaxArray
    w_down: JaxArray
    w_lm: JaxArray
    archive: FrozenTensorArchive


def build_canonical_gemma4_weights(
    config: Gemma4Config | None = None,
    seed: int = 42,
) -> CanonicalGemma4Weights:
    """Synthesize deterministic `CanonicalGemma4Weights` with `FrozenTensorArchive`.

    Args:
        config: Optional `Gemma4Config` override (defaults to `Gemma4Config()`).
        seed: Deterministic integer PRNG seed.

    Returns:
        Populated `CanonicalGemma4Weights` instance.
    """
    cfg = config if config is not None else Gemma4Config()
    q_dim = cfg.num_heads * cfg.head_dim
    kv_dim = cfg.num_kv_heads * cfg.head_dim
    with EagerExecutionScope(True):
        emb = (
            generate_random_tensor((cfg.vocab_size, cfg.hidden_size), seed=seed) * 0.35
        )
        norm1_scale = (
            as_jax(jnp.ones((cfg.hidden_size,)))
            + generate_random_tensor((cfg.hidden_size,), seed=seed + 1) * 0.1
        )
        wq = generate_random_tensor((cfg.hidden_size, q_dim), seed=seed + 2) * 0.25
        wk = generate_random_tensor((cfg.hidden_size, kv_dim), seed=seed + 3) * 0.25
        wv = generate_random_tensor((cfg.hidden_size, kv_dim), seed=seed + 4) * 0.25
        wo = generate_random_tensor((q_dim, cfg.hidden_size), seed=seed + 5) * 0.25
        norm2_scale = (
            as_jax(jnp.ones((cfg.hidden_size,)))
            + generate_random_tensor((cfg.hidden_size,), seed=seed + 6) * 0.1
        )
        w_gate = (
            generate_random_tensor(
                (cfg.hidden_size, cfg.intermediate_size), seed=seed + 7
            )
            * 0.25
        )
        w_up = (
            generate_random_tensor(
                (cfg.hidden_size, cfg.intermediate_size), seed=seed + 8
            )
            * 0.25
        )
        w_down = (
            generate_random_tensor(
                (cfg.intermediate_size, cfg.hidden_size), seed=seed + 9
            )
            * 0.25
        )
        w_lm = (
            generate_random_tensor((cfg.hidden_size, cfg.vocab_size), seed=seed + 10)
            * 0.25
        )
        archive = param_dict_to_frozen_archive(
            {
                "emb": emb,
                "norm1_scale": norm1_scale,
                "wq": wq,
                "wk": wk,
                "wv": wv,
                "wo": wo,
                "norm2_scale": norm2_scale,
                "w_gate": w_gate,
                "w_up": w_up,
                "w_down": w_down,
                "w_lm": w_lm,
            }
        )
        return CanonicalGemma4Weights(
            emb=emb,
            norm1_scale=norm1_scale,
            wq=wq,
            wk=wk,
            wv=wv,
            wo=wo,
            norm2_scale=norm2_scale,
            w_gate=w_gate,
            w_up=w_up,
            w_down=w_down,
            w_lm=w_lm,
            archive=archive,
        )


# -----------------------------------------------------------------------------
# 1. Flax NNX (`flax_nnx`)
# -----------------------------------------------------------------------------
class ZeroGemma4Block(nnx.Module):
    """Zero Flax NNX Gemma 4 block with RMSNorm, per-head RoPE, GQA, and GeGLU.

    Attributes:
        config: `Gemma4Config` instance defining layer dimensions.
        embed: Token embedding table.
        norm1: Pre-attention RMS normalization (`epsilon=1e-6`).
        rope: Per-head Rotary positional embedding layer (`embedding_size=head_dim`).
        q_proj: Query projection layer (`use_bias=False`).
        k_proj: Key projection layer (`use_bias=False`).
        v_proj: Value projection layer (`use_bias=False`).
        o_proj: Attention output projection layer (`use_bias=False`).
        norm2: Pre-feed-forward RMS normalization (`epsilon=1e-6`).
        gate_proj: GeGLU gate linear projection (`use_bias=False`).
        up_proj: GeGLU up linear projection (`use_bias=False`).
        down_proj: GeGLU down linear projection (`use_bias=False`).
        lm_head: Output vocabulary projection layer (`use_bias=False`).
    """

    def __init__(self, config: Gemma4Config, rngs: nnx.Rngs) -> None:
        """Initialize the Zero Gemma 4 block.

        Args:
            config: Gemma 4 architectural configuration.
            rngs: Flax NNX random number generator streams.
        """
        q_dim = config.num_heads * config.head_dim
        kv_dim = config.num_kv_heads * config.head_dim
        with EagerExecutionScope(True):
            super().__init__()
            self.config = config
            self.embed = self.register_child(
                "embed",
                nnx.Embed(
                    config.vocab_size,
                    config.hidden_size,
                    embedding_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.norm1 = self.register_child(
                "norm1",
                nnx.RMSNorm(config.hidden_size, epsilon=1e-6, rngs=rngs),
            )
            self.rope = self.register_child(
                "rope",
                nnx.RoPE(
                    theta=config.rope_theta,
                    embedding_size=config.head_dim,
                ),
            )
            self.q_proj = self.register_child(
                "q_proj",
                nnx.Linear(
                    config.hidden_size,
                    q_dim,
                    use_bias=False,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.k_proj = self.register_child(
                "k_proj",
                nnx.Linear(
                    config.hidden_size,
                    kv_dim,
                    use_bias=False,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.v_proj = self.register_child(
                "v_proj",
                nnx.Linear(
                    config.hidden_size,
                    kv_dim,
                    use_bias=False,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.o_proj = self.register_child(
                "o_proj",
                nnx.Linear(
                    q_dim,
                    config.hidden_size,
                    use_bias=False,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.norm2 = self.register_child(
                "norm2",
                nnx.RMSNorm(config.hidden_size, epsilon=1e-6, rngs=rngs),
            )
            self.gate_proj = self.register_child(
                "gate_proj",
                nnx.Linear(
                    config.hidden_size,
                    config.intermediate_size,
                    use_bias=False,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.up_proj = self.register_child(
                "up_proj",
                nnx.Linear(
                    config.hidden_size,
                    config.intermediate_size,
                    use_bias=False,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.down_proj = self.register_child(
                "down_proj",
                nnx.Linear(
                    config.intermediate_size,
                    config.hidden_size,
                    use_bias=False,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.lm_head = self.register_child(
                "lm_head",
                nnx.Linear(
                    config.hidden_size,
                    config.vocab_size,
                    use_bias=False,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.finish_init()

    def __call__(self, token_ids: JaxArray) -> JaxArray:
        """Execute the Gemma 4 transformer block forward pass in Eager or AoT mode.

        Args:
            token_ids: Integer token ID array of shape `(batch_size, seq_len)`.

        Returns:
            Logit `JaxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        t_shape = concrete_jax_shape(token_ids)
        batch_size = t_shape[0] if len(t_shape) > 0 else 1
        seq_len = t_shape[1] if len(t_shape) > 1 else 1
        n_heads = self.config.num_heads
        kv_heads = self.config.num_kv_heads
        head_dim = self.config.head_dim
        repeats = max(1, n_heads // kv_heads)

        h = self.embed(token_ids)
        h_norm = self.norm1(h)
        q = self.rope(
            as_jax(
                jnp.reshape(
                    self.q_proj(h_norm), (batch_size, seq_len, n_heads, head_dim)
                )
            )
        )
        k = self.rope(
            as_jax(
                jnp.reshape(
                    self.k_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim)
                )
            )
        )
        v = as_jax(
            jnp.reshape(self.v_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim))
        )

        if repeats > 1:
            k_parts = [
                k[:, :, kv_idx : kv_idx + 1, :]
                for kv_idx in range(kv_heads)
                for _ in range(repeats)
            ]
            v_parts = [
                v[:, :, kv_idx : kv_idx + 1, :]
                for kv_idx in range(kv_heads)
                for _ in range(repeats)
            ]
            k_rep = as_jax(jnp.concatenate(k_parts, axis=2))
            v_rep = as_jax(jnp.concatenate(v_parts, axis=2))
        else:
            k_rep = k
            v_rep = v

        q_bnhd = as_jax(jnp.transpose(q, (0, 2, 1, 3)))
        k_bndh = as_jax(jnp.transpose(k_rep, (0, 2, 3, 1)))
        v_bnhd = as_jax(jnp.transpose(v_rep, (0, 2, 1, 3)))
        scale = float(head_dim) ** -0.5
        scores = as_jax(jnp.matmul(q_bnhd, k_bndh)) * scale
        probs = as_jax(zero_jax.nn.softmax(scores, axis=-1))
        ctx_btnh = as_jax(jnp.transpose(jnp.matmul(probs, v_bnhd), (0, 2, 1, 3)))
        ctx_merged = as_jax(
            jnp.reshape(ctx_btnh, (batch_size, seq_len, n_heads * head_dim))
        )
        attn_out = self.o_proj(ctx_merged)

        h = h + attn_out
        ff_in = self.norm2(h)
        gate_act = as_jax(zero_jax.nn.gelu(self.gate_proj(ff_in), approximate=False))
        geglu = gate_act * self.up_proj(ff_in)
        h = h + self.down_proj(geglu)
        logits: JaxArray = self.lm_head(h)
        return logits


# -----------------------------------------------------------------------------
# 2. Flax Linen (`flax_linen`)
# -----------------------------------------------------------------------------
class ZeroFlaxLinenGemma4Block(linen.Module):
    """Stateless `zero_flax.linen.Module` Gemma 4 transformer block.

    Attributes:
        vocab_size: Number of vocabulary tokens.
        hidden_size: Hidden embedding dimension.
        intermediate_size: GeGLU FFN intermediate dimension.
        num_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads.
        head_dim: Per-head projection dimension.
        rope_theta: Base wavelength for RoPE.
    """

    vocab_size: int = 32
    hidden_size: int = 8
    intermediate_size: int = 16
    num_heads: int = 2
    num_kv_heads: int = 1
    head_dim: int = 4
    rope_theta: float = 10000.0

    def __init__(
        self,
        config: Gemma4Config | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize the stateless Linen Gemma 4 block.

        Args:
            config: Optional `Gemma4Config` instance.
            name: Optional module scope name.
        """
        super().__init__(name=name)
        cfg = config if config is not None else Gemma4Config()
        self.vocab_size = cfg.vocab_size
        self.hidden_size = cfg.hidden_size
        self.intermediate_size = cfg.intermediate_size
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.rope_theta = cfg.rope_theta

    @linen.compact
    def __call__(self, token_ids: JaxArray) -> JaxArray:
        """Execute Linen Gemma 4 forward pass with RMSNorm, RoPE, GQA, and GeGLU.

        Args:
            token_ids: Integer token ID `JaxArray` of shape `(batch_size, seq_len)`.

        Returns:
            Logit `JaxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        t_shape = concrete_jax_shape(token_ids)
        batch_size = t_shape[0] if len(t_shape) > 0 else 1
        seq_len = t_shape[1] if len(t_shape) > 1 else 1
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        repeats = max(1, self.num_heads // self.num_kv_heads)

        embed = linen.Embed(
            num_embeddings=self.vocab_size,
            features=self.hidden_size,
            embedding_init=flax_ones_init,
            name="embed",
        )
        norm1 = linen.RMSNorm(epsilon=1e-6, name="norm1")
        rope = linen.RoPE(
            theta=self.rope_theta,
            embedding_size=self.head_dim,
            name="rope",
        )
        q_proj = linen.Dense(
            q_dim, use_bias=False, kernel_init=flax_ones_init, name="q_proj"
        )
        k_proj = linen.Dense(
            kv_dim, use_bias=False, kernel_init=flax_ones_init, name="k_proj"
        )
        v_proj = linen.Dense(
            kv_dim, use_bias=False, kernel_init=flax_ones_init, name="v_proj"
        )
        o_proj = linen.Dense(
            self.hidden_size,
            use_bias=False,
            kernel_init=flax_ones_init,
            name="o_proj",
        )
        norm2 = linen.RMSNorm(epsilon=1e-6, name="norm2")
        gate_proj = linen.Dense(
            self.intermediate_size,
            use_bias=False,
            kernel_init=flax_ones_init,
            name="gate_proj",
        )
        up_proj = linen.Dense(
            self.intermediate_size,
            use_bias=False,
            kernel_init=flax_ones_init,
            name="up_proj",
        )
        down_proj = linen.Dense(
            self.hidden_size,
            use_bias=False,
            kernel_init=flax_ones_init,
            name="down_proj",
        )
        lm_head = linen.Dense(
            self.vocab_size,
            use_bias=False,
            kernel_init=flax_ones_init,
            name="lm_head",
        )

        h = as_jax(embed(token_ids))
        h_norm = as_jax(norm1(h))
        q = as_jax(
            rope(
                jnp.reshape(
                    q_proj(h_norm), (batch_size, seq_len, self.num_heads, self.head_dim)
                )
            )
        )
        k = as_jax(
            rope(
                jnp.reshape(
                    k_proj(h_norm),
                    (batch_size, seq_len, self.num_kv_heads, self.head_dim),
                )
            )
        )
        v = as_jax(
            jnp.reshape(
                v_proj(h_norm),
                (batch_size, seq_len, self.num_kv_heads, self.head_dim),
            )
        )

        if repeats > 1:
            k_rep = as_jax(
                jnp.concatenate(
                    [
                        k[:, :, kv_idx : kv_idx + 1, :]
                        for kv_idx in range(self.num_kv_heads)
                        for _ in range(repeats)
                    ],
                    axis=2,
                )
            )
            v_rep = as_jax(
                jnp.concatenate(
                    [
                        v[:, :, kv_idx : kv_idx + 1, :]
                        for kv_idx in range(self.num_kv_heads)
                        for _ in range(repeats)
                    ],
                    axis=2,
                )
            )
        else:
            k_rep = k
            v_rep = v

        q_bnhd = as_jax(jnp.transpose(q, (0, 2, 1, 3)))
        k_bndh = as_jax(jnp.transpose(k_rep, (0, 2, 3, 1)))
        v_bnhd = as_jax(jnp.transpose(v_rep, (0, 2, 1, 3)))
        scores = as_jax(jnp.matmul(q_bnhd, k_bndh)) * (float(self.head_dim) ** -0.5)
        probs = as_jax(zero_jax.nn.softmax(scores, axis=-1))
        ctx = as_jax(
            jnp.reshape(
                jnp.transpose(jnp.matmul(probs, v_bnhd), (0, 2, 1, 3)),
                (batch_size, seq_len, q_dim),
            )
        )
        h = h + as_jax(o_proj(ctx))
        ff_in = as_jax(norm2(h))
        geglu = as_jax(zero_jax.nn.gelu(gate_proj(ff_in), approximate=False)) * as_jax(
            up_proj(ff_in)
        )
        h = h + as_jax(down_proj(geglu))
        return as_jax(lm_head(h))


def _param_dict_to_linen_gemma4_variables(params: ParamDict) -> FrozenDict:
    """Pack flat `ParamDict` Gemma 4 entries into a Linen `FrozenDict` variable tree.

    Args:
        params: Flat Gemma 4 parameter dictionary.

    Returns:
        `FrozenDict` structured for `ZeroFlaxLinenGemma4Block.apply` and `.bind`.
    """
    return freeze(
        {
            "params": {
                "embed": {"embedding": params["emb"]},
                "norm1": {"scale": params["norm1_scale"]},
                "q_proj": {"kernel": params["wq"]},
                "k_proj": {"kernel": params["wk"]},
                "v_proj": {"kernel": params["wv"]},
                "o_proj": {"kernel": params["wo"]},
                "norm2": {"scale": params["norm2_scale"]},
                "gate_proj": {"kernel": params["w_gate"]},
                "up_proj": {"kernel": params["w_up"]},
                "down_proj": {"kernel": params["w_down"]},
                "lm_head": {"kernel": params["w_lm"]},
            }
        }
    )


class ZeroFlaxLinenGemma4Adapter:
    """Stateless `.init` / `.apply` adapter backed by `ZeroFlaxLinenGemma4Block`.

    Attributes:
        config: `Gemma4Config` instance.
        default_seed: Default integer seed used for direct `__call__`.
        linen_module: Underlying `ZeroFlaxLinenGemma4Block` instance.
    """

    def __init__(
        self,
        config: Gemma4Config | None = None,
        default_seed: int = 0,
    ) -> None:
        """Initialize the Linen Gemma 4 adapter.

        Args:
            config: Optional `Gemma4Config` instance.
            default_seed: Default PRNG seed for direct `__call__`.
        """
        with EagerExecutionScope(True):
            self.config: Gemma4Config = config if config is not None else Gemma4Config()
            self.default_seed: int = default_seed
            self.linen_module: ZeroFlaxLinenGemma4Block = ZeroFlaxLinenGemma4Block(
                config=self.config
            )

    def init(self, key: JaxArray, token_ids: JaxArray) -> ParamDict:
        """Initialize Gemma 4 parameters via `ZeroFlaxLinenGemma4Block.init`.

        Args:
            key: PRNG key `JaxArray`.
            token_ids: Sample integer token array of shape `(batch_size, seq_len)`.

        Returns:
            Flat initialized `ParamDict`.
        """
        cfg = self.config
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        with EagerExecutionScope(True):
            variables = self.linen_module.init(key, token_ids)
            return {
                "emb": extract_linen_leaf(
                    variables,
                    ("params", "embed", "embedding"),
                    as_jax(jnp.ones((cfg.vocab_size, cfg.hidden_size))),
                ),
                "norm1_scale": extract_linen_leaf(
                    variables,
                    ("params", "norm1", "scale"),
                    as_jax(jnp.ones((cfg.hidden_size,))),
                ),
                "wq": extract_linen_leaf(
                    variables,
                    ("params", "q_proj", "kernel"),
                    as_jax(jnp.ones((cfg.hidden_size, q_dim))),
                ),
                "wk": extract_linen_leaf(
                    variables,
                    ("params", "k_proj", "kernel"),
                    as_jax(jnp.ones((cfg.hidden_size, kv_dim))),
                ),
                "wv": extract_linen_leaf(
                    variables,
                    ("params", "v_proj", "kernel"),
                    as_jax(jnp.ones((cfg.hidden_size, kv_dim))),
                ),
                "wo": extract_linen_leaf(
                    variables,
                    ("params", "o_proj", "kernel"),
                    as_jax(jnp.ones((q_dim, cfg.hidden_size))),
                ),
                "norm2_scale": extract_linen_leaf(
                    variables,
                    ("params", "norm2", "scale"),
                    as_jax(jnp.ones((cfg.hidden_size,))),
                ),
                "w_gate": extract_linen_leaf(
                    variables,
                    ("params", "gate_proj", "kernel"),
                    as_jax(jnp.ones((cfg.hidden_size, cfg.intermediate_size))),
                ),
                "w_up": extract_linen_leaf(
                    variables,
                    ("params", "up_proj", "kernel"),
                    as_jax(jnp.ones((cfg.hidden_size, cfg.intermediate_size))),
                ),
                "w_down": extract_linen_leaf(
                    variables,
                    ("params", "down_proj", "kernel"),
                    as_jax(jnp.ones((cfg.intermediate_size, cfg.hidden_size))),
                ),
                "w_lm": extract_linen_leaf(
                    variables,
                    ("params", "lm_head", "kernel"),
                    as_jax(jnp.ones((cfg.hidden_size, cfg.vocab_size))),
                ),
            }

    def apply(self, params: ParamDict, token_ids: JaxArray) -> JaxArray:
        """Statelessly apply `ZeroFlaxLinenGemma4Block.apply` using explicit `params`.

        Args:
            params: Flat parameter dictionary returned by `init`.
            token_ids: Integer token ID array of shape `(batch_size, seq_len)`.

        Returns:
            Logit `JaxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        linen_vars = _param_dict_to_linen_gemma4_variables(params)
        out = self.linen_module.apply(linen_vars, token_ids, mutable=False)
        return as_jax(out[0] if isinstance(out, tuple) else out)

    def __call__(self, token_ids: JaxArray) -> JaxArray:
        """Execute Linen Gemma 4 forward pass with default seeded weights.

        Args:
            token_ids: Integer token ID array of shape `(batch_size, seq_len)`.

        Returns:
            Logit `JaxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        with EagerExecutionScope(True):
            key = as_jax(random.PRNGKey(self.default_seed))
            params = self.init(key, token_ids)
        return self.apply(params, token_ids)


def get_zero_flax_linen_gemma4(
    config: Gemma4Config | None = None,
) -> ZeroFlaxLinenGemma4Adapter:
    """Construct and return a `ZeroFlaxLinenGemma4Adapter`.

    Args:
        config: Optional `Gemma4Config` override.

    Returns:
        Initialized `ZeroFlaxLinenGemma4Adapter`.
    """
    return ZeroFlaxLinenGemma4Adapter(config=config)


# -----------------------------------------------------------------------------
# 3. Pax / Praxis (`zero_pax`)
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class _PaxGemma4Sublayers:
    """Immutable bundle of initialized Praxis sublayers for `ZeroPaxGemma4Block`.

    Attributes:
        embed: Praxis token embedding layer.
        norm1: Pre-attention Praxis `RmsNorm`.
        attn: Praxis `GroupedQueryAttention` with RoPE enabled.
        norm2: Pre-FFN Praxis `RmsNorm`.
        gate_proj: GeGLU gate `Linear` layer.
        gelu: Exact Praxis `GELU(approximate=False)` activation layer.
        up_proj: GeGLU up `Linear` layer.
        down_proj: GeGLU down `Linear` layer.
        lm_head: Output vocabulary `Linear` layer.
    """

    embed: PaxEmbedding
    norm1: PaxRmsNorm
    attn: PaxGroupedQueryAttention
    norm2: PaxRmsNorm
    gate_proj: PaxLinear
    gelu: PaxGELU
    up_proj: PaxLinear
    down_proj: PaxLinear
    lm_head: PaxLinear


class ZeroPaxGemma4Block(BasePraxisLayer):
    """Zero Pax / Praxis Gemma 4 block subclassing `BasePraxisLayer`.

    Attributes:
        vocab_size: Vocabulary size.
        hidden_size: Hidden model dimension.
        intermediate_size: GeGLU FFN intermediate dimension.
        num_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        head_dim: Per-head projection dimension.
        rope_theta: RoPE base period.
        embed: Praxis token embedding layer.
        norm1: Pre-attention Praxis `RmsNorm`.
        attn: Praxis `GroupedQueryAttention`.
        norm2: Pre-FFN Praxis `RmsNorm`.
        gate_proj: GeGLU gate `Linear`.
        gelu: Exact `GELU(approximate=False)` layer.
        up_proj: GeGLU up `Linear`.
        down_proj: GeGLU down `Linear`.
        lm_head: Vocabulary output `Linear`.
    """

    vocab_size: int = 32
    hidden_size: int = 8
    intermediate_size: int = 16
    num_heads: int = 2
    num_kv_heads: int = 1
    head_dim: int = 4
    rope_theta: float = 10000.0
    embed: PaxEmbedding | None = None
    norm1: PaxRmsNorm | None = None
    attn: PaxGroupedQueryAttention | None = None
    norm2: PaxRmsNorm | None = None
    gate_proj: PaxLinear | None = None
    gelu: PaxGELU | None = None
    up_proj: PaxLinear | None = None
    down_proj: PaxLinear | None = None
    lm_head: PaxLinear | None = None

    def _ensure_sublayers(self) -> _PaxGemma4Sublayers:
        """Return initialized `_PaxGemma4Sublayers`, instantiating sublayers if needed.

        Returns:
            Populated `_PaxGemma4Sublayers` bundle.
        """
        if (
            self.embed is not None
            and self.norm1 is not None
            and self.attn is not None
            and self.norm2 is not None
            and self.gate_proj is not None
            and self.gelu is not None
            and self.up_proj is not None
            and self.down_proj is not None
            and self.lm_head is not None
        ):
            return _PaxGemma4Sublayers(
                embed=self.embed,
                norm1=self.norm1,
                attn=self.attn,
                norm2=self.norm2,
                gate_proj=self.gate_proj,
                gelu=self.gelu,
                up_proj=self.up_proj,
                down_proj=self.down_proj,
                lm_head=self.lm_head,
            )
        created = _PaxGemma4Sublayers(
            embed=PaxEmbedding(
                num_classes=self.vocab_size,
                input_dims=self.hidden_size,
            ),
            norm1=PaxRmsNorm(dim=self.hidden_size, epsilon=1e-6, direct_scale=True),
            attn=PaxGroupedQueryAttention(
                input_dim=self.hidden_size,
                hidden_dim=self.num_heads * self.head_dim,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                dim_per_head=self.head_dim,
                use_bias=False,
                use_rotary_position_emb=True,
                rope_theta=self.rope_theta,
            ),
            norm2=PaxRmsNorm(dim=self.hidden_size, epsilon=1e-6, direct_scale=True),
            gate_proj=PaxLinear(
                input_dims=self.hidden_size,
                output_dims=self.intermediate_size,
            ),
            gelu=PaxGELU(approximate=False),
            up_proj=PaxLinear(
                input_dims=self.hidden_size,
                output_dims=self.intermediate_size,
            ),
            down_proj=PaxLinear(
                input_dims=self.intermediate_size,
                output_dims=self.hidden_size,
            ),
            lm_head=PaxLinear(
                input_dims=self.hidden_size,
                output_dims=self.vocab_size,
            ),
        )
        self.embed = created.embed
        self.norm1 = created.norm1
        self.attn = created.attn
        self.norm2 = created.norm2
        self.gate_proj = created.gate_proj
        self.gelu = created.gelu
        self.up_proj = created.up_proj
        self.down_proj = created.down_proj
        self.lm_head = created.lm_head
        self._is_setup = True
        self._sync_declared_sublayers()
        return created

    def setup(self) -> None:
        """Instantiate Praxis sublayers for Gemma 4."""
        _ = self._ensure_sublayers()

    def __call__(
        self,
        inputs: PaxTensorOrScalar,
        *args: PaxTensorOrScalar,
        **kwargs: PaxTensorOrScalar,
    ) -> PaxTensor:
        """Execute the Zero Pax Gemma 4 forward pass in Eager or AoT mode.

        Args:
            inputs: Integer token ID `PaxTensor` of shape `(batch_size, seq_len)`.
            *args: Unused additional positional arguments.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Output logit `PaxTensor` of shape `(batch_size, seq_len, vocab_size)`.
        """
        _ = args, kwargs
        sub = self._ensure_sublayers()
        ids_t = self._to_tensor(inputs)
        h = sub.embed(ids_t)
        h_norm = sub.norm1(h)
        attn_out = sub.attn(h_norm, h_norm, h_norm)
        h = h + attn_out
        ff_in = sub.norm2(h)
        geglu = sub.gelu(sub.gate_proj(ff_in)) * sub.up_proj(ff_in)
        h = h + sub.down_proj(geglu)
        out: PaxTensor = sub.lm_head(h)
        return out


def get_zero_pax_gemma4(config: Gemma4Config | None = None) -> ZeroPaxGemma4Block:
    """Construct and return a `ZeroPaxGemma4Block` Praxis layer.

    Args:
        config: Optional `Gemma4Config` override.

    Returns:
        Initialized `ZeroPaxGemma4Block`.
    """
    cfg = config if config is not None else Gemma4Config()
    with EagerExecutionScope(True):
        layer = ZeroPaxGemma4Block(
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            rope_theta=cfg.rope_theta,
        )
        layer.setup()
        return layer


# -----------------------------------------------------------------------------
# 4. Pure JAX (`zero_jax`)
# -----------------------------------------------------------------------------
def _jax_apply_rope_btnh(
    x: JaxArray,
    seq_len: int,
    head_dim: int,
    rope_theta: float,
) -> JaxArray:
    """Apply half-split RoPE to 4-D `(batch, seq_len, heads, head_dim)` `JaxArray`.

    Args:
        x: Input query or key `JaxArray` of shape `(batch, seq_len, heads, head_dim)`.
        seq_len: Concrete sequence length `T`.
        head_dim: Per-head projection dimension `H`.
        rope_theta: Base wavelength `theta`.

    Returns:
        RoPE-rotated `JaxArray` of shape `(batch, seq_len, heads, head_dim)`.
    """
    half = head_dim // 2
    angles = as_jax(jnp.asarray(_build_rope_angles_btnh(seq_len, head_dim, rope_theta)))
    cos_a = as_jax(jnp.cos(angles))
    sin_a = as_jax(jnp.sin(angles))
    x1 = x[:, :, :, :half]
    x2 = x[:, :, :, half : 2 * half]
    rot1 = x1 * cos_a - x2 * sin_a
    rot2 = x1 * sin_a + x2 * cos_a
    return as_jax(jnp.concatenate([rot1, rot2], axis=-1))


def _jax_gemma4_forward(
    params: ParamDict,
    token_ids: JaxArray,
    config: Gemma4Config,
) -> JaxArray:
    """Execute functional pure `zero_jax` Gemma 4 forward pass.

    Args:
        params: Gemma 4 parameter dictionary.
        token_ids: Integer token ID `JaxArray` of shape `(batch_size, seq_len)`.
        config: `Gemma4Config` hyperparameters.

    Returns:
        Logit `JaxArray` of shape `(batch_size, seq_len, vocab_size)`.
    """
    t_shape = concrete_jax_shape(token_ids)
    batch_size = t_shape[0] if len(t_shape) > 0 else 1
    seq_len = t_shape[1] if len(t_shape) > 1 else 1
    n_heads = config.num_heads
    kv_heads = config.num_kv_heads
    head_dim = config.head_dim
    q_dim = n_heads * head_dim
    repeats = max(1, n_heads // kv_heads)

    inv_hidden = 1.0 / float(config.hidden_size)
    h = as_jax(params["emb"][token_ids])
    rms1 = as_jax(jnp.sqrt(jnp.sum(h * h, axis=-1, keepdims=True) * inv_hidden + 1e-6))
    h_norm = (h / rms1) * params["norm1_scale"]
    h_2d = h_norm.reshape((batch_size * seq_len, config.hidden_size))

    q_raw = h_2d.dot(params["wq"]).reshape((batch_size, seq_len, n_heads, head_dim))
    k_raw = h_2d.dot(params["wk"]).reshape((batch_size, seq_len, kv_heads, head_dim))
    v = h_2d.dot(params["wv"]).reshape((batch_size, seq_len, kv_heads, head_dim))

    q = _jax_apply_rope_btnh(q_raw, seq_len, head_dim, config.rope_theta)
    k = _jax_apply_rope_btnh(k_raw, seq_len, head_dim, config.rope_theta)

    if repeats > 1:
        k_rep = as_jax(
            jnp.concatenate(
                [
                    k[:, :, kv_idx : kv_idx + 1, :]
                    for kv_idx in range(kv_heads)
                    for _ in range(repeats)
                ],
                axis=2,
            )
        )
        v_rep = as_jax(
            jnp.concatenate(
                [
                    v[:, :, kv_idx : kv_idx + 1, :]
                    for kv_idx in range(kv_heads)
                    for _ in range(repeats)
                ],
                axis=2,
            )
        )
    else:
        k_rep = k
        v_rep = v

    q_bnhd = q.transpose((0, 2, 1, 3))
    k_bndh = k_rep.transpose((0, 2, 3, 1))
    v_bnhd = v_rep.transpose((0, 2, 1, 3))
    scores = as_jax(jnp.matmul(q_bnhd, k_bndh)) * (float(head_dim) ** -0.5)
    probs = as_jax(zero_jax.nn.softmax(scores, axis=-1))
    ctx_2d = (
        as_jax(jnp.matmul(probs, v_bnhd))
        .transpose((0, 2, 1, 3))
        .reshape((batch_size * seq_len, q_dim))
    )
    attn_out = ctx_2d.dot(params["wo"]).reshape(
        (batch_size, seq_len, config.hidden_size)
    )
    h = h + attn_out

    rms2 = as_jax(jnp.sqrt(jnp.sum(h * h, axis=-1, keepdims=True) * inv_hidden + 1e-6))
    ff_2d = ((h / rms2) * params["norm2_scale"]).reshape(
        (batch_size * seq_len, config.hidden_size)
    )
    gate = as_jax(zero_jax.nn.gelu(ff_2d.dot(params["w_gate"]), approximate=False))
    up = ff_2d.dot(params["w_up"])
    ff_out = (
        (gate * up)
        .dot(params["w_down"])
        .reshape((batch_size, seq_len, config.hidden_size))
    )
    h = h + ff_out
    logits = (
        h.reshape((batch_size * seq_len, config.hidden_size))
        .dot(params["w_lm"])
        .reshape((batch_size, seq_len, config.vocab_size))
    )
    return logits


def get_zero_jax_gemma4(config: Gemma4Config | None = None) -> JaxModelPair:
    """Return functional pure `zero_jax` `(init_params, forward)` pair for Gemma 4.

    Args:
        config: Optional `Gemma4Config` override.

    Returns:
        Tuple `(init_params, forward)` implementing Gemma 4 in `zero_jax`.
    """
    cfg = config if config is not None else Gemma4Config()

    def init_params(key: JaxArray) -> ParamDict:
        """Initialize Gemma 4 parameters deterministically from `key`.

        Args:
            key: PRNG key array.

        Returns:
            Initialized `ParamDict` for Gemma 4.
        """
        with EagerExecutionScope(True):
            seed_val = int(scalar_float(key[1]))
            weights = build_canonical_gemma4_weights(config=cfg, seed=seed_val)
            return {
                "emb": weights.emb,
                "norm1_scale": weights.norm1_scale,
                "wq": weights.wq,
                "wk": weights.wk,
                "wv": weights.wv,
                "wo": weights.wo,
                "norm2_scale": weights.norm2_scale,
                "w_gate": weights.w_gate,
                "w_up": weights.w_up,
                "w_down": weights.w_down,
                "w_lm": weights.w_lm,
            }

    def forward(
        params: ParamDict,
        x: JaxArray,
        is_training: bool = True,
    ) -> JaxArray:
        """Execute functional pure `zero_jax` Gemma 4 forward pass.

        Args:
            params: Gemma 4 parameter dictionary.
            x: Integer token ID array of shape `(batch_size, seq_len)`.
            is_training: Unused training-mode flag accepted for `JaxForwardFn` parity.

        Returns:
            Logit `JaxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        _ = is_training
        return _jax_gemma4_forward(params, x, cfg)

    return init_params, forward


# -----------------------------------------------------------------------------
# 5. Keras (`zero_keras`)
# -----------------------------------------------------------------------------
class ZeroKerasGemma4Block(zero_keras.Layer):
    """Zero Keras Gemma 4 `Layer` with `RMSNormalization`, RoPE, GQA, and GeGLU.

    Attributes:
        config: `Gemma4Config` hyperparameters.
        embed: Keras `Embedding` layer.
        norm1: Pre-attention Keras `RMSNormalization(epsilon=1e-6)`.
        q_proj: Query `Dense(use_bias=False)` layer.
        k_proj: Key `Dense(use_bias=False)` layer.
        v_proj: Value `Dense(use_bias=False)` layer.
        o_proj: Output `Dense(use_bias=False)` layer.
        norm2: Pre-FFN Keras `RMSNormalization(epsilon=1e-6)`.
        gate_proj: GeGLU gate `Dense(use_bias=False)` layer.
        up_proj: GeGLU up `Dense(use_bias=False)` layer.
        down_proj: GeGLU down `Dense(use_bias=False)` layer.
        lm_head: Output vocabulary `Dense(use_bias=False)` layer.
    """

    def __init__(self, config: Gemma4Config | None = None) -> None:
        """Initialize the `ZeroKerasGemma4Block` sublayers.

        Args:
            config: Optional `Gemma4Config` override.
        """
        cfg = config if config is not None else Gemma4Config()
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        with EagerExecutionScope(True):
            super().__init__()
            self.config: Gemma4Config = cfg
            self.embed = keras_layers.Embedding(
                cfg.vocab_size,
                cfg.hidden_size,
                embeddings_initializer="ones",
            )
            self.norm1 = keras_layers.RMSNormalization(epsilon=1e-6)
            self.q_proj = keras_layers.Dense(
                q_dim,
                use_bias=False,
                kernel_initializer="ones",
            )
            self.k_proj = keras_layers.Dense(
                kv_dim,
                use_bias=False,
                kernel_initializer="ones",
            )
            self.v_proj = keras_layers.Dense(
                kv_dim,
                use_bias=False,
                kernel_initializer="ones",
            )
            self.o_proj = keras_layers.Dense(
                cfg.hidden_size,
                use_bias=False,
                kernel_initializer="ones",
            )
            self.norm2 = keras_layers.RMSNormalization(epsilon=1e-6)
            self.gate_proj = keras_layers.Dense(
                cfg.intermediate_size,
                use_bias=False,
                kernel_initializer="ones",
            )
            self.up_proj = keras_layers.Dense(
                cfg.intermediate_size,
                use_bias=False,
                kernel_initializer="ones",
            )
            self.down_proj = keras_layers.Dense(
                cfg.hidden_size,
                use_bias=False,
                kernel_initializer="ones",
            )
            self.lm_head = keras_layers.Dense(
                cfg.vocab_size,
                use_bias=False,
                kernel_initializer="ones",
            )
            probe = zero_keras.ops.zeros((1, 4), dtype="int32")
            _ = self(probe)

    def call(
        self,
        inputs: KerasTensorLike
        | Mapping[str, KerasTensorLike]
        | Sequence[KerasTensorLike]
        | None,
        *args: KerasTensorLike,
        **kwargs: KerasConfigValue | KerasTensorLike,
    ) -> KerasTensorLike:
        """Execute the `ZeroKerasGemma4Block` forward pass in Eager or AoT mode.

        Args:
            inputs: Integer token tensor of shape `(batch_size, seq_len)`.
            *args: Unused additional positional operands.
            **kwargs: Unused additional keyword operands.

        Returns:
            Output logit tensor of shape `(batch_size, seq_len, vocab_size)`.
        """
        _ = args, kwargs
        token_in: KerasTensorLike = (
            zero_keras.ops.zeros((1, 4), dtype="int32")
            if inputs is None or isinstance(inputs, Mapping)
            else (
                inputs[0]
                if isinstance(inputs, (list, tuple))
                and len(inputs) > 0
                and not isinstance(inputs[0], (int, float))
                else inputs
            )
        )
        cfg = self.config
        k_ops = zero_keras.ops
        h = self.embed(token_in)
        raw_h_shape = (
            h.shape
            if isinstance(h, (KerasTensor, SwitcherooTensor))
            and isinstance(h.shape, tuple)
            else (1, 4, cfg.hidden_size)
        )
        batch_size = _dim_to_int(raw_h_shape[0] if len(raw_h_shape) > 0 else 1, 1)
        seq_len = _dim_to_int(raw_h_shape[1] if len(raw_h_shape) > 1 else 4, 4)
        n_heads = cfg.num_heads
        kv_heads = cfg.num_kv_heads
        head_dim = cfg.head_dim
        repeats = max(1, n_heads // kv_heads)

        h_norm = self.norm1(h)
        q_raw = k_ops.reshape(
            self.q_proj(h_norm), (batch_size, seq_len, n_heads, head_dim)
        )
        k_raw = k_ops.reshape(
            self.k_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim)
        )
        v = k_ops.reshape(
            self.v_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim)
        )

        angles = k_ops.convert_to_tensor(
            _build_rope_angles_btnh(seq_len, head_dim, cfg.rope_theta)
        )
        cos_a = k_ops.cos(angles)
        sin_a = k_ops.sin(angles)

        q_halves = k_ops.split(q_raw, 2, axis=-1)
        q1 = q_halves[0]
        q2 = q_halves[1]
        q = k_ops.concatenate(
            [
                k_ops.subtract(k_ops.multiply(q1, cos_a), k_ops.multiply(q2, sin_a)),
                k_ops.add(k_ops.multiply(q1, sin_a), k_ops.multiply(q2, cos_a)),
            ],
            axis=-1,
        )

        k_halves = k_ops.split(k_raw, 2, axis=-1)
        k1 = k_halves[0]
        k2 = k_halves[1]
        k = k_ops.concatenate(
            [
                k_ops.subtract(k_ops.multiply(k1, cos_a), k_ops.multiply(k2, sin_a)),
                k_ops.add(k_ops.multiply(k1, sin_a), k_ops.multiply(k2, cos_a)),
            ],
            axis=-1,
        )

        if repeats > 1:
            k_splits = k_ops.split(k, kv_heads, axis=2) if kv_heads > 1 else [k]
            v_splits = k_ops.split(v, kv_heads, axis=2) if kv_heads > 1 else [v]
            k_rep = k_ops.concatenate(
                [k_splits[kv_i] for kv_i in range(kv_heads) for _ in range(repeats)],
                axis=2,
            )
            v_rep = k_ops.concatenate(
                [v_splits[kv_i] for kv_i in range(kv_heads) for _ in range(repeats)],
                axis=2,
            )
        else:
            k_rep = k
            v_rep = v

        q_bnhd = k_ops.transpose(q, [0, 2, 1, 3])
        k_bndh = k_ops.transpose(k_rep, [0, 2, 3, 1])
        v_bnhd = k_ops.transpose(v_rep, [0, 2, 1, 3])
        scores = k_ops.multiply(k_ops.matmul(q_bnhd, k_bndh), float(head_dim) ** -0.5)
        probs = k_ops.softmax(scores, axis=-1)
        ctx = k_ops.reshape(
            k_ops.transpose(k_ops.matmul(probs, v_bnhd), [0, 2, 1, 3]),
            (batch_size, seq_len, n_heads * head_dim),
        )
        h = k_ops.add(h, self.o_proj(ctx))
        ff_in = self.norm2(h)
        gate = k_ops.gelu(self.gate_proj(ff_in), approximate=False)
        geglu = k_ops.multiply(gate, self.up_proj(ff_in))
        h = k_ops.add(h, self.down_proj(geglu))
        out: KerasTensorLike = self.lm_head(h)
        return out


def get_zero_keras_gemma4(config: Gemma4Config | None = None) -> ZeroKerasGemma4Block:
    """Construct and return a `ZeroKerasGemma4Block` model.

    Args:
        config: Optional `Gemma4Config` override.

    Returns:
        Initialized `ZeroKerasGemma4Block`.
    """
    with EagerExecutionScope(True):
        return ZeroKerasGemma4Block(config=config)


# -----------------------------------------------------------------------------
# 6. MLX (`zero_mlx`)
# -----------------------------------------------------------------------------
class ZeroMlxGemma4Block(mlx_nn.Module):
    """Zero MLX Gemma 4 block with `mlx_nn.RMSNorm`, `mlx_nn.RoPE`, GQA, and GeGLU.

    Attributes:
        config: `Gemma4Config` hyperparameters.
        embed: MLX `Embedding` layer.
        norm1: Pre-attention MLX `RMSNorm(eps=1e-6)`.
        rope: MLX `RoPE(dims=head_dim, traditional=False)`.
        q_proj: Query `Linear(bias=False)` layer.
        k_proj: Key `Linear(bias=False)` layer.
        v_proj: Value `Linear(bias=False)` layer.
        o_proj: Output `Linear(bias=False)` layer.
        norm2: Pre-FFN MLX `RMSNorm(eps=1e-6)`.
        gate_proj: GeGLU gate `Linear(bias=False)`.
        up_proj: GeGLU up `Linear(bias=False)`.
        down_proj: GeGLU down `Linear(bias=False)`.
        lm_head: Output vocabulary `Linear(bias=False)`.
    """

    def __init__(self, config: Gemma4Config | None = None) -> None:
        """Initialize `ZeroMlxGemma4Block`.

        Args:
            config: Optional `Gemma4Config` override.
        """
        cfg = config if config is not None else Gemma4Config()
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        with EagerExecutionScope(True):
            zmx.random.seed(0)
            super().__init__()
            self.config: Gemma4Config = cfg
            self.embed = mlx_nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.norm1 = mlx_nn.RMSNorm(cfg.hidden_size, eps=1e-6)
            self.rope = mlx_nn.RoPE(
                dims=cfg.head_dim,
                traditional=False,
                base=cfg.rope_theta,
            )
            self.q_proj = mlx_nn.Linear(cfg.hidden_size, q_dim, bias=False)
            self.k_proj = mlx_nn.Linear(cfg.hidden_size, kv_dim, bias=False)
            self.v_proj = mlx_nn.Linear(cfg.hidden_size, kv_dim, bias=False)
            self.o_proj = mlx_nn.Linear(q_dim, cfg.hidden_size, bias=False)
            self.norm2 = mlx_nn.RMSNorm(cfg.hidden_size, eps=1e-6)
            self.gate_proj = mlx_nn.Linear(
                cfg.hidden_size, cfg.intermediate_size, bias=False
            )
            self.up_proj = mlx_nn.Linear(
                cfg.hidden_size, cfg.intermediate_size, bias=False
            )
            self.down_proj = mlx_nn.Linear(
                cfg.intermediate_size, cfg.hidden_size, bias=False
            )
            self.lm_head = mlx_nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def __call__(self, token_ids: MlxArray) -> MlxArray:
        """Execute the Zero MLX Gemma 4 forward pass in Eager or AoT mode.

        Args:
            token_ids: Integer token `MlxArray` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `MlxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        cfg = self.config
        batch_size = _dim_to_int(token_ids.shape[0], 1)
        seq_len = _dim_to_int(token_ids.shape[1], 1)
        n_heads = cfg.num_heads
        kv_heads = cfg.num_kv_heads
        head_dim = cfg.head_dim
        repeats = max(1, n_heads // kv_heads)

        h = self.embed(token_ids)
        h_norm = self.norm1(h)
        q_bnth = zmx.transpose(
            zmx.reshape(self.q_proj(h_norm), (batch_size, seq_len, n_heads, head_dim)),
            axes=(0, 2, 1, 3),
        )
        k_bnth = zmx.transpose(
            zmx.reshape(self.k_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim)),
            axes=(0, 2, 1, 3),
        )
        v_bnth = zmx.transpose(
            zmx.reshape(self.v_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim)),
            axes=(0, 2, 1, 3),
        )

        q_rot = self.rope(q_bnth)
        k_rot = self.rope(k_bnth)

        if repeats > 1:
            k_rep = zmx.concatenate(
                [
                    k_rot[:, kv_i : kv_i + 1, :, :]
                    for kv_i in range(kv_heads)
                    for _ in range(repeats)
                ],
                axis=1,
            )
            v_rep = zmx.concatenate(
                [
                    v_bnth[:, kv_i : kv_i + 1, :, :]
                    for kv_i in range(kv_heads)
                    for _ in range(repeats)
                ],
                axis=1,
            )
        else:
            k_rep = k_rot
            v_rep = v_bnth

        scores = zmx.matmul(q_rot, zmx.transpose(k_rep, axes=(0, 1, 3, 2))) * (
            float(head_dim) ** -0.5
        )
        probs = zmx.softmax(scores, axis=-1)
        ctx = zmx.reshape(
            zmx.transpose(zmx.matmul(probs, v_rep), axes=(0, 2, 1, 3)),
            (batch_size, seq_len, n_heads * head_dim),
        )
        h = h + self.o_proj(ctx)
        ff_in = self.norm2(h)
        geglu = mlx_nn.gelu(self.gate_proj(ff_in)) * self.up_proj(ff_in)
        h = h + self.down_proj(geglu)
        out: MlxArray = self.lm_head(h)
        return out


def get_zero_mlx_gemma4(config: Gemma4Config | None = None) -> ZeroMlxGemma4Block:
    """Construct and return a `ZeroMlxGemma4Block` instance.

    Args:
        config: Optional `Gemma4Config` override.

    Returns:
        Initialized `ZeroMlxGemma4Block`.
    """
    with EagerExecutionScope(True):
        return ZeroMlxGemma4Block(config=config)


# -----------------------------------------------------------------------------
# 7. PyTorch (`zero_torch`)
# -----------------------------------------------------------------------------
class ZeroPyTorchGemma4Block(torch_nn.Module):
    """Zero PyTorch Gemma 4 block with `torch_nn.RMSNorm`, RoPE, GQA, and GeGLU.

    Attributes:
        config: `Gemma4Config` hyperparameters.
        embed: PyTorch `Embedding` layer.
        norm1: Pre-attention PyTorch `RMSNorm(eps=1e-6)`.
        q_proj: Query `Linear(bias=False)`.
        k_proj: Key `Linear(bias=False)`.
        v_proj: Value `Linear(bias=False)`.
        o_proj: Output `Linear(bias=False)`.
        norm2: Pre-FFN PyTorch `RMSNorm(eps=1e-6)`.
        gate_proj: GeGLU gate `Linear(bias=False)`.
        up_proj: GeGLU up `Linear(bias=False)`.
        down_proj: GeGLU down `Linear(bias=False)`.
        lm_head: Vocabulary output `Linear(bias=False)`.
    """

    def __init__(self, config: Gemma4Config | None = None) -> None:
        """Initialize `ZeroPyTorchGemma4Block`.

        Args:
            config: Optional `Gemma4Config` override.
        """
        cfg = config if config is not None else Gemma4Config()
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        with EagerExecutionScope(True):
            super().__init__()
            zero_torch.manual_seed(0)
            self.config: Gemma4Config = cfg
            self.embed = torch_nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.norm1 = torch_nn.RMSNorm(cfg.hidden_size, eps=1e-6)
            self.q_proj = torch_nn.Linear(cfg.hidden_size, q_dim, bias=False)
            self.k_proj = torch_nn.Linear(cfg.hidden_size, kv_dim, bias=False)
            self.v_proj = torch_nn.Linear(cfg.hidden_size, kv_dim, bias=False)
            self.o_proj = torch_nn.Linear(q_dim, cfg.hidden_size, bias=False)
            self.norm2 = torch_nn.RMSNorm(cfg.hidden_size, eps=1e-6)
            self.gate_proj = torch_nn.Linear(
                cfg.hidden_size, cfg.intermediate_size, bias=False
            )
            self.up_proj = torch_nn.Linear(
                cfg.hidden_size, cfg.intermediate_size, bias=False
            )
            self.down_proj = torch_nn.Linear(
                cfg.intermediate_size, cfg.hidden_size, bias=False
            )
            self.lm_head = torch_nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, token_ids: TorchTensor) -> TorchTensor:
        """Execute the Zero PyTorch Gemma 4 forward pass in Eager or AoT mode.

        Args:
            token_ids: Integer token `TorchTensor` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `TorchTensor` of shape `(batch_size, seq_len, vocab_size)`.
        """
        cfg = self.config
        batch_size = _dim_to_int(token_ids.shape[0], 1)
        seq_len = _dim_to_int(token_ids.shape[1], 1)
        n_heads = cfg.num_heads
        kv_heads = cfg.num_kv_heads
        head_dim = cfg.head_dim
        half = head_dim // 2
        repeats = max(1, n_heads // kv_heads)

        h = self.embed(token_ids)
        h_norm = self.norm1(h)
        q_bnth = (
            self.q_proj(h_norm)
            .reshape(batch_size, seq_len, n_heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        k_bnth = (
            self.k_proj(h_norm)
            .reshape(batch_size, seq_len, kv_heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        v_bnth = (
            self.v_proj(h_norm)
            .reshape(batch_size, seq_len, kv_heads, head_dim)
            .permute(0, 2, 1, 3)
        )

        angles = zero_torch.tensor(
            _build_rope_angles_bnth(seq_len, head_dim, cfg.rope_theta)
        ).reshape(1, 1, seq_len, half)
        cos_a = zero_torch.cos(angles)
        sin_a = zero_torch.sin(angles)

        q1 = q_bnth[:, :, :, :half]
        q2 = q_bnth[:, :, :, half : 2 * half]
        q_rot = zero_torch.concatenate(
            [q1 * cos_a - q2 * sin_a, q1 * sin_a + q2 * cos_a], dim=-1
        )

        k1 = k_bnth[:, :, :, :half]
        k2 = k_bnth[:, :, :, half : 2 * half]
        k_rot = zero_torch.concatenate(
            [k1 * cos_a - k2 * sin_a, k1 * sin_a + k2 * cos_a], dim=-1
        )

        if repeats > 1:
            k_rep = zero_torch.concatenate(
                [
                    k_rot[:, kv_i : kv_i + 1, :, :]
                    for kv_i in range(kv_heads)
                    for _ in range(repeats)
                ],
                dim=1,
            )
            v_rep = zero_torch.concatenate(
                [
                    v_bnth[:, kv_i : kv_i + 1, :, :]
                    for kv_i in range(kv_heads)
                    for _ in range(repeats)
                ],
                dim=1,
            )
        else:
            k_rep = k_rot
            v_rep = v_bnth

        scores = zero_torch.matmul(q_rot, k_rep.permute(0, 1, 3, 2)) * (
            float(head_dim) ** -0.5
        )
        probs = zero_torch.nn.functional.softmax(scores, dim=-1)
        ctx = (
            zero_torch.matmul(probs, v_rep)
            .permute(0, 2, 1, 3)
            .reshape(batch_size, seq_len, n_heads * head_dim)
        )
        h = h + self.o_proj(ctx)
        ff_in = self.norm2(h)
        gate = zero_torch.nn.functional.gelu(self.gate_proj(ff_in), approximate="none")
        geglu = gate * self.up_proj(ff_in)
        h = h + self.down_proj(geglu)
        out: TorchTensor = self.lm_head(h)
        return out


def get_zero_pytorch_gemma4(
    config: Gemma4Config | None = None,
) -> ZeroPyTorchGemma4Block:
    """Construct and return a `ZeroPyTorchGemma4Block` instance.

    Args:
        config: Optional `Gemma4Config` override.

    Returns:
        Initialized `ZeroPyTorchGemma4Block`.
    """
    with EagerExecutionScope(True):
        return ZeroPyTorchGemma4Block(config=config)


# -----------------------------------------------------------------------------
# 8. TensorFlow (`zero_tensorflow`)
# -----------------------------------------------------------------------------
class ZeroTensorFlowGemma4Block(ztf.Module):
    """Zero TensorFlow Gemma 4 block using `ztf.gather`, RMSNorm, RoPE, GQA, and GeGLU.

    Attributes:
        config: `Gemma4Config` hyperparameters.
        emb: Token embedding variable `(vocab_size, hidden_size)`.
        norm1_scale: Pre-attention RMSNorm scale variable `(hidden_size,)`.
        wq: Query weight variable `(hidden_size, num_heads * head_dim)`.
        wk: Key weight variable `(hidden_size, num_kv_heads * head_dim)`.
        wv: Value weight variable `(hidden_size, num_kv_heads * head_dim)`.
        wo: Attention output weight variable `(num_heads * head_dim, hidden_size)`.
        norm2_scale: Pre-FFN RMSNorm scale variable `(hidden_size,)`.
        w_gate: GeGLU gate weight variable `(hidden_size, intermediate_size)`.
        w_up: GeGLU up weight variable `(hidden_size, intermediate_size)`.
        w_down: GeGLU down weight variable `(intermediate_size, hidden_size)`.
        w_lm: Vocabulary output weight variable `(hidden_size, vocab_size)`.
    """

    def __init__(
        self,
        config: Gemma4Config | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize `ZeroTensorFlowGemma4Block` variables.

        Args:
            config: Optional `Gemma4Config` override.
            name: Optional module name.
        """
        cfg = config if config is not None else Gemma4Config()
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        with EagerExecutionScope(True):
            super().__init__(name=name)
            self.config: Gemma4Config = cfg
            self.emb = ztf.Variable(ztf.ones((cfg.vocab_size, cfg.hidden_size)) * 0.25)
            self.norm1_scale = ztf.Variable(ztf.ones((cfg.hidden_size,)))
            self.wq = ztf.Variable(ztf.ones((cfg.hidden_size, q_dim)) * 0.25)
            self.wk = ztf.Variable(ztf.ones((cfg.hidden_size, kv_dim)) * 0.25)
            self.wv = ztf.Variable(ztf.ones((cfg.hidden_size, kv_dim)) * 0.25)
            self.wo = ztf.Variable(ztf.ones((q_dim, cfg.hidden_size)) * 0.25)
            self.norm2_scale = ztf.Variable(ztf.ones((cfg.hidden_size,)))
            self.w_gate = ztf.Variable(
                ztf.ones((cfg.hidden_size, cfg.intermediate_size)) * 0.25
            )
            self.w_up = ztf.Variable(
                ztf.ones((cfg.hidden_size, cfg.intermediate_size)) * 0.25
            )
            self.w_down = ztf.Variable(
                ztf.ones((cfg.intermediate_size, cfg.hidden_size)) * 0.25
            )
            self.w_lm = ztf.Variable(ztf.ones((cfg.hidden_size, cfg.vocab_size)) * 0.25)

    def __call__(self, token_ids: TfTensor) -> TfTensor:
        """Execute the Zero TensorFlow Gemma 4 forward pass in Eager or AoT mode.

        Args:
            token_ids: Integer token `TfTensor` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `TfTensor` of shape `(batch_size, seq_len, vocab_size)`.
        """
        cfg = self.config
        batch_size = _dim_to_int(token_ids.shape[0], 1)
        seq_len = _dim_to_int(token_ids.shape[1], 1)
        n_heads = cfg.num_heads
        kv_heads = cfg.num_kv_heads
        head_dim = cfg.head_dim
        half = head_dim // 2
        q_dim = n_heads * head_dim
        repeats = max(1, n_heads // kv_heads)

        h = ztf.gather(self.emb, token_ids, axis=0)
        rms1 = ztf.sqrt(ztf.reduce_mean(h * h, axis=-1, keepdims=True) + 1e-6)
        h_norm_2d = ztf.reshape(
            (h / rms1) * self.norm1_scale,
            (batch_size * seq_len, cfg.hidden_size),
        )

        q_bnth = ztf.transpose(
            ztf.reshape(
                ztf.matmul(h_norm_2d, self.wq), (batch_size, seq_len, n_heads, head_dim)
            ),
            perm=[0, 2, 1, 3],
        )
        k_bnth = ztf.transpose(
            ztf.reshape(
                ztf.matmul(h_norm_2d, self.wk),
                (batch_size, seq_len, kv_heads, head_dim),
            ),
            perm=[0, 2, 1, 3],
        )
        v_bnth = ztf.transpose(
            ztf.reshape(
                ztf.matmul(h_norm_2d, self.wv),
                (batch_size, seq_len, kv_heads, head_dim),
            ),
            perm=[0, 2, 1, 3],
        )

        angles_raw = raise_on_zoo_err(
            require_initialized(
                ztf.constant(
                    _build_rope_angles_bnth(seq_len, head_dim, cfg.rope_theta)
                ),
                "ZeroTensorFlowGemma4Block.rope_angles",
            )
        )
        angles_const = ztf.reshape(angles_raw, (1, 1, seq_len, half))
        cos_a = ztf.cos(angles_const)
        sin_a = ztf.sin(angles_const)

        idx_first = raise_on_zoo_err(
            require_initialized(
                ztf.constant(list(range(half)), dtype="int32"),
                "ZeroTensorFlowGemma4Block.idx_first",
            )
        )
        idx_second = raise_on_zoo_err(
            require_initialized(
                ztf.constant(list(range(half, 2 * half)), dtype="int32"),
                "ZeroTensorFlowGemma4Block.idx_second",
            )
        )
        q1 = ztf.gather(q_bnth, idx_first, axis=3)
        q2 = ztf.gather(q_bnth, idx_second, axis=3)
        q_rot = ztf.concat([q1 * cos_a - q2 * sin_a, q1 * sin_a + q2 * cos_a], axis=-1)

        k1 = ztf.gather(k_bnth, idx_first, axis=3)
        k2 = ztf.gather(k_bnth, idx_second, axis=3)
        k_rot = ztf.concat([k1 * cos_a - k2 * sin_a, k1 * sin_a + k2 * cos_a], axis=-1)

        if repeats > 1:
            rep_indices = raise_on_zoo_err(
                require_initialized(
                    ztf.constant(
                        [kv_i for kv_i in range(kv_heads) for _ in range(repeats)],
                        dtype="int32",
                    ),
                    "ZeroTensorFlowGemma4Block.rep_indices",
                )
            )
            k_rep = ztf.gather(k_rot, rep_indices, axis=1)
            v_rep = ztf.gather(v_bnth, rep_indices, axis=1)
        else:
            k_rep = k_rot
            v_rep = v_bnth

        scores = ztf.matmul(q_rot, ztf.transpose(k_rep, perm=[0, 1, 3, 2])) * (
            float(head_dim) ** -0.5
        )
        probs = ztf.nn.softmax(scores, axis=-1)
        ctx_2d = ztf.reshape(
            ztf.transpose(ztf.matmul(probs, v_rep), perm=[0, 2, 1, 3]),
            (batch_size * seq_len, q_dim),
        )
        attn_out = ztf.reshape(
            ztf.matmul(ctx_2d, self.wo),
            (batch_size, seq_len, cfg.hidden_size),
        )
        h = h + attn_out

        rms2 = ztf.sqrt(ztf.reduce_mean(h * h, axis=-1, keepdims=True) + 1e-6)
        ff_2d = ztf.reshape(
            (h / rms2) * self.norm2_scale,
            (batch_size * seq_len, cfg.hidden_size),
        )
        gate = ztf.nn.gelu(ztf.matmul(ff_2d, self.w_gate), approximate=False)
        up = ztf.matmul(ff_2d, self.w_up)
        ff_out = ztf.reshape(
            ztf.matmul(gate * up, self.w_down),
            (batch_size, seq_len, cfg.hidden_size),
        )
        h = h + ff_out
        logits_2d = ztf.matmul(
            ztf.reshape(h, (batch_size * seq_len, cfg.hidden_size)),
            self.w_lm,
        )
        return ztf.reshape(logits_2d, (batch_size, seq_len, cfg.vocab_size))


def get_zero_tensorflow_gemma4(
    config: Gemma4Config | None = None,
) -> ZeroTensorFlowGemma4Block:
    """Construct and return a `ZeroTensorFlowGemma4Block` instance.

    Args:
        config: Optional `Gemma4Config` override.

    Returns:
        Initialized `ZeroTensorFlowGemma4Block`.
    """
    with EagerExecutionScope(True):
        return ZeroTensorFlowGemma4Block(config=config)


# -----------------------------------------------------------------------------
# Canonical 8-Dialect Specs (`build_canonical_gemma4_specs`)
# -----------------------------------------------------------------------------
def _jax_to_pax_gemma(arr: JaxArray) -> PaxTensor:
    """Convert a `JaxArray` into a `PaxTensor` via `ZERO_PAX_TENSOR_ISO`.

    Args:
        arr: Source `JaxArray`.

    Returns:
        Wrapped `PaxTensor`.
    """
    _ = ZERO_PAX_TENSOR_ISO
    return PaxTensor.from_compiler_tensor(to_compiler_tensor(arr))


def _jax_to_keras_gemma(arr: JaxArray, dtype: str = "float32") -> KerasTensor:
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


def _build_jax_pure_gemma4_module(
    weights: CanonicalGemma4Weights,
    config: Gemma4Config,
) -> PurePyTreeModule:
    """Build a `PurePyTreeModule` wrapping pure `zero_jax` Gemma 4 forward pass.

    Args:
        weights: Canonical Gemma 4 weight bundle.
        config: `Gemma4Config` hyperparameters.

    Returns:
        `PurePyTreeModule` ready for `ZERO_JAX_DIALECT_CONTRACT` AoT tracing.
    """
    params_tree: dict[str, SwitcherooTensor] = {
        "emb": to_compiler_tensor(weights.emb),
        "norm1_scale": to_compiler_tensor(weights.norm1_scale),
        "wq": to_compiler_tensor(weights.wq),
        "wk": to_compiler_tensor(weights.wk),
        "wv": to_compiler_tensor(weights.wv),
        "wo": to_compiler_tensor(weights.wo),
        "norm2_scale": to_compiler_tensor(weights.norm2_scale),
        "w_gate": to_compiler_tensor(weights.w_gate),
        "w_up": to_compiler_tensor(weights.w_up),
        "w_down": to_compiler_tensor(weights.w_down),
        "w_lm": to_compiler_tensor(weights.w_lm),
    }

    def pure_forward(
        p_tree: TensorTree,
        b_tree: TensorTree,
        inputs: tuple[SwitcherooTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute pure `zero_jax` Gemma 4 forward pass on compiler `Tensor` trees.

        Args:
            p_tree: Mapping of Gemma 4 parameter `SwitcherooTensor` leaves.
            b_tree: Non-trainable buffer `TensorTree`.
            inputs: Single-element input tuple `(token_ids_tensor,)`.

        Returns:
            `Ok((output_tensor, b_tree))` or `Err(InvariantViolationFault)`.
        """
        if not isinstance(p_tree, Mapping) or len(inputs) == 0:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_zoo.gemma.jax",
                    invariant="valid_pytree_inputs",
                    context="Expected mapping params and non-empty inputs.",
                )
            )
        jax_params: ParamDict = {
            k: JaxArray(v) for k, v in p_tree.items() if isinstance(v, SwitcherooTensor)
        }
        out_jax = _jax_gemma4_forward(jax_params, JaxArray(inputs[0]), config)
        return Ok((to_compiler_tensor(out_jax), b_tree))

    return PurePyTreeModule(params=params_tree, buffers={}, forward_fn=pure_forward)


def build_canonical_gemma4_specs(
    seed: int = 42,
) -> dict[FrontendDialectId, ZooWorkloadDialectSpec]:
    """Build 8-dialect dual-mode (Eager + AoT) Gemma 4 specs with shared weights.

    Args:
        seed: Deterministic integer seed for shared canonical weights.

    Returns:
        Mapping from each `FrontendDialectId` to its `ZooWorkloadDialectSpec`.
    """
    cfg = Gemma4Config()
    with EagerExecutionScope(True):
        weights = build_canonical_gemma4_weights(config=cfg, seed=seed)
        tokens_jax = as_jax(jnp.asarray([[0, 3, 6, 9], [1, 4, 7, 10]], dtype=jnp.int32))
        tokens_sw = to_compiler_tensor(tokens_jax)

        wq_3d = as_jax(
            jnp.reshape(weights.wq, (cfg.hidden_size, cfg.num_heads, cfg.head_dim))
        )
        wk_3d = as_jax(
            jnp.reshape(weights.wk, (cfg.hidden_size, cfg.num_kv_heads, cfg.head_dim))
        )
        wv_3d = as_jax(
            jnp.reshape(weights.wv, (cfg.hidden_size, cfg.num_kv_heads, cfg.head_dim))
        )
        wo_3d = as_jax(
            jnp.reshape(weights.wo, (cfg.num_heads, cfg.head_dim, cfg.hidden_size))
        )

        flat_params: ParamDict = {
            "emb": weights.emb,
            "norm1_scale": weights.norm1_scale,
            "wq": weights.wq,
            "wk": weights.wk,
            "wv": weights.wv,
            "wo": weights.wo,
            "norm2_scale": weights.norm2_scale,
            "w_gate": weights.w_gate,
            "w_up": weights.w_up,
            "w_down": weights.w_down,
            "w_lm": weights.w_lm,
        }

        # 1. Flax NNX
        nnx_model = ZeroGemma4Block(cfg, rngs=nnx.Rngs(seed))
        nnx_model.embed.embedding.value = weights.emb
        nnx_n1 = raise_on_zoo_err(
            require_initialized(nnx_model.norm1.scale, "nnx.norm1.scale")
        )
        nnx_n1.value = weights.norm1_scale
        nnx_model.q_proj.kernel.value = weights.wq
        nnx_model.k_proj.kernel.value = weights.wk
        nnx_model.v_proj.kernel.value = weights.wv
        nnx_model.o_proj.kernel.value = weights.wo
        nnx_n2 = raise_on_zoo_err(
            require_initialized(nnx_model.norm2.scale, "nnx.norm2.scale")
        )
        nnx_n2.value = weights.norm2_scale
        nnx_model.gate_proj.kernel.value = weights.w_gate
        nnx_model.up_proj.kernel.value = weights.w_up
        nnx_model.down_proj.kernel.value = weights.w_down
        nnx_model.lm_head.kernel.value = weights.w_lm

        # 2. Flax Linen
        linen_mod = ZeroFlaxLinenGemma4Block(config=cfg)
        linen_bound = linen_mod.bind(_param_dict_to_linen_gemma4_variables(flat_params))

        # 3. Pax / Praxis
        pax_model = get_zero_pax_gemma4(config=cfg)
        tokens_pax = _jax_to_pax_gemma(tokens_jax)
        _ = pax_model(tokens_pax)
        pax_sub = pax_model._ensure_sublayers()
        pax_sub.embed.register_parameter("w", _jax_to_pax_gemma(weights.emb))
        pax_sub.norm1.register_parameter(
            "scale", _jax_to_pax_gemma(weights.norm1_scale)
        )
        pax_sub.attn.register_parameter("w_q", _jax_to_pax_gemma(wq_3d))
        pax_sub.attn.register_parameter("w_k", _jax_to_pax_gemma(wk_3d))
        pax_sub.attn.register_parameter("w_v", _jax_to_pax_gemma(wv_3d))
        pax_sub.attn.register_parameter("w_o", _jax_to_pax_gemma(wo_3d))
        pax_sub.norm2.register_parameter(
            "scale", _jax_to_pax_gemma(weights.norm2_scale)
        )
        pax_sub.gate_proj.register_parameter("w", _jax_to_pax_gemma(weights.w_gate))
        pax_sub.up_proj.register_parameter("w", _jax_to_pax_gemma(weights.w_up))
        pax_sub.down_proj.register_parameter("w", _jax_to_pax_gemma(weights.w_down))
        pax_sub.lm_head.register_parameter("w", _jax_to_pax_gemma(weights.w_lm))

        # 4. Pure JAX
        jax_pure_mod = _build_jax_pure_gemma4_module(weights, cfg)

        # 5. Keras
        keras_model = ZeroKerasGemma4Block(config=cfg)
        tokens_keras = _jax_to_keras_gemma(tokens_jax, dtype="int32")
        _ = keras_model(tokens_keras)
        assign_keras_var(keras_model.embed.embeddings, _jax_to_keras_gemma(weights.emb))
        assign_keras_var(
            keras_model.norm1.gamma, _jax_to_keras_gemma(weights.norm1_scale)
        )
        assign_keras_var(keras_model.q_proj.kernel, _jax_to_keras_gemma(weights.wq))
        assign_keras_var(keras_model.k_proj.kernel, _jax_to_keras_gemma(weights.wk))
        assign_keras_var(keras_model.v_proj.kernel, _jax_to_keras_gemma(weights.wv))
        assign_keras_var(keras_model.o_proj.kernel, _jax_to_keras_gemma(weights.wo))
        assign_keras_var(
            keras_model.norm2.gamma, _jax_to_keras_gemma(weights.norm2_scale)
        )
        assign_keras_var(
            keras_model.gate_proj.kernel, _jax_to_keras_gemma(weights.w_gate)
        )
        assign_keras_var(keras_model.up_proj.kernel, _jax_to_keras_gemma(weights.w_up))
        assign_keras_var(
            keras_model.down_proj.kernel, _jax_to_keras_gemma(weights.w_down)
        )
        assign_keras_var(keras_model.lm_head.kernel, _jax_to_keras_gemma(weights.w_lm))

        # 6. MLX (Linear weight is (out, in))
        mlx_model = ZeroMlxGemma4Block(config=cfg)
        mlx_model.embed.weight = MlxArray(to_compiler_tensor(weights.emb))
        mlx_model.norm1.weight = MlxArray(to_compiler_tensor(weights.norm1_scale))
        mlx_model.q_proj.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.wq)))
        )
        mlx_model.k_proj.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.wk)))
        )
        mlx_model.v_proj.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.wv)))
        )
        mlx_model.o_proj.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.wo)))
        )
        mlx_model.norm2.weight = MlxArray(to_compiler_tensor(weights.norm2_scale))
        mlx_model.gate_proj.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.w_gate)))
        )
        mlx_model.up_proj.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.w_up)))
        )
        mlx_model.down_proj.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.w_down)))
        )
        mlx_model.lm_head.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.w_lm)))
        )
        tokens_mlx = MlxArray(tokens_sw)

        # 7. PyTorch (Linear weight is (out, in))
        torch_model = ZeroPyTorchGemma4Block(config=cfg)
        torch_model.eval()
        pt_emb = raise_on_zoo_err(
            require_initialized(torch_model.embed.weight, "pt.embed.weight")
        )
        pt_n1 = raise_on_zoo_err(
            require_initialized(torch_model.norm1.weight, "pt.norm1.weight")
        )
        pt_wq = raise_on_zoo_err(
            require_initialized(torch_model.q_proj.weight, "pt.q_proj.weight")
        )
        pt_wk = raise_on_zoo_err(
            require_initialized(torch_model.k_proj.weight, "pt.k_proj.weight")
        )
        pt_wv = raise_on_zoo_err(
            require_initialized(torch_model.v_proj.weight, "pt.v_proj.weight")
        )
        pt_wo = raise_on_zoo_err(
            require_initialized(torch_model.o_proj.weight, "pt.o_proj.weight")
        )
        pt_n2 = raise_on_zoo_err(
            require_initialized(torch_model.norm2.weight, "pt.norm2.weight")
        )
        pt_wg = raise_on_zoo_err(
            require_initialized(torch_model.gate_proj.weight, "pt.gate_proj.weight")
        )
        pt_wu = raise_on_zoo_err(
            require_initialized(torch_model.up_proj.weight, "pt.up_proj.weight")
        )
        pt_wd = raise_on_zoo_err(
            require_initialized(torch_model.down_proj.weight, "pt.down_proj.weight")
        )
        pt_wlm = raise_on_zoo_err(
            require_initialized(torch_model.lm_head.weight, "pt.lm_head.weight")
        )
        pt_emb.copy_(TorchTensor(to_compiler_tensor(weights.emb)))
        pt_n1.copy_(TorchTensor(to_compiler_tensor(weights.norm1_scale)))
        pt_wq.copy_(TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.wq)))))
        pt_wk.copy_(TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.wk)))))
        pt_wv.copy_(TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.wv)))))
        pt_wo.copy_(TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.wo)))))
        pt_n2.copy_(TorchTensor(to_compiler_tensor(weights.norm2_scale)))
        pt_wg.copy_(
            TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.w_gate))))
        )
        pt_wu.copy_(
            TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.w_up))))
        )
        pt_wd.copy_(
            TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.w_down))))
        )
        pt_wlm.copy_(
            TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.w_lm))))
        )
        tokens_torch = TorchTensor(tokens_sw)

        # 8. TensorFlow
        tf_model = ZeroTensorFlowGemma4Block(config=cfg)
        tf_model.emb.assign(wrap_tf_tensor(to_compiler_tensor(weights.emb)))
        tf_model.norm1_scale.assign(
            wrap_tf_tensor(to_compiler_tensor(weights.norm1_scale))
        )
        tf_model.wq.assign(wrap_tf_tensor(to_compiler_tensor(weights.wq)))
        tf_model.wk.assign(wrap_tf_tensor(to_compiler_tensor(weights.wk)))
        tf_model.wv.assign(wrap_tf_tensor(to_compiler_tensor(weights.wv)))
        tf_model.wo.assign(wrap_tf_tensor(to_compiler_tensor(weights.wo)))
        tf_model.norm2_scale.assign(
            wrap_tf_tensor(to_compiler_tensor(weights.norm2_scale))
        )
        tf_model.w_gate.assign(wrap_tf_tensor(to_compiler_tensor(weights.w_gate)))
        tf_model.w_up.assign(wrap_tf_tensor(to_compiler_tensor(weights.w_up)))
        tf_model.w_down.assign(wrap_tf_tensor(to_compiler_tensor(weights.w_down)))
        tf_model.w_lm.assign(wrap_tf_tensor(to_compiler_tensor(weights.w_lm)))
        tokens_tf = wrap_tf_tensor(tokens_sw)

    def _run_nnx() -> JaxArray:
        """Execute Flax NNX Gemma 4 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return nnx_model(tokens_jax)

    def _trace_nnx() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace Flax NNX Gemma 4 to AoT IR.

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
            "gemma4",
            "flax_nnx",
        )

    def _run_linen() -> JaxArray:
        """Execute bound Flax Linen Gemma 4 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return as_jax(linen_bound(tokens_jax))

    def _trace_linen() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace bound Flax Linen Gemma 4 to AoT IR.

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
            "gemma4",
            "flax_linen",
        )

    def _run_pax() -> JaxArray:
        """Execute Praxis Gemma 4 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return to_jax_array(pax_model(tokens_pax))

    def _trace_pax() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace Praxis Gemma 4 to AoT IR.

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
            "gemma4",
            "zero_pax",
        )

    def _run_jax() -> JaxArray:
        """Execute pure `zero_jax` Gemma 4 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return _jax_gemma4_forward(flat_params, tokens_jax, cfg)

    def _trace_jax() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace pure `zero_jax` Gemma 4 to AoT IR.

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
            "gemma4",
            "zero_jax",
        )

    def _run_keras() -> JaxArray:
        """Execute `zero_keras` Gemma 4 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return to_jax_array(keras_model(tokens_keras))

    def _trace_keras() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_keras` Gemma 4 to AoT IR.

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
            "gemma4",
            "zero_keras",
        )

    def _run_mlx() -> JaxArray:
        """Execute `zero_mlx` Gemma 4 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return to_jax_array(mlx_model(tokens_mlx))

    def _trace_mlx() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_mlx` Gemma 4 to AoT IR.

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
            "gemma4",
            "zero_mlx",
        )

    def _run_torch() -> JaxArray:
        """Execute `zero_torch` Gemma 4 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return to_jax_array(torch_model(tokens_torch))

    def _trace_torch() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_torch` Gemma 4 to AoT IR.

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
            "gemma4",
            "zero_torch",
        )

    def _run_tf() -> JaxArray:
        """Execute `zero_tensorflow` Gemma 4 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return to_jax_array(tf_model(tokens_tf))

    def _trace_tf() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_tensorflow` Gemma 4 to AoT IR.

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
            "gemma4",
            "zero_tensorflow",
        )

    return {
        "flax_nnx": ZooWorkloadDialectSpec(
            workload="gemma4",
            dialect="flax_nnx",
            eager_runner=_run_nnx,
            aot_tracer=_trace_nnx,
            semantic_contract=GEMMA4_SEMANTIC_CONTRACT,
        ),
        "flax_linen": ZooWorkloadDialectSpec(
            workload="gemma4",
            dialect="flax_linen",
            eager_runner=_run_linen,
            aot_tracer=_trace_linen,
            semantic_contract=GEMMA4_SEMANTIC_CONTRACT,
        ),
        "zero_pax": ZooWorkloadDialectSpec(
            workload="gemma4",
            dialect="zero_pax",
            eager_runner=_run_pax,
            aot_tracer=_trace_pax,
            semantic_contract=GEMMA4_SEMANTIC_CONTRACT,
        ),
        "zero_jax": ZooWorkloadDialectSpec(
            workload="gemma4",
            dialect="zero_jax",
            eager_runner=_run_jax,
            aot_tracer=_trace_jax,
            semantic_contract=GEMMA4_SEMANTIC_CONTRACT,
        ),
        "zero_keras": ZooWorkloadDialectSpec(
            workload="gemma4",
            dialect="zero_keras",
            eager_runner=_run_keras,
            aot_tracer=_trace_keras,
            semantic_contract=GEMMA4_SEMANTIC_CONTRACT,
        ),
        "zero_mlx": ZooWorkloadDialectSpec(
            workload="gemma4",
            dialect="zero_mlx",
            eager_runner=_run_mlx,
            aot_tracer=_trace_mlx,
            semantic_contract=GEMMA4_SEMANTIC_CONTRACT,
        ),
        "zero_torch": ZooWorkloadDialectSpec(
            workload="gemma4",
            dialect="zero_torch",
            eager_runner=_run_torch,
            aot_tracer=_trace_torch,
            semantic_contract=GEMMA4_SEMANTIC_CONTRACT,
        ),
        "zero_tensorflow": ZooWorkloadDialectSpec(
            workload="gemma4",
            dialect="zero_tensorflow",
            eager_runner=_run_tf,
            aot_tracer=_trace_tf,
            semantic_contract=GEMMA4_SEMANTIC_CONTRACT,
        ),
    }


# -----------------------------------------------------------------------------
# Public Verification Helpers
# -----------------------------------------------------------------------------
def get_gemma4_zero() -> bool:
    """Construct and execute the Gemma 4 architecture in `zero_flax.nnx`.

    Returns:
        `True` if the `ZeroGemma4Block` forward pass produces finite expected logits.
    """
    ensure_eager_mode()
    cfg = Gemma4Config()
    model = ZeroGemma4Block(cfg, rngs=nnx.Rngs(0))
    tokens = as_jax(jnp.asarray([[0, 1, 2, 3], [4, 5, 6, 7]]))
    logits = model(tokens)
    zero_chex.assert_tree_all_finite(logits)
    return bool(concrete_jax_shape(logits) == (2, 4, cfg.vocab_size))


def get_gemma4_native() -> bool:
    """Construct and execute the Gemma 4 architecture across Praxis and NNX dialects.

    Returns:
        `True` if Praxis RMSNorm + GQA and NNX Gemma 4 blocks match and succeed.
    """
    ensure_eager_mode()
    cfg = Gemma4Config()
    rms_pax = PaxRmsNorm(dim=cfg.hidden_size)
    rms_nnx = nnx.RMSNorm(cfg.hidden_size, rngs=nnx.Rngs(0))
    gqa = PaxGroupedQueryAttention(
        input_dim=cfg.hidden_size,
        hidden_dim=cfg.hidden_size,
        num_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        dim_per_head=cfg.head_dim,
    )
    x_pax = PaxTensor([0.5] * (2 * 4 * cfg.hidden_size), (2, 4, cfg.hidden_size))
    x_jax = to_jax_array(x_pax)
    h_pax = rms_pax(x_pax)
    h_nnx = rms_nnx(x_jax)
    attn_pax = gqa(h_pax, h_pax, h_pax)
    attn_jax = to_jax_array(attn_pax)
    zero_chex.assert_tree_all_finite(attn_jax)
    return verify_all_checks(
        [
            check_equivalence(h_pax, h_nnx, rtol=1e-3, atol=1e-3),
            bool(attn_pax.shape == (2, 4, cfg.hidden_size)),
            get_gemma4_zero(),
        ]
    )


def load_gemma4_weights() -> bool:
    """Serialize and restore Gemma 4 weights using `zero_orbax.checkpoint`.

    Returns:
        `True` if checkpoint round-trip restoration and inference parity succeed.
    """
    ensure_eager_mode()
    cfg = Gemma4Config()
    model = ZeroGemma4Block(cfg, rngs=nnx.Rngs(42))
    tokens = as_jax(jnp.asarray([[1, 2, 3, 4]]))
    expected_logits = model(tokens)
    gate_kernel: JaxArray = as_jax(model.gate_proj.kernel.value)
    lm_kernel: JaxArray = as_jax(model.lm_head.kernel.value)
    checkpointer = ocp.PyTreeCheckpointer()
    with tempfile.TemporaryDirectory() as tmpdir:
        gate_path = Path(tmpdir) / "gemma4_gate"
        lm_path = Path(tmpdir) / "gemma4_lm"
        checkpointer.save(str(gate_path), to_compiler_tensor(gate_kernel))
        checkpointer.save(str(lm_path), to_compiler_tensor(lm_kernel))
        restored_gate = as_restored_jax(checkpointer.restore(str(gate_path)))
        restored_lm = as_restored_jax(checkpointer.restore(str(lm_path)))
        zero_chex.assert_trees_all_close(gate_kernel, restored_gate)
        zero_chex.assert_trees_all_close(lm_kernel, restored_lm)
        model.gate_proj.kernel.value = restored_gate
        model.lm_head.kernel.value = restored_lm
        restored_logits = model(tokens)
    archive_params = {"gate": gate_kernel, "lm_head": lm_kernel}
    expected_archive = param_dict_to_frozen_archive(archive_params)
    archive_ok = verify_archive_bytes_match(
        expected_archive,
        encode_param_archive_bytes(archive_params),
    )
    return verify_all_checks(
        [archive_ok, check_equivalence(expected_logits, restored_logits)]
    )


def t_gemma4_inference() -> bool:
    """Run deterministic 8-dialect cross-frontend Gemma 4 forward inference check.

    Returns:
        `True` if all 8 frontend dialects produce equivalent Gemma 4 logits.
    """
    ensure_eager_mode()
    specs = build_canonical_gemma4_specs(seed=7)
    anchor_out = specs["flax_nnx"].eager_runner()
    zero_chex.assert_tree_all_finite(anchor_out)
    checks = [
        check_equivalence(anchor_out, spec.eager_runner()) for spec in specs.values()
    ]
    return verify_all_checks(checks)


def t_gemma4_edge_cases() -> bool:
    """Verify Gemma 4 boundary token IDs and GeGLU numerical parity.

    Returns:
        `True` if boundary token IDs and GeGLU activation parity pass.
    """
    ensure_eager_mode()
    cfg = Gemma4Config()
    model = ZeroGemma4Block(cfg, rngs=nnx.Rngs(9))
    boundary_tokens = as_jax(jnp.asarray([[0, cfg.vocab_size - 1]]))
    logits = model(boundary_tokens)
    zero_chex.assert_tree_all_finite(logits)
    x_val = as_jax(jnp.asarray([[-1.0, 0.0, 1.0, 2.0]]))
    geglu_a = as_jax(zero_jax.nn.gelu(x_val, approximate=False)) * x_val
    geglu_b = nnx.gelu(x_val, approximate=False) * x_val
    return verify_all_checks(
        [
            bool(concrete_jax_shape(logits) == (1, 2, cfg.vocab_size)),
            check_equivalence(geglu_a, geglu_b),
        ]
    )


__all__ = [
    "CanonicalGemma4Weights",
    "GEMMA4_SEMANTIC_CONTRACT",
    "Gemma4Config",
    "ZeroFlaxLinenGemma4Adapter",
    "ZeroFlaxLinenGemma4Block",
    "ZeroGemma4Block",
    "ZeroKerasGemma4Block",
    "ZeroMlxGemma4Block",
    "ZeroPaxGemma4Block",
    "ZeroPyTorchGemma4Block",
    "ZeroTensorFlowGemma4Block",
    "build_canonical_gemma4_specs",
    "build_canonical_gemma4_weights",
    "get_gemma4_native",
    "get_gemma4_zero",
    "get_zero_flax_linen_gemma4",
    "get_zero_jax_gemma4",
    "get_zero_keras_gemma4",
    "get_zero_mlx_gemma4",
    "get_zero_pax_gemma4",
    "get_zero_pytorch_gemma4",
    "get_zero_tensorflow_gemma4",
    "load_gemma4_weights",
    "t_gemma4_edge_cases",
    "t_gemma4_inference",
]
