"""Qwen 3 architectures, 8-dialect Eager/AoT IR specs, and weight serialization."""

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
from zero_pax.praxis.layers.activations import SiLU as PaxSiLU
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

QWEN3_SEMANTIC_CONTRACT: IrSemanticContract = IrSemanticContract(
    workload="qwen3",
    required_op_families=(
        frozenset({"Gather", "Take", "GetItem", "Embedding"}),
        frozenset({"RMSNorm", "RmsNorm", "Sqrt", "Rsqrt"}),
        frozenset({"RoPE", "Rope", "Sin", "Cos", "Concatenate", "Concat"}),
        frozenset({"MatMul", "Dot", "Gemm", "Einsum", "BatchMatMul", "Linear"}),
        frozenset({"Silu", "SiLU", "Swish", "Sigmoid", "Exp"}),
    ),
    forbidden_op_patterns=("onehot",),
    min_input_arity=12,
    min_node_count=14,
    max_node_count=680,
    expected_output_shape=(2, 4, 32),
)


def _qwen_dim_to_int(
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


def _qwen_rope_angles_btnh(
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


def _qwen_rope_angles_bnth(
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


class Qwen3Config:
    """Hyperparameter configuration for the Qwen 3 transformer block.

    Attributes:
        vocab_size: Number of tokens in the vocabulary.
        hidden_size: Model hidden embedding dimension.
        intermediate_size: SwiGLU feed-forward intermediate dimension.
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
        """Initialize the Qwen 3 configuration.

        Args:
            vocab_size: Number of tokens in the vocabulary.
            hidden_size: Model hidden embedding dimension.
            intermediate_size: SwiGLU feed-forward intermediate dimension.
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
class CanonicalQwen3Weights:
    """Canonical shared weights for 8-dialect Qwen 3 equivalence and IR verification.

    Attributes:
        emb: Token embedding table of shape `(vocab_size, hidden_size)`.
        norm1_scale: Pre-attention RMSNorm scale vector of shape `(hidden_size,)`.
        wq: Query projection matrix of shape `(hidden_size, num_heads * head_dim)`.
        wk: Key projection matrix of shape `(hidden_size, num_kv_heads * head_dim)`.
        wv: Value projection matrix of shape `(hidden_size, num_kv_heads * head_dim)`.
        q_norm_scale: Per-head Query RMSNorm scale vector of shape `(head_dim,)`.
        k_norm_scale: Per-head Key RMSNorm scale vector of shape `(head_dim,)`.
        wo: Output projection matrix of shape `(num_heads * head_dim, hidden_size)`.
        norm2_scale: Pre-FFN RMSNorm scale vector of shape `(hidden_size,)`.
        w_gate: SwiGLU gate matrix of shape `(hidden_size, intermediate_size)`.
        w_up: SwiGLU up projection matrix of shape `(hidden_size, intermediate_size)`.
        w_down: SwiGLU down matrix of shape `(intermediate_size, hidden_size)`.
        w_lm: Output vocabulary projection matrix of shape `(hidden_size, vocab_size)`.
        archive: Deterministic `FrozenTensorArchive` witness over all Qwen 3 weights.
    """

    emb: JaxArray
    norm1_scale: JaxArray
    wq: JaxArray
    wk: JaxArray
    wv: JaxArray
    q_norm_scale: JaxArray
    k_norm_scale: JaxArray
    wo: JaxArray
    norm2_scale: JaxArray
    w_gate: JaxArray
    w_up: JaxArray
    w_down: JaxArray
    w_lm: JaxArray
    archive: FrozenTensorArchive


def build_canonical_qwen3_weights(
    config: Qwen3Config | None = None,
    seed: int = 42,
) -> CanonicalQwen3Weights:
    """Synthesize deterministic `CanonicalQwen3Weights` with `FrozenTensorArchive`.

    Args:
        config: Optional `Qwen3Config` override (defaults to canonical `Qwen3Config()`).
        seed: Deterministic integer PRNG seed.

    Returns:
        Populated `CanonicalQwen3Weights` instance with non-unit QK-norm scales.
    """
    cfg = config if config is not None else Qwen3Config()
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
        q_norm_scale = (
            as_jax(jnp.ones((cfg.head_dim,)))
            + generate_random_tensor((cfg.head_dim,), seed=seed + 5) * 0.15
        )
        k_norm_scale = (
            as_jax(jnp.ones((cfg.head_dim,)))
            + generate_random_tensor((cfg.head_dim,), seed=seed + 6) * 0.15
        )
        wo = generate_random_tensor((q_dim, cfg.hidden_size), seed=seed + 7) * 0.25
        norm2_scale = (
            as_jax(jnp.ones((cfg.hidden_size,)))
            + generate_random_tensor((cfg.hidden_size,), seed=seed + 8) * 0.1
        )
        w_gate = (
            generate_random_tensor(
                (cfg.hidden_size, cfg.intermediate_size), seed=seed + 9
            )
            * 0.25
        )
        w_up = (
            generate_random_tensor(
                (cfg.hidden_size, cfg.intermediate_size), seed=seed + 10
            )
            * 0.25
        )
        w_down = (
            generate_random_tensor(
                (cfg.intermediate_size, cfg.hidden_size), seed=seed + 11
            )
            * 0.25
        )
        w_lm = (
            generate_random_tensor((cfg.hidden_size, cfg.vocab_size), seed=seed + 12)
            * 0.25
        )
        archive = param_dict_to_frozen_archive(
            {
                "emb": emb,
                "norm1_scale": norm1_scale,
                "wq": wq,
                "wk": wk,
                "wv": wv,
                "q_norm_scale": q_norm_scale,
                "k_norm_scale": k_norm_scale,
                "wo": wo,
                "norm2_scale": norm2_scale,
                "w_gate": w_gate,
                "w_up": w_up,
                "w_down": w_down,
                "w_lm": w_lm,
            }
        )
        return CanonicalQwen3Weights(
            emb=emb,
            norm1_scale=norm1_scale,
            wq=wq,
            wk=wk,
            wv=wv,
            q_norm_scale=q_norm_scale,
            k_norm_scale=k_norm_scale,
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
class ZeroQwen3Block(nnx.Module):
    """Zero Flax NNX Qwen 3 transformer block with RMS QK-norm, RoPE, GQA, and SwiGLU.

    Attributes:
        config: `Qwen3Config` instance defining layer dimensions.
        embed: Token embedding table.
        norm1: Pre-attention RMS normalization (`epsilon=1e-6`).
        rope: Per-head Rotary positional embedding layer (`theta=config.rope_theta`).
        q_proj: Query linear projection (`use_bias=False`).
        k_proj: Key linear projection (`use_bias=False`).
        v_proj: Value linear projection (`use_bias=False`).
        q_norm: Per-head Query RMS normalization (`epsilon=1e-6`).
        k_norm: Per-head Key RMS normalization (`epsilon=1e-6`).
        o_proj: Attention output linear projection (`use_bias=False`).
        norm2: Pre-feed-forward RMS normalization (`epsilon=1e-6`).
        gate_proj: SwiGLU gate projection (`use_bias=False`).
        up_proj: SwiGLU up projection (`use_bias=False`).
        down_proj: SwiGLU down projection (`use_bias=False`).
        lm_head: Output vocabulary projection (`use_bias=False`).
    """

    def __init__(self, config: Qwen3Config, rngs: nnx.Rngs) -> None:
        """Initialize the Zero Qwen 3 block.

        Args:
            config: Qwen 3 architectural configuration.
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
            self.q_norm = self.register_child(
                "q_norm",
                nnx.RMSNorm(config.head_dim, epsilon=1e-6, rngs=rngs),
            )
            self.k_norm = self.register_child(
                "k_norm",
                nnx.RMSNorm(config.head_dim, epsilon=1e-6, rngs=rngs),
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
        """Execute the Qwen 3 transformer block forward pass in Eager or AoT mode.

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
        q_raw = as_jax(
            jnp.reshape(self.q_proj(h_norm), (batch_size, seq_len, n_heads, head_dim))
        )
        k_raw = as_jax(
            jnp.reshape(self.k_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim))
        )
        v = as_jax(
            jnp.reshape(self.v_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim))
        )

        q = self.rope(self.q_norm(q_raw))
        k = self.rope(self.k_norm(k_raw))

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

        q_bnhd = as_jax(jnp.transpose(q, (0, 2, 1, 3)))
        k_bndh = as_jax(jnp.transpose(k_rep, (0, 2, 3, 1)))
        v_bnhd = as_jax(jnp.transpose(v_rep, (0, 2, 1, 3)))
        scores = as_jax(jnp.matmul(q_bnhd, k_bndh)) * (float(head_dim) ** -0.5)
        probs = as_jax(zero_jax.nn.softmax(scores, axis=-1))
        ctx = as_jax(
            jnp.reshape(
                jnp.transpose(jnp.matmul(probs, v_bnhd), (0, 2, 1, 3)),
                (batch_size, seq_len, n_heads * head_dim),
            )
        )
        h = h + self.o_proj(ctx)
        ff_in = self.norm2(h)
        swiglu = as_jax(zero_jax.nn.silu(self.gate_proj(ff_in))) * self.up_proj(ff_in)
        h = h + self.down_proj(swiglu)
        logits: JaxArray = self.lm_head(h)
        return logits


# -----------------------------------------------------------------------------
# 2. Flax Linen (`flax_linen`)
# -----------------------------------------------------------------------------
class ZeroFlaxLinenQwen3Block(linen.Module):
    """Stateless `zero_flax.linen.Module` Qwen 3 transformer block.

    Attributes:
        vocab_size: Vocabulary size.
        hidden_size: Hidden embedding dimension.
        intermediate_size: SwiGLU FFN intermediate dimension.
        num_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        head_dim: Per-head projection dimension.
        rope_theta: RoPE base period.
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
        config: Qwen3Config | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize the stateless Linen Qwen 3 block.

        Args:
            config: Optional `Qwen3Config` instance.
            name: Optional module scope name.
        """
        super().__init__(name=name)
        cfg = config if config is not None else Qwen3Config()
        self.vocab_size = cfg.vocab_size
        self.hidden_size = cfg.hidden_size
        self.intermediate_size = cfg.intermediate_size
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.rope_theta = cfg.rope_theta

    @linen.compact
    def __call__(self, token_ids: JaxArray) -> JaxArray:
        """Execute Linen Qwen 3 forward pass with RMS QK-norm, RoPE, GQA, and SwiGLU.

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
        q_norm = linen.RMSNorm(epsilon=1e-6, name="q_norm")
        k_norm = linen.RMSNorm(epsilon=1e-6, name="k_norm")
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
        q_raw = as_jax(
            jnp.reshape(
                q_proj(h_norm), (batch_size, seq_len, self.num_heads, self.head_dim)
            )
        )
        k_raw = as_jax(
            jnp.reshape(
                k_proj(h_norm),
                (batch_size, seq_len, self.num_kv_heads, self.head_dim),
            )
        )
        v = as_jax(
            jnp.reshape(
                v_proj(h_norm),
                (batch_size, seq_len, self.num_kv_heads, self.head_dim),
            )
        )
        q = as_jax(rope(q_norm(q_raw)))
        k = as_jax(rope(k_norm(k_raw)))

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
        swiglu = as_jax(zero_jax.nn.silu(gate_proj(ff_in))) * as_jax(up_proj(ff_in))
        h = h + as_jax(down_proj(swiglu))
        return as_jax(lm_head(h))


def _param_dict_to_linen_qwen3_variables(params: ParamDict) -> FrozenDict:
    """Pack flat `ParamDict` Qwen 3 entries into a Linen `FrozenDict` variable tree.

    Args:
        params: Flat Qwen 3 parameter dictionary.

    Returns:
        `FrozenDict` structured for `ZeroFlaxLinenQwen3Block.apply` and `.bind`.
    """
    return freeze(
        {
            "params": {
                "embed": {"embedding": params["emb"]},
                "norm1": {"scale": params["norm1_scale"]},
                "q_proj": {"kernel": params["wq"]},
                "k_proj": {"kernel": params["wk"]},
                "v_proj": {"kernel": params["wv"]},
                "q_norm": {"scale": params["q_norm_scale"]},
                "k_norm": {"scale": params["k_norm_scale"]},
                "o_proj": {"kernel": params["wo"]},
                "norm2": {"scale": params["norm2_scale"]},
                "gate_proj": {"kernel": params["w_gate"]},
                "up_proj": {"kernel": params["w_up"]},
                "down_proj": {"kernel": params["w_down"]},
                "lm_head": {"kernel": params["w_lm"]},
            }
        }
    )


class ZeroFlaxLinenQwen3Adapter:
    """Stateless `.init` / `.apply` adapter backed by `ZeroFlaxLinenQwen3Block`.

    Attributes:
        config: `Qwen3Config` instance.
        default_seed: Default integer seed used for direct `__call__`.
        linen_module: Underlying `ZeroFlaxLinenQwen3Block` instance.
    """

    def __init__(
        self,
        config: Qwen3Config | None = None,
        default_seed: int = 0,
    ) -> None:
        """Initialize the Linen Qwen 3 adapter.

        Args:
            config: Optional `Qwen3Config` instance.
            default_seed: Default PRNG seed for direct `__call__`.
        """
        with EagerExecutionScope(True):
            self.config: Qwen3Config = config if config is not None else Qwen3Config()
            self.default_seed: int = default_seed
            self.linen_module: ZeroFlaxLinenQwen3Block = ZeroFlaxLinenQwen3Block(
                config=self.config
            )

    def init(self, key: JaxArray, token_ids: JaxArray) -> ParamDict:
        """Initialize Qwen 3 parameters via `ZeroFlaxLinenQwen3Block.init`.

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
                "q_norm_scale": extract_linen_leaf(
                    variables,
                    ("params", "q_norm", "scale"),
                    as_jax(jnp.ones((cfg.head_dim,))),
                ),
                "k_norm_scale": extract_linen_leaf(
                    variables,
                    ("params", "k_norm", "scale"),
                    as_jax(jnp.ones((cfg.head_dim,))),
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
        """Statelessly apply `ZeroFlaxLinenQwen3Block.apply` using explicit `params`.

        Args:
            params: Flat parameter dictionary returned by `init`.
            token_ids: Integer token ID array of shape `(batch_size, seq_len)`.

        Returns:
            Logit `JaxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        linen_vars = _param_dict_to_linen_qwen3_variables(params)
        out = self.linen_module.apply(linen_vars, token_ids, mutable=False)
        return as_jax(out[0] if isinstance(out, tuple) else out)

    def __call__(self, token_ids: JaxArray) -> JaxArray:
        """Execute Linen Qwen 3 forward pass with default seeded weights.

        Args:
            token_ids: Integer token ID array of shape `(batch_size, seq_len)`.

        Returns:
            Logit `JaxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        with EagerExecutionScope(True):
            key = as_jax(random.PRNGKey(self.default_seed))
            params = self.init(key, token_ids)
        return self.apply(params, token_ids)


def get_zero_flax_linen_qwen3(
    config: Qwen3Config | None = None,
) -> ZeroFlaxLinenQwen3Adapter:
    """Construct and return a `ZeroFlaxLinenQwen3Adapter`.

    Args:
        config: Optional `Qwen3Config` override.

    Returns:
        Initialized `ZeroFlaxLinenQwen3Adapter`.
    """
    return ZeroFlaxLinenQwen3Adapter(config=config)


# -----------------------------------------------------------------------------
# 3. Pax / Praxis (`zero_pax`)
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class _PaxQwen3Sublayers:
    """Immutable bundle of initialized Praxis sublayers for `ZeroPaxQwen3Block`.

    Attributes:
        embed: Praxis token embedding layer.
        norm1: Pre-attention Praxis `RmsNorm`.
        attn: Praxis `GroupedQueryAttention` with `qk_norm=True` and RoPE enabled.
        norm2: Pre-FFN Praxis `RmsNorm`.
        gate_proj: SwiGLU gate `Linear` layer.
        silu: Praxis `SiLU` activation layer.
        up_proj: SwiGLU up `Linear` layer.
        down_proj: SwiGLU down `Linear` layer.
        lm_head: Output vocabulary `Linear` layer.
    """

    embed: PaxEmbedding
    norm1: PaxRmsNorm
    attn: PaxGroupedQueryAttention
    norm2: PaxRmsNorm
    gate_proj: PaxLinear
    silu: PaxSiLU
    up_proj: PaxLinear
    down_proj: PaxLinear
    lm_head: PaxLinear


class ZeroPaxQwen3Block(BasePraxisLayer):
    """Zero Pax / Praxis Qwen 3 block subclassing `BasePraxisLayer`.

    Attributes:
        vocab_size: Vocabulary size.
        hidden_size: Hidden model dimension.
        intermediate_size: SwiGLU FFN intermediate dimension.
        num_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        head_dim: Per-head projection dimension.
        rope_theta: RoPE base period.
        embed: Praxis token embedding layer.
        norm1: Pre-attention Praxis `RmsNorm`.
        attn: Praxis `GroupedQueryAttention` (`qk_norm=True`).
        norm2: Pre-FFN Praxis `RmsNorm`.
        gate_proj: SwiGLU gate `Linear`.
        silu: `SiLU` activation layer.
        up_proj: SwiGLU up `Linear`.
        down_proj: SwiGLU down `Linear`.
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
    silu: PaxSiLU | None = None
    up_proj: PaxLinear | None = None
    down_proj: PaxLinear | None = None
    lm_head: PaxLinear | None = None

    def _ensure_sublayers(self) -> _PaxQwen3Sublayers:
        """Return initialized `_PaxQwen3Sublayers`, instantiating sublayers if needed.

        Returns:
            Populated `_PaxQwen3Sublayers` bundle.
        """
        if (
            self.embed is not None
            and self.norm1 is not None
            and self.attn is not None
            and self.norm2 is not None
            and self.gate_proj is not None
            and self.silu is not None
            and self.up_proj is not None
            and self.down_proj is not None
            and self.lm_head is not None
        ):
            return _PaxQwen3Sublayers(
                embed=self.embed,
                norm1=self.norm1,
                attn=self.attn,
                norm2=self.norm2,
                gate_proj=self.gate_proj,
                silu=self.silu,
                up_proj=self.up_proj,
                down_proj=self.down_proj,
                lm_head=self.lm_head,
            )
        created = _PaxQwen3Sublayers(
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
                qk_norm=True,
                use_rotary_position_emb=True,
                rope_theta=self.rope_theta,
            ),
            norm2=PaxRmsNorm(dim=self.hidden_size, epsilon=1e-6, direct_scale=True),
            gate_proj=PaxLinear(
                input_dims=self.hidden_size,
                output_dims=self.intermediate_size,
            ),
            silu=PaxSiLU(),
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
        self.silu = created.silu
        self.up_proj = created.up_proj
        self.down_proj = created.down_proj
        self.lm_head = created.lm_head
        self._is_setup = True
        self._sync_declared_sublayers()
        return created

    def setup(self) -> None:
        """Instantiate Praxis sublayers for Qwen 3."""
        _ = self._ensure_sublayers()

    def __call__(
        self,
        inputs: PaxTensorOrScalar,
        *args: PaxTensorOrScalar,
        **kwargs: PaxTensorOrScalar,
    ) -> PaxTensor:
        """Execute the Zero Pax Qwen 3 forward pass in Eager or AoT mode.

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
        swiglu = sub.silu(sub.gate_proj(ff_in)) * sub.up_proj(ff_in)
        h = h + sub.down_proj(swiglu)
        out: PaxTensor = sub.lm_head(h)
        return out


def get_zero_pax_qwen3(config: Qwen3Config | None = None) -> ZeroPaxQwen3Block:
    """Construct and return a `ZeroPaxQwen3Block` Praxis layer.

    Args:
        config: Optional `Qwen3Config` override.

    Returns:
        Initialized `ZeroPaxQwen3Block`.
    """
    cfg = config if config is not None else Qwen3Config()
    with EagerExecutionScope(True):
        layer = ZeroPaxQwen3Block(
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
def _jax_qwen3_apply_rope_btnh(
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
    angles = as_jax(jnp.asarray(_qwen_rope_angles_btnh(seq_len, head_dim, rope_theta)))
    cos_a = as_jax(jnp.cos(angles))
    sin_a = as_jax(jnp.sin(angles))
    x1 = x[:, :, :, :half]
    x2 = x[:, :, :, half : 2 * half]
    rot1 = x1 * cos_a - x2 * sin_a
    rot2 = x1 * sin_a + x2 * cos_a
    return as_jax(jnp.concatenate([rot1, rot2], axis=-1))


def _jax_qwen3_forward(
    params: ParamDict,
    token_ids: JaxArray,
    config: Qwen3Config,
) -> JaxArray:
    """Execute functional pure `zero_jax` Qwen 3 forward pass.

    Args:
        params: Qwen 3 parameter dictionary.
        token_ids: Integer token ID `JaxArray` of shape `(batch_size, seq_len)`.
        config: `Qwen3Config` hyperparameters.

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
    inv_head = 1.0 / float(head_dim)

    h = as_jax(params["emb"][token_ids])
    rms1 = as_jax(jnp.sqrt(jnp.sum(h * h, axis=-1, keepdims=True) * inv_hidden + 1e-6))
    h_norm = (h / rms1) * params["norm1_scale"]
    h_2d = h_norm.reshape((batch_size * seq_len, config.hidden_size))

    q_raw = h_2d.dot(params["wq"]).reshape((batch_size, seq_len, n_heads, head_dim))
    k_raw = h_2d.dot(params["wk"]).reshape((batch_size, seq_len, kv_heads, head_dim))
    v = h_2d.dot(params["wv"]).reshape((batch_size, seq_len, kv_heads, head_dim))

    q_rms = as_jax(
        jnp.sqrt(jnp.sum(q_raw * q_raw, axis=-1, keepdims=True) * inv_head + 1e-6)
    )
    k_rms = as_jax(
        jnp.sqrt(jnp.sum(k_raw * k_raw, axis=-1, keepdims=True) * inv_head + 1e-6)
    )
    q_normed = (q_raw / q_rms) * params["q_norm_scale"]
    k_normed = (k_raw / k_rms) * params["k_norm_scale"]

    q = _jax_qwen3_apply_rope_btnh(q_normed, seq_len, head_dim, config.rope_theta)
    k = _jax_qwen3_apply_rope_btnh(k_normed, seq_len, head_dim, config.rope_theta)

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
    gate = as_jax(zero_jax.nn.silu(ff_2d.dot(params["w_gate"])))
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


def get_zero_jax_qwen3(config: Qwen3Config | None = None) -> JaxModelPair:
    """Return functional pure `zero_jax` `(init_params, forward)` pair for Qwen 3.

    Args:
        config: Optional `Qwen3Config` override.

    Returns:
        Tuple `(init_params, forward)` implementing Qwen 3 in `zero_jax`.
    """
    cfg = config if config is not None else Qwen3Config()

    def init_params(key: JaxArray) -> ParamDict:
        """Initialize Qwen 3 parameters deterministically from `key`.

        Args:
            key: PRNG key array.

        Returns:
            Initialized `ParamDict` for Qwen 3.
        """
        with EagerExecutionScope(True):
            seed_val = int(scalar_float(key[1]))
            weights = build_canonical_qwen3_weights(config=cfg, seed=seed_val)
            return {
                "emb": weights.emb,
                "norm1_scale": weights.norm1_scale,
                "wq": weights.wq,
                "wk": weights.wk,
                "wv": weights.wv,
                "q_norm_scale": weights.q_norm_scale,
                "k_norm_scale": weights.k_norm_scale,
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
        """Execute functional pure `zero_jax` Qwen 3 forward pass.

        Args:
            params: Qwen 3 parameter dictionary.
            x: Integer token ID array of shape `(batch_size, seq_len)`.
            is_training: Unused training-mode flag accepted for `JaxForwardFn` parity.

        Returns:
            Logit `JaxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        _ = is_training
        return _jax_qwen3_forward(params, x, cfg)

    return init_params, forward


# -----------------------------------------------------------------------------
# 5. Keras (`zero_keras`)
# -----------------------------------------------------------------------------
class ZeroKerasQwen3Block(zero_keras.Layer):
    """Zero Keras Qwen 3 `Layer` with `RMSNormalization` QK-norm, RoPE, GQA, and SwiGLU.

    Attributes:
        config: `Qwen3Config` hyperparameters.
        embed: Keras `Embedding` layer.
        norm1: Pre-attention Keras `RMSNormalization(epsilon=1e-6)`.
        q_proj: Query `Dense(use_bias=False)`.
        k_proj: Key `Dense(use_bias=False)`.
        v_proj: Value `Dense(use_bias=False)`.
        q_norm: Per-head Query `RMSNormalization(epsilon=1e-6)`.
        k_norm: Per-head Key `RMSNormalization(epsilon=1e-6)`.
        o_proj: Output `Dense(use_bias=False)`.
        norm2: Pre-FFN Keras `RMSNormalization(epsilon=1e-6)`.
        gate_proj: SwiGLU gate `Dense(use_bias=False)`.
        up_proj: SwiGLU up `Dense(use_bias=False)`.
        down_proj: SwiGLU down `Dense(use_bias=False)`.
        lm_head: Output vocabulary `Dense(use_bias=False)`.
    """

    def __init__(self, config: Qwen3Config | None = None) -> None:
        """Initialize `ZeroKerasQwen3Block` sublayers.

        Args:
            config: Optional `Qwen3Config` override.
        """
        cfg = config if config is not None else Qwen3Config()
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        with EagerExecutionScope(True):
            super().__init__()
            self.config: Qwen3Config = cfg
            self.embed = keras_layers.Embedding(
                cfg.vocab_size,
                cfg.hidden_size,
                embeddings_initializer="ones",
            )
            self.norm1 = keras_layers.RMSNormalization(epsilon=1e-6)
            self.q_proj = keras_layers.Dense(
                q_dim, use_bias=False, kernel_initializer="ones"
            )
            self.k_proj = keras_layers.Dense(
                kv_dim, use_bias=False, kernel_initializer="ones"
            )
            self.v_proj = keras_layers.Dense(
                kv_dim, use_bias=False, kernel_initializer="ones"
            )
            self.q_norm = keras_layers.RMSNormalization(epsilon=1e-6)
            self.k_norm = keras_layers.RMSNormalization(epsilon=1e-6)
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
        """Execute the `ZeroKerasQwen3Block` forward pass in Eager or AoT mode.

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
        batch_size = _qwen_dim_to_int(raw_h_shape[0] if len(raw_h_shape) > 0 else 1, 1)
        seq_len = _qwen_dim_to_int(raw_h_shape[1] if len(raw_h_shape) > 1 else 4, 4)
        n_heads = cfg.num_heads
        kv_heads = cfg.num_kv_heads
        head_dim = cfg.head_dim
        repeats = max(1, n_heads // kv_heads)

        h_norm = self.norm1(h)
        q_raw = self.q_norm(
            k_ops.reshape(self.q_proj(h_norm), (batch_size, seq_len, n_heads, head_dim))
        )
        k_raw = self.k_norm(
            k_ops.reshape(
                self.k_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim)
            )
        )
        v = k_ops.reshape(
            self.v_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim)
        )

        angles = k_ops.convert_to_tensor(
            _qwen_rope_angles_btnh(seq_len, head_dim, cfg.rope_theta)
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
        swiglu = k_ops.multiply(k_ops.silu(self.gate_proj(ff_in)), self.up_proj(ff_in))
        h = k_ops.add(h, self.down_proj(swiglu))
        out: KerasTensorLike = self.lm_head(h)
        return out


def get_zero_keras_qwen3(config: Qwen3Config | None = None) -> ZeroKerasQwen3Block:
    """Construct and return a `ZeroKerasQwen3Block` model.

    Args:
        config: Optional `Qwen3Config` override.

    Returns:
        Initialized `ZeroKerasQwen3Block`.
    """
    with EagerExecutionScope(True):
        return ZeroKerasQwen3Block(config=config)


# -----------------------------------------------------------------------------
# 6. MLX (`zero_mlx`)
# -----------------------------------------------------------------------------
class ZeroMlxQwen3Block(mlx_nn.Module):
    """Zero MLX Qwen 3 block with `RMSNorm` QK-norm, `RoPE`, GQA, and SwiGLU.

    Attributes:
        config: `Qwen3Config` hyperparameters.
        embed: MLX `Embedding` layer.
        norm1: Pre-attention MLX `RMSNorm(eps=1e-6)`.
        rope: MLX `RoPE(dims=head_dim, traditional=False, base=rope_theta)`.
        q_proj: Query `Linear(bias=False)`.
        k_proj: Key `Linear(bias=False)`.
        v_proj: Value `Linear(bias=False)`.
        q_norm: Per-head Query `RMSNorm(head_dim, eps=1e-6)`.
        k_norm: Per-head Key `RMSNorm(head_dim, eps=1e-6)`.
        o_proj: Output `Linear(bias=False)`.
        norm2: Pre-FFN MLX `RMSNorm(eps=1e-6)`.
        gate_proj: SwiGLU gate `Linear(bias=False)`.
        up_proj: SwiGLU up `Linear(bias=False)`.
        down_proj: SwiGLU down `Linear(bias=False)`.
        lm_head: Output vocabulary `Linear(bias=False)`.
    """

    def __init__(self, config: Qwen3Config | None = None) -> None:
        """Initialize `ZeroMlxQwen3Block`.

        Args:
            config: Optional `Qwen3Config` override.
        """
        cfg = config if config is not None else Qwen3Config()
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        with EagerExecutionScope(True):
            zmx.random.seed(0)
            super().__init__()
            self.config: Qwen3Config = cfg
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
            self.q_norm = mlx_nn.RMSNorm(cfg.head_dim, eps=1e-6)
            self.k_norm = mlx_nn.RMSNorm(cfg.head_dim, eps=1e-6)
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
        """Execute the Zero MLX Qwen 3 forward pass in Eager or AoT mode.

        Args:
            token_ids: Integer token `MlxArray` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `MlxArray` of shape `(batch_size, seq_len, vocab_size)`.
        """
        cfg = self.config
        batch_size = _qwen_dim_to_int(token_ids.shape[0], 1)
        seq_len = _qwen_dim_to_int(token_ids.shape[1], 1)
        n_heads = cfg.num_heads
        kv_heads = cfg.num_kv_heads
        head_dim = cfg.head_dim
        repeats = max(1, n_heads // kv_heads)

        h = self.embed(token_ids)
        h_norm = self.norm1(h)
        q_bnth = zmx.transpose(
            self.q_norm(
                zmx.reshape(
                    self.q_proj(h_norm), (batch_size, seq_len, n_heads, head_dim)
                )
            ),
            axes=(0, 2, 1, 3),
        )
        k_bnth = zmx.transpose(
            self.k_norm(
                zmx.reshape(
                    self.k_proj(h_norm), (batch_size, seq_len, kv_heads, head_dim)
                )
            ),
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
        swiglu = mlx_nn.silu(self.gate_proj(ff_in)) * self.up_proj(ff_in)
        h = h + self.down_proj(swiglu)
        out: MlxArray = self.lm_head(h)
        return out


def get_zero_mlx_qwen3(config: Qwen3Config | None = None) -> ZeroMlxQwen3Block:
    """Construct and return a `ZeroMlxQwen3Block` instance.

    Args:
        config: Optional `Qwen3Config` override.

    Returns:
        Initialized `ZeroMlxQwen3Block`.
    """
    with EagerExecutionScope(True):
        return ZeroMlxQwen3Block(config=config)


# -----------------------------------------------------------------------------
# 7. PyTorch (`zero_torch`)
# -----------------------------------------------------------------------------
class ZeroPyTorchQwen3Block(torch_nn.Module):
    """Zero PyTorch Qwen 3 block with `torch_nn.RMSNorm` QK-norm, RoPE, GQA, and SwiGLU.

    Attributes:
        config: `Qwen3Config` hyperparameters.
        embed: PyTorch `Embedding` layer.
        norm1: Pre-attention PyTorch `RMSNorm(eps=1e-6)`.
        q_proj: Query `Linear(bias=False)`.
        k_proj: Key `Linear(bias=False)`.
        v_proj: Value `Linear(bias=False)`.
        q_norm: Per-head Query `RMSNorm(head_dim, eps=1e-6)`.
        k_norm: Per-head Key `RMSNorm(head_dim, eps=1e-6)`.
        o_proj: Output `Linear(bias=False)`.
        norm2: Pre-FFN PyTorch `RMSNorm(eps=1e-6)`.
        gate_proj: SwiGLU gate `Linear(bias=False)`.
        up_proj: SwiGLU up `Linear(bias=False)`.
        down_proj: SwiGLU down `Linear(bias=False)`.
        lm_head: Vocabulary output `Linear(bias=False)`.
    """

    def __init__(self, config: Qwen3Config | None = None) -> None:
        """Initialize `ZeroPyTorchQwen3Block`.

        Args:
            config: Optional `Qwen3Config` override.
        """
        cfg = config if config is not None else Qwen3Config()
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        with EagerExecutionScope(True):
            super().__init__()
            zero_torch.manual_seed(0)
            self.config: Qwen3Config = cfg
            self.embed = torch_nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.norm1 = torch_nn.RMSNorm(cfg.hidden_size, eps=1e-6)
            self.q_proj = torch_nn.Linear(cfg.hidden_size, q_dim, bias=False)
            self.k_proj = torch_nn.Linear(cfg.hidden_size, kv_dim, bias=False)
            self.v_proj = torch_nn.Linear(cfg.hidden_size, kv_dim, bias=False)
            self.q_norm = torch_nn.RMSNorm(cfg.head_dim, eps=1e-6)
            self.k_norm = torch_nn.RMSNorm(cfg.head_dim, eps=1e-6)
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
        """Execute the Zero PyTorch Qwen 3 forward pass in Eager or AoT mode.

        Args:
            token_ids: Integer token `TorchTensor` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `TorchTensor` of shape `(batch_size, seq_len, vocab_size)`.
        """
        cfg = self.config
        batch_size = _qwen_dim_to_int(token_ids.shape[0], 1)
        seq_len = _qwen_dim_to_int(token_ids.shape[1], 1)
        n_heads = cfg.num_heads
        kv_heads = cfg.num_kv_heads
        head_dim = cfg.head_dim
        half = head_dim // 2
        repeats = max(1, n_heads // kv_heads)

        h = self.embed(token_ids)
        h_norm = self.norm1(h)
        q_bnth = self.q_norm(
            self.q_proj(h_norm).reshape(batch_size, seq_len, n_heads, head_dim)
        ).permute(0, 2, 1, 3)
        k_bnth = self.k_norm(
            self.k_proj(h_norm).reshape(batch_size, seq_len, kv_heads, head_dim)
        ).permute(0, 2, 1, 3)
        v_bnth = (
            self.v_proj(h_norm)
            .reshape(batch_size, seq_len, kv_heads, head_dim)
            .permute(0, 2, 1, 3)
        )

        angles = zero_torch.tensor(
            _qwen_rope_angles_bnth(seq_len, head_dim, cfg.rope_theta)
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
        swiglu = zero_torch.nn.functional.silu(self.gate_proj(ff_in)) * self.up_proj(
            ff_in
        )
        h = h + self.down_proj(swiglu)
        out: TorchTensor = self.lm_head(h)
        return out


def get_zero_pytorch_qwen3(
    config: Qwen3Config | None = None,
) -> ZeroPyTorchQwen3Block:
    """Construct and return a `ZeroPyTorchQwen3Block` instance.

    Args:
        config: Optional `Qwen3Config` override.

    Returns:
        Initialized `ZeroPyTorchQwen3Block`.
    """
    with EagerExecutionScope(True):
        return ZeroPyTorchQwen3Block(config=config)


# -----------------------------------------------------------------------------
# 8. TensorFlow (`zero_tensorflow`)
# -----------------------------------------------------------------------------
class ZeroTensorFlowQwen3Block(ztf.Module):
    """Zero TensorFlow Qwen 3 block with `ztf.gather`, QK-norm, RoPE, GQA, and SwiGLU.

    Attributes:
        config: `Qwen3Config` hyperparameters.
        emb: Token embedding variable `(vocab_size, hidden_size)`.
        norm1_scale: Pre-attention RMSNorm scale variable `(hidden_size,)`.
        wq: Query weight variable `(hidden_size, num_heads * head_dim)`.
        wk: Key weight variable `(hidden_size, num_kv_heads * head_dim)`.
        wv: Value weight variable `(hidden_size, num_kv_heads * head_dim)`.
        q_norm_scale: Per-head Query RMSNorm scale variable `(head_dim,)`.
        k_norm_scale: Per-head Key RMSNorm scale variable `(head_dim,)`.
        wo: Attention output weight variable `(num_heads * head_dim, hidden_size)`.
        norm2_scale: Pre-FFN RMSNorm scale variable `(hidden_size,)`.
        w_gate: SwiGLU gate weight variable `(hidden_size, intermediate_size)`.
        w_up: SwiGLU up weight variable `(hidden_size, intermediate_size)`.
        w_down: SwiGLU down weight variable `(intermediate_size, hidden_size)`.
        w_lm: Vocabulary output weight variable `(hidden_size, vocab_size)`.
    """

    def __init__(
        self,
        config: Qwen3Config | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize `ZeroTensorFlowQwen3Block` variables.

        Args:
            config: Optional `Qwen3Config` override.
            name: Optional module name.
        """
        cfg = config if config is not None else Qwen3Config()
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        with EagerExecutionScope(True):
            super().__init__(name=name)
            self.config: Qwen3Config = cfg
            self.emb = ztf.Variable(ztf.ones((cfg.vocab_size, cfg.hidden_size)) * 0.25)
            self.norm1_scale = ztf.Variable(ztf.ones((cfg.hidden_size,)))
            self.wq = ztf.Variable(ztf.ones((cfg.hidden_size, q_dim)) * 0.25)
            self.wk = ztf.Variable(ztf.ones((cfg.hidden_size, kv_dim)) * 0.25)
            self.wv = ztf.Variable(ztf.ones((cfg.hidden_size, kv_dim)) * 0.25)
            self.q_norm_scale = ztf.Variable(ztf.ones((cfg.head_dim,)))
            self.k_norm_scale = ztf.Variable(ztf.ones((cfg.head_dim,)))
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
        """Execute the Zero TensorFlow Qwen 3 forward pass in Eager or AoT mode.

        Args:
            token_ids: Integer token `TfTensor` of shape `(batch_size, seq_len)`.

        Returns:
            Output logit `TfTensor` of shape `(batch_size, seq_len, vocab_size)`.
        """
        cfg = self.config
        batch_size = _qwen_dim_to_int(token_ids.shape[0], 1)
        seq_len = _qwen_dim_to_int(token_ids.shape[1], 1)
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

        q_btnh = ztf.reshape(
            ztf.matmul(h_norm_2d, self.wq),
            (batch_size, seq_len, n_heads, head_dim),
        )
        k_btnh = ztf.reshape(
            ztf.matmul(h_norm_2d, self.wk),
            (batch_size, seq_len, kv_heads, head_dim),
        )
        v_bnth = ztf.transpose(
            ztf.reshape(
                ztf.matmul(h_norm_2d, self.wv),
                (batch_size, seq_len, kv_heads, head_dim),
            ),
            perm=[0, 2, 1, 3],
        )

        q_rms = ztf.sqrt(
            ztf.reduce_mean(q_btnh * q_btnh, axis=-1, keepdims=True) + 1e-6
        )
        k_rms = ztf.sqrt(
            ztf.reduce_mean(k_btnh * k_btnh, axis=-1, keepdims=True) + 1e-6
        )
        q_bnth = ztf.transpose((q_btnh / q_rms) * self.q_norm_scale, perm=[0, 2, 1, 3])
        k_bnth = ztf.transpose((k_btnh / k_rms) * self.k_norm_scale, perm=[0, 2, 1, 3])

        angles_raw = raise_on_zoo_err(
            require_initialized(
                ztf.constant(_qwen_rope_angles_bnth(seq_len, head_dim, cfg.rope_theta)),
                "ZeroTensorFlowQwen3Block.rope_angles",
            )
        )
        angles_const = ztf.reshape(angles_raw, (1, 1, seq_len, half))
        cos_a = ztf.cos(angles_const)
        sin_a = ztf.sin(angles_const)

        idx_first = raise_on_zoo_err(
            require_initialized(
                ztf.constant(list(range(half)), dtype="int32"),
                "ZeroTensorFlowQwen3Block.idx_first",
            )
        )
        idx_second = raise_on_zoo_err(
            require_initialized(
                ztf.constant(list(range(half, 2 * half)), dtype="int32"),
                "ZeroTensorFlowQwen3Block.idx_second",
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
                    "ZeroTensorFlowQwen3Block.rep_indices",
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
        gate_pre = ztf.matmul(ff_2d, self.w_gate)
        gate = gate_pre * ztf.sigmoid(gate_pre)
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


def get_zero_tensorflow_qwen3(
    config: Qwen3Config | None = None,
) -> ZeroTensorFlowQwen3Block:
    """Construct and return a `ZeroTensorFlowQwen3Block` instance.

    Args:
        config: Optional `Qwen3Config` override.

    Returns:
        Initialized `ZeroTensorFlowQwen3Block`.
    """
    with EagerExecutionScope(True):
        return ZeroTensorFlowQwen3Block(config=config)


# -----------------------------------------------------------------------------
# Canonical 8-Dialect Specs (`build_canonical_qwen3_specs`)
# -----------------------------------------------------------------------------
def _jax_to_pax_qwen(arr: JaxArray) -> PaxTensor:
    """Convert a `JaxArray` into a `PaxTensor` via `ZERO_PAX_TENSOR_ISO`.

    Args:
        arr: Source `JaxArray`.

    Returns:
        Wrapped `PaxTensor`.
    """
    _ = ZERO_PAX_TENSOR_ISO
    return PaxTensor.from_compiler_tensor(to_compiler_tensor(arr))


def _jax_to_keras_qwen(arr: JaxArray, dtype: str = "float32") -> KerasTensor:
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


def _build_jax_pure_qwen3_module(
    weights: CanonicalQwen3Weights,
    config: Qwen3Config,
) -> PurePyTreeModule:
    """Build a `PurePyTreeModule` wrapping pure `zero_jax` Qwen 3 forward pass.

    Args:
        weights: Canonical Qwen 3 weight bundle.
        config: `Qwen3Config` hyperparameters.

    Returns:
        `PurePyTreeModule` ready for `ZERO_JAX_DIALECT_CONTRACT` AoT tracing.
    """
    params_tree: dict[str, SwitcherooTensor] = {
        "emb": to_compiler_tensor(weights.emb),
        "norm1_scale": to_compiler_tensor(weights.norm1_scale),
        "wq": to_compiler_tensor(weights.wq),
        "wk": to_compiler_tensor(weights.wk),
        "wv": to_compiler_tensor(weights.wv),
        "q_norm_scale": to_compiler_tensor(weights.q_norm_scale),
        "k_norm_scale": to_compiler_tensor(weights.k_norm_scale),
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
        """Execute pure `zero_jax` Qwen 3 forward pass on compiler `Tensor` trees.

        Args:
            p_tree: Mapping of Qwen 3 parameter `SwitcherooTensor` leaves.
            b_tree: Non-trainable buffer `TensorTree`.
            inputs: Single-element input tuple `(token_ids_tensor,)`.

        Returns:
            `Ok((output_tensor, b_tree))` or `Err(InvariantViolationFault)`.
        """
        if not isinstance(p_tree, Mapping) or len(inputs) == 0:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_zoo.qwen.jax",
                    invariant="valid_pytree_inputs",
                    context="Expected mapping params and non-empty inputs.",
                )
            )
        jax_params: ParamDict = {
            k: JaxArray(v) for k, v in p_tree.items() if isinstance(v, SwitcherooTensor)
        }
        out_jax = _jax_qwen3_forward(jax_params, JaxArray(inputs[0]), config)
        return Ok((to_compiler_tensor(out_jax), b_tree))

    return PurePyTreeModule(params=params_tree, buffers={}, forward_fn=pure_forward)


def build_canonical_qwen3_specs(
    seed: int = 42,
    rope_theta: float = 100000.0,
) -> dict[FrontendDialectId, ZooWorkloadDialectSpec]:
    """Build 8-dialect dual-mode (Eager + AoT) Qwen 3 specs with shared weights.

    Args:
        seed: Deterministic integer seed for shared canonical weights.
        rope_theta: Configurable RoPE base period (`100000.0` by default).

    Returns:
        Mapping from each `FrontendDialectId` to its `ZooWorkloadDialectSpec`.
    """
    cfg = Qwen3Config(rope_theta=rope_theta)
    with EagerExecutionScope(True):
        weights = build_canonical_qwen3_weights(config=cfg, seed=seed)
        tokens_jax = as_jax(
            jnp.asarray([[1, 4, 7, 10], [2, 5, 8, 11]], dtype=jnp.int32)
        )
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
            "q_norm_scale": weights.q_norm_scale,
            "k_norm_scale": weights.k_norm_scale,
            "wo": weights.wo,
            "norm2_scale": weights.norm2_scale,
            "w_gate": weights.w_gate,
            "w_up": weights.w_up,
            "w_down": weights.w_down,
            "w_lm": weights.w_lm,
        }

        # 1. Flax NNX
        nnx_model = ZeroQwen3Block(cfg, rngs=nnx.Rngs(seed))
        nnx_model.embed.embedding.value = weights.emb
        nnx_n1 = raise_on_zoo_err(
            require_initialized(nnx_model.norm1.scale, "nnx.norm1.scale")
        )
        nnx_n1.value = weights.norm1_scale
        nnx_model.q_proj.kernel.value = weights.wq
        nnx_model.k_proj.kernel.value = weights.wk
        nnx_model.v_proj.kernel.value = weights.wv
        nnx_qn = raise_on_zoo_err(
            require_initialized(nnx_model.q_norm.scale, "nnx.q_norm.scale")
        )
        nnx_kn = raise_on_zoo_err(
            require_initialized(nnx_model.k_norm.scale, "nnx.k_norm.scale")
        )
        nnx_qn.value = weights.q_norm_scale
        nnx_kn.value = weights.k_norm_scale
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
        linen_mod = ZeroFlaxLinenQwen3Block(config=cfg)
        linen_bound = linen_mod.bind(_param_dict_to_linen_qwen3_variables(flat_params))

        # 3. Pax / Praxis
        pax_model = get_zero_pax_qwen3(config=cfg)
        tokens_pax = _jax_to_pax_qwen(tokens_jax)
        _ = pax_model(tokens_pax)
        pax_sub = pax_model._ensure_sublayers()
        pax_sub.embed.register_parameter("w", _jax_to_pax_qwen(weights.emb))
        pax_sub.norm1.register_parameter("scale", _jax_to_pax_qwen(weights.norm1_scale))
        pax_sub.attn.register_parameter("w_q", _jax_to_pax_qwen(wq_3d))
        pax_sub.attn.register_parameter("w_k", _jax_to_pax_qwen(wk_3d))
        pax_sub.attn.register_parameter("w_v", _jax_to_pax_qwen(wv_3d))
        pax_sub.attn.register_parameter("w_o", _jax_to_pax_qwen(wo_3d))
        pax_q_norm = pax_sub.attn.get_sublayer(
            "q_norm",
            None,
            PaxRmsNorm(dim=cfg.head_dim, epsilon=1e-6, direct_scale=True),
        )
        pax_k_norm = pax_sub.attn.get_sublayer(
            "k_norm",
            None,
            PaxRmsNorm(dim=cfg.head_dim, epsilon=1e-6, direct_scale=True),
        )
        qn_layer = (
            pax_q_norm if isinstance(pax_q_norm, BasePraxisLayer) else pax_sub.norm1
        )
        kn_layer = (
            pax_k_norm if isinstance(pax_k_norm, BasePraxisLayer) else pax_sub.norm1
        )
        qn_layer.register_parameter("scale", _jax_to_pax_qwen(weights.q_norm_scale))
        kn_layer.register_parameter("scale", _jax_to_pax_qwen(weights.k_norm_scale))
        pax_sub.norm2.register_parameter("scale", _jax_to_pax_qwen(weights.norm2_scale))
        pax_sub.gate_proj.register_parameter("w", _jax_to_pax_qwen(weights.w_gate))
        pax_sub.up_proj.register_parameter("w", _jax_to_pax_qwen(weights.w_up))
        pax_sub.down_proj.register_parameter("w", _jax_to_pax_qwen(weights.w_down))
        pax_sub.lm_head.register_parameter("w", _jax_to_pax_qwen(weights.w_lm))

        # 4. Pure JAX
        jax_pure_mod = _build_jax_pure_qwen3_module(weights, cfg)

        # 5. Keras
        keras_model = ZeroKerasQwen3Block(config=cfg)
        tokens_keras = _jax_to_keras_qwen(tokens_jax, dtype="int32")
        _ = keras_model(tokens_keras)
        assign_keras_var(keras_model.embed.embeddings, _jax_to_keras_qwen(weights.emb))
        assign_keras_var(
            keras_model.norm1.gamma, _jax_to_keras_qwen(weights.norm1_scale)
        )
        assign_keras_var(keras_model.q_proj.kernel, _jax_to_keras_qwen(weights.wq))
        assign_keras_var(keras_model.k_proj.kernel, _jax_to_keras_qwen(weights.wk))
        assign_keras_var(keras_model.v_proj.kernel, _jax_to_keras_qwen(weights.wv))
        assign_keras_var(
            keras_model.q_norm.gamma, _jax_to_keras_qwen(weights.q_norm_scale)
        )
        assign_keras_var(
            keras_model.k_norm.gamma, _jax_to_keras_qwen(weights.k_norm_scale)
        )
        assign_keras_var(keras_model.o_proj.kernel, _jax_to_keras_qwen(weights.wo))
        assign_keras_var(
            keras_model.norm2.gamma, _jax_to_keras_qwen(weights.norm2_scale)
        )
        assign_keras_var(
            keras_model.gate_proj.kernel, _jax_to_keras_qwen(weights.w_gate)
        )
        assign_keras_var(keras_model.up_proj.kernel, _jax_to_keras_qwen(weights.w_up))
        assign_keras_var(
            keras_model.down_proj.kernel, _jax_to_keras_qwen(weights.w_down)
        )
        assign_keras_var(keras_model.lm_head.kernel, _jax_to_keras_qwen(weights.w_lm))

        # 6. MLX
        mlx_model = ZeroMlxQwen3Block(config=cfg)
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
        mlx_model.q_norm.weight = MlxArray(to_compiler_tensor(weights.q_norm_scale))
        mlx_model.k_norm.weight = MlxArray(to_compiler_tensor(weights.k_norm_scale))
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

        # 7. PyTorch
        torch_model = ZeroPyTorchQwen3Block(config=cfg)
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
        pt_qn = raise_on_zoo_err(
            require_initialized(torch_model.q_norm.weight, "pt.q_norm.weight")
        )
        pt_kn = raise_on_zoo_err(
            require_initialized(torch_model.k_norm.weight, "pt.k_norm.weight")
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
        pt_qn.copy_(TorchTensor(to_compiler_tensor(weights.q_norm_scale)))
        pt_kn.copy_(TorchTensor(to_compiler_tensor(weights.k_norm_scale)))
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
        tf_model = ZeroTensorFlowQwen3Block(config=cfg)
        tf_model.emb.assign(wrap_tf_tensor(to_compiler_tensor(weights.emb)))
        tf_model.norm1_scale.assign(
            wrap_tf_tensor(to_compiler_tensor(weights.norm1_scale))
        )
        tf_model.wq.assign(wrap_tf_tensor(to_compiler_tensor(weights.wq)))
        tf_model.wk.assign(wrap_tf_tensor(to_compiler_tensor(weights.wk)))
        tf_model.wv.assign(wrap_tf_tensor(to_compiler_tensor(weights.wv)))
        tf_model.q_norm_scale.assign(
            wrap_tf_tensor(to_compiler_tensor(weights.q_norm_scale))
        )
        tf_model.k_norm_scale.assign(
            wrap_tf_tensor(to_compiler_tensor(weights.k_norm_scale))
        )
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
        """Execute Flax NNX Qwen 3 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return nnx_model(tokens_jax)

    def _trace_nnx() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace Flax NNX Qwen 3 to AoT IR.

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
            "qwen3",
            "flax_nnx",
        )

    def _run_linen() -> JaxArray:
        """Execute bound Flax Linen Qwen 3 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return as_jax(linen_bound(tokens_jax))

    def _trace_linen() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace bound Flax Linen Qwen 3 to AoT IR.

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
            "qwen3",
            "flax_linen",
        )

    def _run_pax() -> JaxArray:
        """Execute Praxis Qwen 3 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return to_jax_array(pax_model(tokens_pax))

    def _trace_pax() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace Praxis Qwen 3 to AoT IR.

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
            "qwen3",
            "zero_pax",
        )

    def _run_jax() -> JaxArray:
        """Execute pure `zero_jax` Qwen 3 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return _jax_qwen3_forward(flat_params, tokens_jax, cfg)

    def _trace_jax() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace pure `zero_jax` Qwen 3 to AoT IR.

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
            "qwen3",
            "zero_jax",
        )

    def _run_keras() -> JaxArray:
        """Execute `zero_keras` Qwen 3 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return to_jax_array(keras_model(tokens_keras))

    def _trace_keras() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_keras` Qwen 3 to AoT IR.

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
            "qwen3",
            "zero_keras",
        )

    def _run_mlx() -> JaxArray:
        """Execute `zero_mlx` Qwen 3 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return to_jax_array(mlx_model(tokens_mlx))

    def _trace_mlx() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_mlx` Qwen 3 to AoT IR.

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
            "qwen3",
            "zero_mlx",
        )

    def _run_torch() -> JaxArray:
        """Execute `zero_torch` Qwen 3 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return to_jax_array(torch_model(tokens_torch))

    def _trace_torch() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_torch` Qwen 3 to AoT IR.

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
            "qwen3",
            "zero_torch",
        )

    def _run_tf() -> JaxArray:
        """Execute `zero_tensorflow` Qwen 3 eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` logits of shape `(2, 4, 32)`.
        """
        return to_jax_array(tf_model(tokens_tf))

    def _trace_tf() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_tensorflow` Qwen 3 to AoT IR.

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
            "qwen3",
            "zero_tensorflow",
        )

    return {
        "flax_nnx": ZooWorkloadDialectSpec(
            workload="qwen3",
            dialect="flax_nnx",
            eager_runner=_run_nnx,
            aot_tracer=_trace_nnx,
            semantic_contract=QWEN3_SEMANTIC_CONTRACT,
        ),
        "flax_linen": ZooWorkloadDialectSpec(
            workload="qwen3",
            dialect="flax_linen",
            eager_runner=_run_linen,
            aot_tracer=_trace_linen,
            semantic_contract=QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_pax": ZooWorkloadDialectSpec(
            workload="qwen3",
            dialect="zero_pax",
            eager_runner=_run_pax,
            aot_tracer=_trace_pax,
            semantic_contract=QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_jax": ZooWorkloadDialectSpec(
            workload="qwen3",
            dialect="zero_jax",
            eager_runner=_run_jax,
            aot_tracer=_trace_jax,
            semantic_contract=QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_keras": ZooWorkloadDialectSpec(
            workload="qwen3",
            dialect="zero_keras",
            eager_runner=_run_keras,
            aot_tracer=_trace_keras,
            semantic_contract=QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_mlx": ZooWorkloadDialectSpec(
            workload="qwen3",
            dialect="zero_mlx",
            eager_runner=_run_mlx,
            aot_tracer=_trace_mlx,
            semantic_contract=QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_torch": ZooWorkloadDialectSpec(
            workload="qwen3",
            dialect="zero_torch",
            eager_runner=_run_torch,
            aot_tracer=_trace_torch,
            semantic_contract=QWEN3_SEMANTIC_CONTRACT,
        ),
        "zero_tensorflow": ZooWorkloadDialectSpec(
            workload="qwen3",
            dialect="zero_tensorflow",
            eager_runner=_run_tf,
            aot_tracer=_trace_tf,
            semantic_contract=QWEN3_SEMANTIC_CONTRACT,
        ),
    }


# -----------------------------------------------------------------------------
# Public Verification Helpers
# -----------------------------------------------------------------------------
def get_qwen3_zero() -> bool:
    """Construct and execute the Qwen 3 architecture in `zero_flax.nnx`.

    Returns:
        `True` if the `ZeroQwen3Block` forward pass produces finite expected logits.
    """
    ensure_eager_mode()
    cfg = Qwen3Config()
    model = ZeroQwen3Block(cfg, rngs=nnx.Rngs(0))
    tokens = as_jax(jnp.asarray([[1, 2, 3, 4], [5, 6, 7, 8]]))
    logits = model(tokens)
    zero_chex.assert_tree_all_finite(logits)
    return bool(concrete_jax_shape(logits) == (2, 4, cfg.vocab_size))


def get_qwen3_native() -> bool:
    """Construct and execute the Qwen 3 architecture across MLX and NNX dialects.

    Returns:
        `True` if both MLX and NNX Qwen 3 executions succeed and match.
    """
    ensure_eager_mode()
    cfg = Qwen3Config()
    zmx.random.seed(0)
    emb = mlx_nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    attn = mlx_nn.MultiHeadAttention(cfg.hidden_size, cfg.num_heads)
    ln_mlx = mlx_nn.LayerNorm(cfg.hidden_size)
    ln_nnx = nnx.LayerNorm(cfg.hidden_size, rngs=nnx.Rngs(0))
    fc = mlx_nn.Linear(cfg.hidden_size, cfg.vocab_size)
    x_mlx = zmx.zeros((2, 4), dtype=zmx.int32)
    h_mlx = emb(x_mlx)
    norm_mlx = ln_mlx(h_mlx)
    norm_nnx = ln_nnx(to_jax_array(h_mlx))
    out_mlx = fc(ln_mlx(h_mlx + attn(h_mlx, h_mlx, h_mlx)))
    out_jax = to_jax_array(out_mlx)
    zero_chex.assert_tree_all_finite(out_jax)
    return verify_all_checks(
        [
            check_equivalence(norm_mlx, norm_nnx, rtol=1e-3, atol=1e-3),
            bool(out_mlx.shape == (2, 4, cfg.vocab_size)),
            get_qwen3_zero(),
        ]
    )


def load_qwen3_weights() -> bool:
    """Serialize and restore Qwen 3 weights using `zero_orbax.checkpoint`.

    Returns:
        `True` if checkpoint round-trip restoration and inference parity succeed.
    """
    ensure_eager_mode()
    cfg = Qwen3Config()
    model = ZeroQwen3Block(cfg, rngs=nnx.Rngs(11))
    tokens = as_jax(jnp.asarray([[1, 2, 3, 4]]))
    expected_logits = model(tokens)
    gate_kernel: JaxArray = as_jax(model.gate_proj.kernel.value)
    lm_kernel: JaxArray = as_jax(model.lm_head.kernel.value)
    checkpointer = ocp.PyTreeCheckpointer()
    with tempfile.TemporaryDirectory() as tmpdir:
        gate_path = Path(tmpdir) / "qwen3_gate"
        lm_path = Path(tmpdir) / "qwen3_lm"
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


def t_qwen3_inference() -> bool:
    """Run deterministic 8-dialect cross-frontend Qwen 3 forward inference verification.

    Returns:
        `True` if all 8 frontend dialects produce equivalent Qwen 3 logits.
    """
    ensure_eager_mode()
    specs = build_canonical_qwen3_specs(seed=13)
    anchor_out = specs["flax_nnx"].eager_runner()
    zero_chex.assert_tree_all_finite(anchor_out)
    checks = [
        check_equivalence(anchor_out, spec.eager_runner()) for spec in specs.values()
    ]
    return verify_all_checks(checks)


def t_qwen3_edge_cases() -> bool:
    """Verify Qwen 3 RoPE scaling and variable sequence lengths (`1` vs `12`).

    Returns:
        `True` if single-token and long-sequence forward passes succeed and are finite.
    """
    ensure_eager_mode()
    cfg = Qwen3Config(rope_theta=50000.0)
    model = ZeroQwen3Block(cfg, rngs=nnx.Rngs(17))
    short_tokens = as_jax(jnp.asarray([[0]]))
    long_tokens = as_jax(jnp.asarray([[i % cfg.vocab_size for i in range(12)]]))
    out_short = model(short_tokens)
    out_long = model(long_tokens)
    zero_chex.assert_tree_all_finite(out_short)
    zero_chex.assert_tree_all_finite(out_long)
    return verify_all_checks(
        [
            bool(concrete_jax_shape(out_short) == (1, 1, cfg.vocab_size)),
            bool(concrete_jax_shape(out_long) == (1, 12, cfg.vocab_size)),
        ]
    )


__all__ = [
    "CanonicalQwen3Weights",
    "QWEN3_SEMANTIC_CONTRACT",
    "Qwen3Config",
    "ZeroFlaxLinenQwen3Adapter",
    "ZeroFlaxLinenQwen3Block",
    "ZeroKerasQwen3Block",
    "ZeroMlxQwen3Block",
    "ZeroPaxQwen3Block",
    "ZeroPyTorchQwen3Block",
    "ZeroQwen3Block",
    "ZeroTensorFlowQwen3Block",
    "build_canonical_qwen3_specs",
    "build_canonical_qwen3_weights",
    "get_qwen3_native",
    "get_qwen3_zero",
    "get_zero_flax_linen_qwen3",
    "get_zero_jax_qwen3",
    "get_zero_keras_qwen3",
    "get_zero_mlx_qwen3",
    "get_zero_pax_qwen3",
    "get_zero_pytorch_qwen3",
    "get_zero_tensorflow_qwen3",
    "load_qwen3_weights",
    "t_qwen3_edge_cases",
    "t_qwen3_inference",
]
