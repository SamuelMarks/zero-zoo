"""Matrix testing harness and equivalence checking utilities."""

from __future__ import annotations

import zero_jax
import zero_jax.numpy as jnp

from ._types import (
    JaxArray,
    KerasTensorLike,
    NestedFloatSequence,
    ZooTensor,
    as_jax,
    ensure_eager_mode,
    to_jax_array,
)
from .data_gen import generate_random_tensor


def check_equivalence(
    output_a: ZooTensor | KerasTensorLike | NestedFloatSequence,
    output_b: ZooTensor | KerasTensorLike | NestedFloatSequence,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> bool:
    """Check numerical equivalence between two tensors from any ecosystem backend.

    Handles `NaN`, `+Inf`, and `-Inf` propagation parity as well as shape mismatches.

    Args:
        output_a: First tensor or sequence to compare.
        output_b: Second tensor or sequence to compare.
        rtol: Relative tolerance for floating-point comparison.
        atol: Absolute tolerance for floating-point comparison.

    Returns:
        `True` if tensors have identical shapes, matching `NaN`/`+Inf`/`-Inf`
        positions, and numerically close finite elements; `False` otherwise.
    """
    ensure_eager_mode()
    arr_a = to_jax_array(output_a)
    arr_b = to_jax_array(output_b)

    if arr_a.shape != arr_b.shape:
        return False

    nan_a = jnp.isnan(arr_a)
    nan_b = jnp.isnan(arr_b)
    if not bool(jnp.array_equal(nan_a, nan_b)):
        return False

    pos_inf_a = jnp.logical_and(jnp.isinf(arr_a), arr_a > 0)
    pos_inf_b = jnp.logical_and(jnp.isinf(arr_b), arr_b > 0)
    if not bool(jnp.array_equal(pos_inf_a, pos_inf_b)):
        return False

    neg_inf_a = jnp.logical_and(jnp.isinf(arr_a), arr_a < 0)
    neg_inf_b = jnp.logical_and(jnp.isinf(arr_b), arr_b < 0)
    if not bool(jnp.array_equal(neg_inf_a, neg_inf_b)):
        return False

    inf_a = jnp.isinf(arr_a)
    invalid_mask = jnp.logical_or(nan_a, inf_a)
    if bool(jnp.all(invalid_mask)):
        return True

    clean_a = jnp.where(invalid_mask, jnp.zeros_like(arr_a), arr_a)
    clean_b = jnp.where(invalid_mask, jnp.zeros_like(arr_b), arr_b)
    return bool(jnp.allclose(clean_a, clean_b, rtol=rtol, atol=atol))


def simulate_stateful_run(seed: int = 42, steps: int = 3) -> JaxArray:
    """Simulate a multi-step stateful model run to verify random state isolation.

    Maintains an isolated running mean and transition matrix updated across
    `steps` iterations from seed-derived inputs.

    Args:
        seed: Random seed for the isolated PRNG key.
        steps: Number of stateful update steps to simulate.

    Returns:
        A deterministically updated `(5, 5)` `JaxArray` state matrix.
    """
    ensure_eager_mode()
    state: JaxArray = generate_random_tensor((5, 5), seed=seed)
    running_mean: JaxArray = as_jax(jnp.zeros((5,)))
    momentum = 0.9
    for step_idx in range(steps):
        step_input = generate_random_tensor((5, 5), seed=seed + step_idx + 1)
        projected: JaxArray = state.dot(step_input)
        batch_mean: JaxArray = projected.mean(axis=0)
        running_mean = running_mean * momentum + batch_mean * (1.0 - momentum)
        normed: JaxArray = projected - running_mean
        state = as_jax(zero_jax.nn.relu(normed)) * 0.5 + state * 0.5
    return state
