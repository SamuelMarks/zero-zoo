"""Matrix testing harness and equivalence checking utilities."""

from __future__ import annotations

import zero_jax
import zero_jax.numpy as jnp
from ml_switcheroo_ir.typeclasses import Result, fold_result

from ._algebra import (
    EquivalenceVerdict,
    ZeroZooDomainError,
    check_jax_arrays_equivalent_result,
    validate_random_seed,
)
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


def check_equivalence_result(
    output_a: ZooTensor | KerasTensorLike | NestedFloatSequence,
    output_b: ZooTensor | KerasTensorLike | NestedFloatSequence,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Result[ZeroZooDomainError, EquivalenceVerdict]:
    """Evaluate numerical equivalence between two ecosystem tensors as a total `Result`.

    Args:
        output_a: First tensor or sequence to compare.
        output_b: Second tensor or sequence to compare.
        rtol: Relative tolerance for floating-point comparison.
        atol: Absolute tolerance for floating-point comparison.

    Returns:
        `Ok(EquivalenceVerdict)` when shapes, non-finite masks, and finite values
        match; otherwise `Err(ZeroZooDomainError)`.
    """
    ensure_eager_mode()
    arr_a = to_jax_array(output_a)
    arr_b = to_jax_array(output_b)
    return check_jax_arrays_equivalent_result(arr_a, arr_b, rtol=rtol, atol=atol)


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
    return fold_result(
        check_equivalence_result(output_a, output_b, rtol=rtol, atol=atol),
        on_err=lambda _err: False,
        on_ok=lambda verdict: verdict.matched,
    )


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
    checked_seed = int(validate_random_seed(seed))
    state: JaxArray = generate_random_tensor((5, 5), seed=checked_seed)
    running_mean: JaxArray = as_jax(jnp.zeros((5,)))
    momentum = 0.9
    for step_idx in range(steps):
        step_input = generate_random_tensor((5, 5), seed=checked_seed + step_idx + 1)
        projected: JaxArray = state.dot(step_input)
        batch_mean: JaxArray = projected.mean(axis=0)
        running_mean = running_mean * momentum + batch_mean * (1.0 - momentum)
        normed: JaxArray = projected - running_mean
        state = as_jax(zero_jax.nn.relu(normed)) * 0.5 + state * 0.5
    return state
