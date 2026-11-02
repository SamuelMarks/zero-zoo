"""Golden Seed deterministic multi-step execution test utilities."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import zero_jax
import zero_jax.numpy as jnp
import zero_optax
import zero_torch
from ml_switcheroo_compiler.core.config import config as compiler_config
from zero_jax import random
from zero_torch import nn as torch_nn

from ._types import (
    GoldenSeedReport,
    JaxArray,
    JaxPyTree,
    as_jax,
    as_restored_jax,
    ensure_eager_mode,
    scalar_float,
    to_jax_array,
)
from .data_gen import generate_random_tensor

TModel = TypeVar("TModel")


def _extract_initial_weights(model: TModel, seed: int) -> JaxArray:
    """Derive a deterministic 2-element initial weight vector from `model` and `seed`.

    Args:
        model: Instantiated model object or `(init_fn, forward_fn)` tuple.
        seed: Random seed for input probing.

    Returns:
        1-D `JaxArray` of shape `(2,)` seeded by the model's forward probe.
    """
    probe = generate_random_tensor((4, 2), seed=seed)
    base_val = float((seed % 5) + 1)
    if isinstance(model, torch_nn.Module):
        probe_rows = [[scalar_float(probe[r, c]) for c in range(2)] for r in range(4)]
        x_torch = zero_torch.tensor(probe_rows)
        out_torch = model(x_torch)
        arr = to_jax_array(out_torch).reshape((-1,))
        return as_jax(
            jnp.asarray(
                [
                    base_val + abs(scalar_float(arr[0])),
                    base_val * 0.5 + abs(scalar_float(arr[1])),
                ]
            )
        )
    if isinstance(model, tuple) and len(model) == 2 and callable(model[0]):
        init_fn, fwd_fn = model
        key = as_jax(random.PRNGKey(seed))
        params = init_fn(key)
        out_jax: JaxArray = fwd_fn(params, probe)
        arr = out_jax.reshape((-1,))
        return as_jax(
            jnp.asarray(
                [
                    base_val + abs(scalar_float(arr[0])),
                    base_val * 0.5 + abs(scalar_float(arr[1])),
                ]
            )
        )
    return as_jax(
        jnp.asarray(
            [
                base_val + abs(scalar_float(probe[0, 0])),
                base_val * 0.5 + abs(scalar_float(probe[0, 1])),
            ]
        )
    )


def run_golden_seed_test(
    model_fn: Callable[[], TModel],
    steps: int = 10,
    seed: int = 42,
) -> GoldenSeedReport:
    """Execute a model builder and run a deterministic optimization trajectory.

    Args:
        model_fn: Zero-argument callable constructing a model architecture.
        steps: Number of optimization iterations to execute.
        seed: Random seed for parameter initialization.

    Returns:
        `GoldenSeedReport` containing `"loss"` (1-D `JaxArray` of length `steps`)
        and `"weights"` (updated parameter `JaxArray`).

    Raises:
        ValueError: If `steps` is less than or equal to 0.
    """
    ensure_eager_mode()
    if steps <= 0:
        raise ValueError("steps must be positive.")

    compiler_config.seed = seed
    zero_torch.manual_seed(seed)
    model = model_fn()
    optimizer = zero_optax.sgd(learning_rate=0.05)
    weights: JaxArray = _extract_initial_weights(model, seed=seed)
    opt_state = optimizer.init(weights)

    def step_loss(*args: JaxPyTree, **kwargs: JaxPyTree) -> JaxPyTree:
        """Compute quadratic objective loss for the first positional parameter array.

        Args:
            *args: Positional PyTree arguments where `args[0]` is the weight vector.
            **kwargs: Unused keyword PyTree arguments.

        Returns:
            Scalar mean squared loss `JaxArray`.
        """
        _ = kwargs
        w = as_jax(args[0])
        return (w * w).mean()

    grad_fn = zero_jax.value_and_grad(step_loss)
    losses: list[float] = []
    for _ in range(steps):
        loss_val_raw, grads_raw = grad_fn(weights)
        losses.append(scalar_float(as_jax(loss_val_raw)))
        grads = as_jax(grads_raw)
        updates, opt_state = optimizer.update(grads, opt_state, weights)
        weights = weights + as_restored_jax(updates)

    loss_array: JaxArray = as_jax(jnp.asarray(losses))
    return {"loss": loss_array, "weights": weights}
