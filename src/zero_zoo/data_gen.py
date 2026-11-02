"""Data generation utilities utilizing the compiler and Zero JAX backends."""

from __future__ import annotations

import math

import zero_jax.numpy as jnp
import zero_keras
import zero_mlx as zmx
import zero_tensorflow as ztf
import zero_torch
from zero_flax import nnx
from zero_jax import random
from zero_pax.types import Tensor as PaxTensor

from ._types import (
    VALID_BACKENDS,
    JaxArray,
    as_jax,
    ensure_eager_mode,
    scalar_float,
    to_jax_array,
)


def _generate_splitmix_values(total_elements: int, seed: int) -> list[float]:
    """Generate deterministic uniform-like float values in `[0.0, 1.0)` via SplitMix.

    Args:
        total_elements: Number of floating-point elements to generate.
        seed: Integer random seed.

    Returns:
        List of `total_elements` deterministic `float` values in `[0.0, 1.0)`.
    """
    state = (seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    vals: list[float] = []
    for _ in range(total_elements):
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
        vals.append((z & 0x7FFFFFFF) / 2147483648.0)
    return vals


def _route_through_backend(
    base_arr: JaxArray,
    flat_vals: list[float],
    shape: tuple[int, ...],
    backend: str,
) -> JaxArray:
    """Materialize tensor values through the specified `zero-*` backend and normalize.

    Args:
        base_arr: Reshape-ready `JaxArray` of shape `shape`.
        flat_vals: Flattened list of generated float values.
        shape: Target tensor shape.
        backend: Selected backend name from `VALID_BACKENDS`.

    Returns:
        Normalized `JaxArray` after routing through `backend`.
    """
    if backend == "zero_jax":
        return base_arr
    if backend == "zero_flax":
        _ = nnx.Rngs(0)
        return as_jax(base_arr + 0.0)
    if backend == "zero_torch":
        t_torch = zero_torch.tensor(flat_vals).reshape(shape)
        return to_jax_array(t_torch)
    if backend == "zero_keras":
        t_keras = zero_keras.ops.reshape(
            zero_keras.ops.convert_to_tensor(flat_vals),
            shape,
        )
        return to_jax_array(t_keras)
    if backend == "zero_tensorflow":
        t_tf_raw = ztf.constant(flat_vals)
        assert t_tf_raw is not None
        t_tf = ztf.reshape(t_tf_raw, shape)
        return to_jax_array(t_tf)
    if backend == "zero_mlx":
        t_mlx = zmx.array(flat_vals).reshape(shape)
        return to_jax_array(t_mlx)
    if backend == "zero_pax":
        t_pax = PaxTensor(flat_vals, shape)
        return to_jax_array(t_pax)
    return as_jax(jnp.reshape(jnp.asarray(flat_vals), shape))


def generate_random_tensor(
    shape: tuple[int, ...],
    seed: int = 42,
    backend: str = "zero_jax",
) -> JaxArray:
    """Generate a deterministic random tensor using the specified `zero-*` backend.

    Args:
        shape: Shape of the tensor to generate.
        seed: Random seed for reproducibility.
        backend: Target `zero-*` or `"pure_python"` backend name.

    Returns:
        Generated random tensor as a `JaxArray`.

    Raises:
        ValueError: If `backend` is unsupported, if any dimension in `shape` is
            negative, or if `len(shape)` exceeds 10.
    """
    ensure_eager_mode()
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported backend: {backend}. Must be one of {VALID_BACKENDS}"
        )

    if any(dim < 0 for dim in shape):
        raise ValueError("Shape dimensions must be non-negative.")

    if len(shape) > 10:
        raise ValueError("Dimensionality exceeds safety limit of 10.")

    key = as_jax(random.PRNGKey(seed))
    key_seed = int(scalar_float(key[1]))

    if len(shape) == 0:
        scalar_val = _generate_splitmix_values(1, key_seed)[0]
        return as_jax(jnp.asarray(scalar_val))

    if any(dim == 0 for dim in shape):
        return as_jax(jnp.zeros(shape))

    total_elements = math.prod(shape)
    flat_vals = _generate_splitmix_values(total_elements, key_seed)
    base_arr = as_jax(jnp.reshape(jnp.asarray(flat_vals), shape))
    return _route_through_backend(base_arr, flat_vals, shape, backend)
