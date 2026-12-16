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

from ._algebra import (
    BackendName,
    raise_on_zoo_err,
    raise_on_zoo_validation,
    require_initialized,
    validate_data_gen_request,
)
from ._types import (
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
    backend: BackendName,
) -> JaxArray:
    """Materialize tensor values through the specified `zero-*` backend and normalize.

    Args:
        base_arr: Reshape-ready `JaxArray` of shape `shape`.
        flat_vals: Flattened list of generated float values.
        shape: Target tensor shape.
        backend: Validated canonical backend name from `VALID_BACKENDS`.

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
        t_tf_raw = raise_on_zoo_err(
            require_initialized(ztf.constant(flat_vals), "zero_tensorflow.constant")
        )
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

    Validates `(shape, seed, backend)` via the applicative `validate_data_gen_request`
    smart constructor before synthesizing deterministic SplitMix elements.

    Args:
        shape: Shape of the tensor to generate.
        seed: Random seed for reproducibility.
        backend: Target `zero-*` or `"pure_python"` backend name.

    Returns:
        Generated random tensor as a `JaxArray`.
    """
    ensure_eager_mode()
    req = raise_on_zoo_validation(
        validate_data_gen_request(shape=shape, seed=seed, backend=backend)
    )
    concrete_shape: tuple[int, ...] = tuple(int(dim) for dim in req.shape)
    key = as_jax(random.PRNGKey(int(req.seed)))
    key_seed = int(scalar_float(key[1]))

    if len(concrete_shape) == 0:
        scalar_val = _generate_splitmix_values(1, key_seed)[0]
        return as_jax(jnp.asarray(scalar_val))

    if any(dim == 0 for dim in concrete_shape):
        return as_jax(jnp.zeros(concrete_shape))

    total_elements = math.prod(concrete_shape)
    flat_vals = _generate_splitmix_values(total_elements, key_seed)
    base_arr = as_jax(jnp.reshape(jnp.asarray(flat_vals), concrete_shape))
    return _route_through_backend(base_arr, flat_vals, concrete_shape, req.backend)
