"""Tests for data generation utilities."""

from __future__ import annotations

import pytest
import zero_jax.numpy as jnp

from zero_zoo._types import VALID_BACKENDS, scalar_float
from zero_zoo.data_gen import generate_random_tensor


def test_generate_random_tensor_backends() -> None:
    """Test tensor generation across all valid `zero-*` and `pure_python` backends."""
    ref = generate_random_tensor((2, 2), seed=42, backend="zero_jax")
    for backend in VALID_BACKENDS:
        tensor = generate_random_tensor((2, 2), seed=42, backend=backend)
        assert tensor.shape == (2, 2)
        assert bool(jnp.allclose(tensor, ref))

    t1 = generate_random_tensor((2, 2), seed=42)
    t2 = generate_random_tensor((2, 2), seed=42)
    t3 = generate_random_tensor((2, 2), seed=99)
    assert bool(jnp.allclose(t1, t2))
    assert not bool(jnp.allclose(t1, t3))


def test_generate_random_tensor_edge_cases() -> None:
    """Test edge cases in tensor generation (invalid, negative, scalar, empty)."""
    with pytest.raises(ValueError, match="Unsupported backend: invalid"):
        generate_random_tensor((2, 2), backend="invalid")

    with pytest.raises(ValueError, match="Unsupported backend: numpy"):
        generate_random_tensor((2, 2), backend="numpy")

    with pytest.raises(ValueError, match="Shape dimensions must be non-negative."):
        generate_random_tensor((-1, 2))

    scalar = generate_random_tensor(())
    assert scalar.shape == ()
    assert isinstance(scalar_float(scalar), float)

    empty = generate_random_tensor((0, 5))
    assert empty.shape == (0, 5)
    assert empty.size == 0

    with pytest.raises(ValueError, match="Dimensionality exceeds safety limit of 10."):
        generate_random_tensor((2,) * 11)
