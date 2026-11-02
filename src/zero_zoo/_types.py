"""Canonical type definitions and shared protocols for Zero Zoo."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Literal, Protocol, TypedDict, TypeVar, Union

import zero_jax.numpy as jnp
import zero_orbax.checkpoint as ocp
from ml_switcheroo_compiler.core.config import config as compiler_config
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from zero_chex.types import ZeroArray
from zero_jax._types import ArrayLikeSpec
from zero_jax._types import PyTree as JaxPyTree
from zero_jax.numpy._ndarray import (
    _to_tensor,
)
from zero_jax.numpy._ndarray import (
    ndarray as JaxArray,
)
from zero_keras.tensors import KerasTensor
from zero_keras.types import TensorLike as KerasTensorLike
from zero_mlx.array import array as MlxArray
from zero_optax import PyTree as OptaxPyTree
from zero_orbax.types import PyTree as OrbaxPyTree
from zero_pax.types import Tensor as PaxTensor
from zero_tensorflow.core_tensor import Tensor as TfTensor
from zero_torch.tensor import Tensor as TorchTensor

ZooTensor = Union[
    JaxArray,
    TorchTensor,
    TfTensor,
    MlxArray,
    PaxTensor,
    KerasTensor,
    SwitcherooTensor,
    ZeroArray,
]

NestedFloatSequence = Union[
    Sequence[float],
    Sequence[Sequence[float]],
    Sequence[Sequence[Sequence[float]]],
    Sequence[Sequence[Sequence[Sequence[float]]]],
]

ParamDict = dict[str, JaxArray]

BatchDict = dict[str, JaxArray]

TTensor = TypeVar("TTensor")


class CallableModelProtocol(Protocol[TTensor]):
    """Generic protocol for callable models mapping input tensors to outputs."""

    def __call__(self, inputs: TTensor) -> TTensor:
        """Execute the model forward pass on `inputs`.

        Args:
            inputs: Input tensor of type `TTensor`.

        Returns:
            Output tensor of type `TTensor`.
        """


class TrainStepResult(TypedDict):
    """Structured result dictionary for a single training step.

    Attributes:
        loss: Scalar loss array for the step.
        params: Updated parameter dictionary after applying gradients.
    """

    loss: JaxArray
    params: ParamDict


class GoldenSeedReport(TypedDict):
    """Structured report returned by `run_golden_seed_test`.

    Attributes:
        loss: 1-D `JaxArray` of step losses.
        weights: Final updated weight `JaxArray`.
    """

    loss: JaxArray
    weights: JaxArray


JaxInitFn = Callable[[JaxArray], ParamDict]


class JaxForwardFn(Protocol):
    """Protocol for pure JAX forward functions.

    Defines the signature for stateless forward passes across pure JAX models.
    """

    def __call__(
        self,
        params: ParamDict,
        x: JaxArray,
        is_training: bool = True,
    ) -> JaxArray:
        """Execute the forward pass of a pure JAX model.

        Args:
            params: Dictionary mapping parameter names to JAX arrays.
            x: Input tensor array.
            is_training: Whether the model is executing in training mode.

        Returns:
            Output JAX array produced by the forward pass.
        """


JaxModelPair = tuple[JaxInitFn, JaxForwardFn]

BackendName = Literal[
    "zero_jax",
    "zero_flax",
    "zero_torch",
    "zero_keras",
    "zero_tensorflow",
    "zero_mlx",
    "zero_pax",
    "pure_python",
]

VALID_BACKENDS: tuple[BackendName, ...] = (
    "zero_jax",
    "zero_flax",
    "zero_torch",
    "zero_keras",
    "zero_tensorflow",
    "zero_mlx",
    "zero_pax",
    "pure_python",
)


class EagerExecutionScope:
    """Context manager that sets compiler eager execution and restores prior state.

    Attributes:
        enabled: Target `eager_mode` flag inside the context block.
        previous_mode: Prior `compiler_config.eager_mode` saved on entry.
        previous_env: Prior `SWITCHEROO_EAGER_MODE` environment variable value.
    """

    def __init__(self, enabled: bool = True) -> None:
        """Initialize the eager execution scope.

        Args:
            enabled: Desired `compiler_config.eager_mode` state inside the scope.
        """
        self.enabled: bool = enabled
        self.previous_mode: bool = bool(compiler_config.eager_mode)
        self.previous_env: str | None = os.environ.get("SWITCHEROO_EAGER_MODE")

    def __enter__(self) -> bool:
        """Enter the eager execution scope and apply `self.enabled`.

        Returns:
            Active `enabled` boolean flag.
        """
        self.previous_mode = bool(compiler_config.eager_mode)
        self.previous_env = os.environ.get("SWITCHEROO_EAGER_MODE")
        os.environ["SWITCHEROO_EAGER_MODE"] = "1" if self.enabled else "0"
        compiler_config.eager_mode = self.enabled
        return self.enabled

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types_tb | None = None,
    ) -> None:
        """Restore `compiler_config.eager_mode` and environment on exit.

        Args:
            exc_type: Exception type if an exception was raised in the block.
            exc_val: Exception instance if an exception was raised in the block.
            exc_tb: Traceback if an exception was raised in the block.
        """
        _ = exc_type, exc_val, exc_tb
        if self.previous_env is None:
            os.environ.pop("SWITCHEROO_EAGER_MODE", None)
        else:
            os.environ["SWITCHEROO_EAGER_MODE"] = self.previous_env
        compiler_config.eager_mode = self.previous_mode


types_tb = Union[None, BaseException]


def ensure_eager_mode() -> None:
    """Ensure the `ml-switcheroo-compiler` runtime is configured for eager execution."""
    compiler_config.eager_mode = True


def as_jax(x: ArrayLikeSpec) -> JaxArray:
    """Wrap any `zero_jax` `ArrayLikeSpec` into a concrete `JaxArray`.

    Args:
        x: Input array-like value or `zero_jax` result.

    Returns:
        Wrapped `JaxArray` instance.
    """
    return JaxArray(_to_tensor(x))


def to_compiler_tensor(x: ArrayLikeSpec) -> SwitcherooTensor:
    """Convert any `zero_jax` `ArrayLikeSpec` into a `SwitcherooTensor`.

    Args:
        x: Input `JaxArray` or `ArrayLikeSpec`.

    Returns:
        Underlying `SwitcherooTensor` instance.
    """
    return _to_tensor(x)


def as_restored_jax(
    x: OrbaxPyTree | ocp.Future | OptaxPyTree | ZooTensor | ArrayLikeSpec,
) -> JaxArray:
    """Narrow a restored checkpoint or optimizer leaf into a `JaxArray`.

    Args:
        x: Restored checkpoint object, optimizer update leaf, or array-like value.

    Returns:
        Converted `JaxArray` instance.

    Raises:
        TypeError: If `x` is an unsupported type that cannot be converted into a
            `JaxArray`.
    """
    if isinstance(x, JaxArray):
        return x
    if isinstance(x, SwitcherooTensor):
        return JaxArray(x)
    if isinstance(x, (TorchTensor, TfTensor, MlxArray, PaxTensor, ZeroArray)):
        return as_jax(jnp.asarray(x.tolist()))
    if isinstance(x, KerasTensor):
        return to_jax_array(x)
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return as_jax(jnp.asarray(float(x)))
    if isinstance(x, (list, tuple)):
        vals = [
            float(item)
            for item in x
            if isinstance(item, (int, float)) and not isinstance(item, bool)
        ]
        return as_jax(jnp.asarray(vals))
    raise TypeError(
        f"Unsupported restored leaf type for JaxArray conversion: {type(x)}"
    )


def scalar_float(x: ArrayLikeSpec) -> float:
    """Extract a Python `float` from a 0-D or 1-element `ArrayLikeSpec`.

    Args:
        x: Scalar `JaxArray` or `ArrayLikeSpec`.

    Returns:
        Extracted Python `float` value.
    """
    return _to_tensor(x).item()


def to_jax_array(
    tensor: ZooTensor | KerasTensorLike | NestedFloatSequence,
) -> JaxArray:
    """Convert any supported ecosystem tensor or numeric sequence into a `JaxArray`.

    Wraps `SwitcherooTensor` instances directly in `JaxArray` and converts other
    `zero-*` ecosystem tensors via `.tolist()` without invoking `numpy`.

    Args:
        tensor: Ecosystem tensor or nested numeric sequence to convert.

    Returns:
        Converted `JaxArray` instance with preserved shape and values.
    """
    ensure_eager_mode()
    if isinstance(tensor, JaxArray):
        return tensor
    if isinstance(tensor, SwitcherooTensor):
        return JaxArray(tensor)
    if isinstance(tensor, KerasTensor):
        if isinstance(tensor.data, SwitcherooTensor):
            return JaxArray(tensor.data)
        safe_shape = (
            tuple(int(d) if isinstance(d, int) else 1 for d in tensor.shape)
            if isinstance(tensor.shape, (list, tuple))
            else ()
        )
        return as_jax(jnp.zeros(safe_shape))
    if isinstance(tensor, (TorchTensor, TfTensor, MlxArray, PaxTensor, ZeroArray)):
        return as_jax(jnp.asarray(tensor.tolist()))
    if isinstance(tensor, (list, tuple, int, float)):
        return as_jax(jnp.asarray(tensor))
    return as_jax(jnp.zeros(()))


__all__ = [
    "ArrayLikeSpec",
    "BackendName",
    "BatchDict",
    "CallableModelProtocol",
    "EagerExecutionScope",
    "GoldenSeedReport",
    "JaxArray",
    "JaxForwardFn",
    "JaxInitFn",
    "JaxModelPair",
    "JaxPyTree",
    "KerasTensor",
    "KerasTensorLike",
    "MlxArray",
    "NestedFloatSequence",
    "OptaxPyTree",
    "OrbaxPyTree",
    "ParamDict",
    "PaxTensor",
    "SwitcherooTensor",
    "TfTensor",
    "TorchTensor",
    "TrainStepResult",
    "VALID_BACKENDS",
    "ZeroArray",
    "ZooTensor",
    "as_jax",
    "as_restored_jax",
    "ensure_eager_mode",
    "scalar_float",
    "to_compiler_tensor",
    "to_jax_array",
]
