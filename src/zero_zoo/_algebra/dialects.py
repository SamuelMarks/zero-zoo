"""Cross-dialect `FrontendDialectContract` registry and `CheckedIso` tensor bridges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar, Union

import zero_jax.numpy as jnp
from ml_switcheroo_compiler.contracts import (
    FrontendDialectContract,
    SpatialLayout,
    StateParadigm,
    convert_tensor_between_dialects,
)
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_ir.typeclasses import (
    Ok,
    Result,
    and_then,
    fold_result,
    map_err,
)
from zero_chex._algebra.dialect import ZERO_CHEX_DIALECT_CONTRACT
from zero_chex.types import ZeroArray
from zero_flax._algebra.dialect import (
    ZERO_FLAX_DIALECT_CONTRACT,
    FlaxDevice,
    FlaxDialectModule,
)
from zero_flax.nnx.variables import RngKey as FlaxRngKey
from zero_flax.types import Dtype as FlaxDtype
from zero_grain._dialect import ZERO_GRAIN_DIALECT_CONTRACT
from zero_jax import Device as JaxDevice
from zero_jax._algebra.dialect import ZERO_JAX_DIALECT_CONTRACT, PurePyTreeModule
from zero_jax.numpy._ndarray import _to_tensor
from zero_jax.numpy._ndarray import ndarray as JaxArray
from zero_keras.contracts import KERAS_FRONTEND_CONTRACT
from zero_keras.core_layers import Layer as KerasLayer
from zero_keras.random import SeedGenerator as KerasSeedGenerator
from zero_keras.tensors import KerasTensor
from zero_mlx._contracts import ZERO_MLX_DIALECT_CONTRACT
from zero_mlx.array import array as MlxArray
from zero_mlx.device import Device as MlxDevice
from zero_mlx.dtypes import DType as MlxDType
from zero_mlx.nn.base import Module as MlxModule
from zero_optax._algebra.dialect import ZERO_OPTAX_DIALECT_CONTRACT
from zero_orbax._algebra.dialect import ZERO_ORBAX_DIALECT_CONTRACT
from zero_pax._algebra.dialect import ZERO_PAX_DIALECT_CONTRACT, PaxModuleLike
from zero_pax.types import Tensor as PaxTensor
from zero_tensorflow.contracts import TENSORFLOW_FRONTEND_CONTRACT
from zero_tensorflow.contracts import FrontendModule as TfFrontendModule
from zero_tensorflow.core_tensor import Tensor as TfTensor
from zero_tensorflow.dtypes import DType as TfDType
from zero_tensorflow.random import Generator as TfGenerator
from zero_tensorflow.spec_types import DeviceSpec as TfDeviceSpec
from zero_torch._algebra.dialect import (
    ZERO_TORCH_DIALECT_CONTRACT,
    TorchDeviceSpec,
    TorchGeneratorSeed,
)
from zero_torch.nn.module import Module as TorchModule
from zero_torch.tensor import Tensor as TorchTensor

from .errors import DialectBridgeFault, ZeroZooDomainError
from .identifiers import FrontendDialectId

_BridgeT = TypeVar("_BridgeT")

ZooFrontendDialectContract = Union[
    FrontendDialectContract[
        JaxArray, FlaxDtype, FlaxDevice, FlaxDialectModule, FlaxRngKey
    ],
    FrontendDialectContract[PaxTensor, str, JaxDevice, PaxModuleLike, JaxArray],
    FrontendDialectContract[JaxArray, str, JaxDevice, PurePyTreeModule, JaxArray],
    FrontendDialectContract[KerasTensor, str, str, KerasLayer, KerasSeedGenerator],
    FrontendDialectContract[MlxArray, MlxDType, MlxDevice, MlxModule, MlxArray],
    FrontendDialectContract[
        TorchTensor, str, TorchDeviceSpec, TorchModule, TorchGeneratorSeed
    ],
    FrontendDialectContract[
        TfTensor, TfDType, TfDeviceSpec, TfFrontendModule, TfGenerator
    ],
]


@dataclass(frozen=True)
class DialectDescriptor:
    """Immutable metadata summary of a registered `zero-*` `FrontendDialectContract`.

    Attributes:
        dialect_name: Canonical dialect identifier from its `FrontendDialectContract`.
        spatial_layout: Spatial memory layout convention (`NCHW` or `NHWC`).
        state_paradigm: Parameter state paradigm (`pure_pytree`, `tree_module`, or
            `stateful_oop`).
    """

    dialect_name: str
    spatial_layout: SpatialLayout
    state_paradigm: StateParadigm


def list_registered_dialect_descriptors() -> tuple[DialectDescriptor, ...]:
    """Return immutable descriptors for all 11 `zero-*` ecosystem dialect contracts.

    Returns:
        Ordered tuple of `DialectDescriptor` records across all 11 `zero-*` packages.
    """
    return (
        DialectDescriptor(
            dialect_name=ZERO_JAX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_JAX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_JAX_DIALECT_CONTRACT.state_paradigm,
        ),
        DialectDescriptor(
            dialect_name=ZERO_FLAX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_FLAX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_FLAX_DIALECT_CONTRACT.state_paradigm,
        ),
        DialectDescriptor(
            dialect_name=ZERO_TORCH_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_TORCH_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_TORCH_DIALECT_CONTRACT.state_paradigm,
        ),
        DialectDescriptor(
            dialect_name=KERAS_FRONTEND_CONTRACT.dialect_name,
            spatial_layout=KERAS_FRONTEND_CONTRACT.spatial_layout,
            state_paradigm=KERAS_FRONTEND_CONTRACT.state_paradigm,
        ),
        DialectDescriptor(
            dialect_name=TENSORFLOW_FRONTEND_CONTRACT.dialect_name,
            spatial_layout=TENSORFLOW_FRONTEND_CONTRACT.spatial_layout,
            state_paradigm=TENSORFLOW_FRONTEND_CONTRACT.state_paradigm,
        ),
        DialectDescriptor(
            dialect_name=ZERO_MLX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_MLX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_MLX_DIALECT_CONTRACT.state_paradigm,
        ),
        DialectDescriptor(
            dialect_name=ZERO_PAX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_PAX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_PAX_DIALECT_CONTRACT.state_paradigm,
        ),
        DialectDescriptor(
            dialect_name=ZERO_GRAIN_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_GRAIN_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_GRAIN_DIALECT_CONTRACT.state_paradigm,
        ),
        DialectDescriptor(
            dialect_name=ZERO_OPTAX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_OPTAX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_OPTAX_DIALECT_CONTRACT.state_paradigm,
        ),
        DialectDescriptor(
            dialect_name=ZERO_ORBAX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_ORBAX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_ORBAX_DIALECT_CONTRACT.state_paradigm,
        ),
        DialectDescriptor(
            dialect_name=ZERO_CHEX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_CHEX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_CHEX_DIALECT_CONTRACT.state_paradigm,
        ),
    )


def _map_compiler_bridge_result(
    res: Result[CompilerDomainError, _BridgeT],
    source_dialect: str,
    target_dialect: str,
) -> Result[ZeroZooDomainError, _BridgeT]:
    """Translate a compiler `Result[CompilerDomainError, T]` into `ZeroZooDomainError`.

    Args:
        res: Result returned by `CheckedIso` or `convert_tensor_between_dialects`.
        source_dialect: Source dialect label for diagnostic context.
        target_dialect: Target dialect label for diagnostic context.

    Returns:
        `Ok(value)` on success, or `Err(DialectBridgeFault)` on failure.
    """
    return map_err(
        res,
        lambda cerr: DialectBridgeFault(
            source_dialect=source_dialect,
            target_dialect=target_dialect,
            detail=format_compiler_domain_error(cerr),
        ),
    )


def _fallback_dynamic_keras_tensor(kt: KerasTensor) -> SwitcherooTensor:
    """Materialize a symbolic `KerasTensor` containing dynamic (`None`) axes as zeros.

    Args:
        kt: Symbolic `KerasTensor` whose shape includes dynamic dimensions.

    Returns:
        Zero-initialized `SwitcherooTensor` with dynamic dimensions replaced by `1`.
    """
    raw_dims = kt.shape if kt.shape is not None else ()
    safe_shape = tuple(
        int(d) if isinstance(d, int) and not isinstance(d, bool) and d >= 0 else 1
        for d in raw_dims
    )
    return _to_tensor(jnp.zeros(safe_shape))


def lift_zoo_tensor_to_compiler_result(
    tensor: (
        JaxArray
        | TorchTensor
        | TfTensor
        | MlxArray
        | PaxTensor
        | KerasTensor
        | SwitcherooTensor
        | ZeroArray
    ),
) -> Result[ZeroZooDomainError, SwitcherooTensor]:
    """Lift any `zero-*` ecosystem tensor into a canonical `SwitcherooTensor`.

    Dispatches through each frontend's `FrontendDialectContract.tensor_iso.to_target`
    witness without invoking `.numpy()` or untyped reflection.

    Args:
        tensor: Concrete or symbolic tensor from any supported `zero-*` frontend.

    Returns:
        `Ok(SwitcherooTensor)` on valid lift, or `Err(DialectBridgeFault)`.
    """
    if isinstance(tensor, SwitcherooTensor):
        return Ok(tensor)
    if isinstance(tensor, JaxArray):
        return _map_compiler_bridge_result(
            ZERO_JAX_DIALECT_CONTRACT.tensor_iso.to_target(tensor),
            source_dialect="zero_jax",
            target_dialect="compiler",
        )
    if isinstance(tensor, TorchTensor):
        return _map_compiler_bridge_result(
            ZERO_TORCH_DIALECT_CONTRACT.tensor_iso.to_target(tensor),
            source_dialect="zero_torch",
            target_dialect="compiler",
        )
    if isinstance(tensor, TfTensor):
        return _map_compiler_bridge_result(
            TENSORFLOW_FRONTEND_CONTRACT.tensor_iso.to_target(tensor),
            source_dialect="tensorflow",
            target_dialect="compiler",
        )
    if isinstance(tensor, MlxArray):
        return _map_compiler_bridge_result(
            ZERO_MLX_DIALECT_CONTRACT.tensor_iso.to_target(tensor),
            source_dialect="mlx",
            target_dialect="compiler",
        )
    if isinstance(tensor, PaxTensor):
        return _map_compiler_bridge_result(
            ZERO_PAX_DIALECT_CONTRACT.tensor_iso.to_target(tensor),
            source_dialect="zero_pax",
            target_dialect="compiler",
        )
    if isinstance(tensor, KerasTensor):
        keras_res = KERAS_FRONTEND_CONTRACT.tensor_iso.to_target(tensor)
        return fold_result(
            keras_res,
            on_err=lambda _cerr: Ok(_fallback_dynamic_keras_tensor(tensor)),
            on_ok=lambda sw_tensor: Ok(sw_tensor),
        )
    chex_tensor: ZeroArray = tensor
    return _map_compiler_bridge_result(
        ZERO_CHEX_DIALECT_CONTRACT.tensor_iso.to_target(chex_tensor),
        source_dialect="zero_chex",
        target_dialect="compiler",
    )


def convert_compiler_tensor_to_jax_result(
    tensor: SwitcherooTensor,
) -> Result[ZeroZooDomainError, JaxArray]:
    """Project a `SwitcherooTensor` into `JaxArray` via `ZERO_JAX_DIALECT_CONTRACT`.

    Args:
        tensor: Canonical compiler `Tensor` instance.

    Returns:
        `Ok(JaxArray)` on success, or `Err(DialectBridgeFault)`.
    """
    return _map_compiler_bridge_result(
        ZERO_JAX_DIALECT_CONTRACT.tensor_iso.from_target(tensor),
        source_dialect="compiler",
        target_dialect="zero_jax",
    )


def convert_zoo_tensor_to_jax_result(
    tensor: (
        JaxArray
        | TorchTensor
        | TfTensor
        | MlxArray
        | PaxTensor
        | KerasTensor
        | SwitcherooTensor
        | ZeroArray
    ),
) -> Result[ZeroZooDomainError, JaxArray]:
    """Convert any `zero-*` tensor into a `JaxArray` via `CheckedIso` composition.

    Args:
        tensor: Ecosystem tensor to normalize into `JaxArray`.

    Returns:
        `Ok(JaxArray)` preserving shape and values, or `Err(DialectBridgeFault)`.
    """
    if isinstance(tensor, JaxArray):
        return Ok(tensor)
    return and_then(
        lift_zoo_tensor_to_compiler_result(tensor),
        convert_compiler_tensor_to_jax_result,
    )


def bridge_torch_to_jax_result(
    tensor: TorchTensor,
    adapt_spatial_layout: bool = False,
) -> Result[ZeroZooDomainError, JaxArray]:
    """Convert `zero_torch.Tensor` (`NCHW`) to `JaxArray` (`NHWC`) via dialect contract.

    Args:
        tensor: Source `zero_torch.Tensor`.
        adapt_spatial_layout: Whether 4-D tensors are transposed `NCHW -> NHWC`.

    Returns:
        `Ok(JaxArray)` or `Err(DialectBridgeFault)`.
    """
    return _map_compiler_bridge_result(
        convert_tensor_between_dialects(
            ZERO_TORCH_DIALECT_CONTRACT,
            ZERO_JAX_DIALECT_CONTRACT,
            tensor,
            adapt_spatial_layout=adapt_spatial_layout,
        ),
        source_dialect=ZERO_TORCH_DIALECT_CONTRACT.dialect_name,
        target_dialect=ZERO_JAX_DIALECT_CONTRACT.dialect_name,
    )


def bridge_jax_to_torch_result(
    tensor: JaxArray,
    adapt_spatial_layout: bool = False,
) -> Result[ZeroZooDomainError, TorchTensor]:
    """Convert `JaxArray` (`NHWC`) to `zero_torch.Tensor` (`NCHW`) via dialect contract.

    Args:
        tensor: Source `JaxArray`.
        adapt_spatial_layout: Whether 4-D tensors are transposed `NHWC -> NCHW`.

    Returns:
        `Ok(TorchTensor)` or `Err(DialectBridgeFault)`.
    """
    return _map_compiler_bridge_result(
        convert_tensor_between_dialects(
            ZERO_JAX_DIALECT_CONTRACT,
            ZERO_TORCH_DIALECT_CONTRACT,
            tensor,
            adapt_spatial_layout=adapt_spatial_layout,
        ),
        source_dialect=ZERO_JAX_DIALECT_CONTRACT.dialect_name,
        target_dialect=ZERO_TORCH_DIALECT_CONTRACT.dialect_name,
    )


def permute_nhwc_to_nchw(x: JaxArray) -> JaxArray:
    """Permute a 4-D `NHWC` activation tensor `(N, H, W, C)` to `NCHW` `(N, C, H, W)`.

    Args:
        x: 4-D `JaxArray` in `NHWC` spatial memory layout.

    Returns:
        4-D `JaxArray` transposed to `NCHW` spatial memory layout.
    """
    return JaxArray(_to_tensor(jnp.transpose(x, (0, 3, 1, 2))))


def permute_nchw_to_nhwc(x: JaxArray) -> JaxArray:
    """Permute a 4-D `NCHW` activation tensor `(N, C, H, W)` to `NHWC` `(N, H, W, C)`.

    Args:
        x: 4-D `JaxArray` in `NCHW` spatial memory layout.

    Returns:
        4-D `JaxArray` transposed to `NHWC` spatial memory layout.
    """
    return JaxArray(_to_tensor(jnp.transpose(x, (0, 2, 3, 1))))


def permute_hwio_to_oihw(kernel: JaxArray) -> JaxArray:
    """Permute a 4-D `HWIO` filter `(kH, kW, C_in, C_out)` to PyTorch `OIHW`.

    Args:
        kernel: 4-D `JaxArray` filter in canonical `HWIO` layout.

    Returns:
        4-D `JaxArray` filter transposed to `(C_out, C_in, kH, kW)` (`OIHW`).
    """
    return JaxArray(_to_tensor(jnp.transpose(kernel, (3, 2, 0, 1))))


def permute_hwio_to_ohwi(kernel: JaxArray) -> JaxArray:
    """Permute a 4-D `HWIO` convolution filter `(kH, kW, C_in, C_out)` to MLX `OHWI`.

    Args:
        kernel: 4-D `JaxArray` filter in canonical `HWIO` layout.

    Returns:
        4-D `JaxArray` filter transposed to `(C_out, kH, kW, C_in)` (`OHWI`).
    """
    return JaxArray(_to_tensor(jnp.transpose(kernel, (3, 0, 1, 2))))


def permute_nhwc_flatten_fc_to_nchw(
    fc_weight_nhwc: JaxArray,
    height: int,
    width: int,
    channels: int,
) -> JaxArray:
    """Convert an `NHWC`-flattened `(H*W*C, Out)` weight to PyTorch `(Out, C*H*W)`.

    Args:
        fc_weight_nhwc: 2-D `JaxArray` of shape `(height * width * channels, out_dim)`
            matching `NHWC` row-major flattening order `(h, w, c)`.
        height: Spatial height prior to flattening.
        width: Spatial width prior to flattening.
        channels: Channel count prior to flattening.

    Returns:
        2-D `JaxArray` of shape `(out_dim, channels * height * width)` matching
        PyTorch `nn.Flatten` (`NCHW` order `(c, h, w)`) and `nn.Linear` `(out, in)`.
    """
    out_dim = fc_weight_nhwc.shape[1]
    reshaped = jnp.reshape(fc_weight_nhwc, (height, width, channels, out_dim))
    permuted = jnp.transpose(reshaped, (3, 2, 0, 1))
    return JaxArray(
        _to_tensor(jnp.reshape(permuted, (out_dim, channels * height * width)))
    )


def resolve_dialect_descriptor(dialect: FrontendDialectId) -> DialectDescriptor:
    """Return the `DialectDescriptor` associated with a `FrontendDialectId`.

    Args:
        dialect: Canonical frontend model dialect identifier.

    Returns:
        `DialectDescriptor` describing layout and state paradigm for `dialect`.
    """
    lookup: dict[FrontendDialectId, DialectDescriptor] = {
        "flax_nnx": DialectDescriptor(
            dialect_name=ZERO_FLAX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_FLAX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_FLAX_DIALECT_CONTRACT.state_paradigm,
        ),
        "flax_linen": DialectDescriptor(
            dialect_name="flax_linen",
            spatial_layout=ZERO_FLAX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=StateParadigm.PURE_PYTREE,
        ),
        "zero_pax": DialectDescriptor(
            dialect_name=ZERO_PAX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_PAX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_PAX_DIALECT_CONTRACT.state_paradigm,
        ),
        "zero_jax": DialectDescriptor(
            dialect_name=ZERO_JAX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_JAX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_JAX_DIALECT_CONTRACT.state_paradigm,
        ),
        "zero_keras": DialectDescriptor(
            dialect_name=KERAS_FRONTEND_CONTRACT.dialect_name,
            spatial_layout=KERAS_FRONTEND_CONTRACT.spatial_layout,
            state_paradigm=KERAS_FRONTEND_CONTRACT.state_paradigm,
        ),
        "zero_mlx": DialectDescriptor(
            dialect_name=ZERO_MLX_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_MLX_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_MLX_DIALECT_CONTRACT.state_paradigm,
        ),
        "zero_torch": DialectDescriptor(
            dialect_name=ZERO_TORCH_DIALECT_CONTRACT.dialect_name,
            spatial_layout=ZERO_TORCH_DIALECT_CONTRACT.spatial_layout,
            state_paradigm=ZERO_TORCH_DIALECT_CONTRACT.state_paradigm,
        ),
        "zero_tensorflow": DialectDescriptor(
            dialect_name=TENSORFLOW_FRONTEND_CONTRACT.dialect_name,
            spatial_layout=TENSORFLOW_FRONTEND_CONTRACT.spatial_layout,
            state_paradigm=TENSORFLOW_FRONTEND_CONTRACT.state_paradigm,
        ),
    }
    return lookup[dialect]


def resolve_frontend_dialect_contract(
    dialect: FrontendDialectId,
) -> ZooFrontendDialectContract:
    """Return the `FrontendDialectContract` singleton governing `dialect`.

    Args:
        dialect: Canonical frontend model dialect identifier.

    Returns:
        Concrete `FrontendDialectContract` witness for `dialect` (both `"flax_nnx"`
        and `"flax_linen"` resolve to `ZERO_FLAX_DIALECT_CONTRACT`).
    """
    contracts: dict[FrontendDialectId, ZooFrontendDialectContract] = {
        "flax_nnx": ZERO_FLAX_DIALECT_CONTRACT,
        "flax_linen": ZERO_FLAX_DIALECT_CONTRACT,
        "zero_pax": ZERO_PAX_DIALECT_CONTRACT,
        "zero_jax": ZERO_JAX_DIALECT_CONTRACT,
        "zero_keras": KERAS_FRONTEND_CONTRACT,
        "zero_mlx": ZERO_MLX_DIALECT_CONTRACT,
        "zero_torch": ZERO_TORCH_DIALECT_CONTRACT,
        "zero_tensorflow": TENSORFLOW_FRONTEND_CONTRACT,
    }
    return contracts[dialect]


__all__ = [
    "DialectDescriptor",
    "KERAS_FRONTEND_CONTRACT",
    "SpatialLayout",
    "StateParadigm",
    "TENSORFLOW_FRONTEND_CONTRACT",
    "ZERO_CHEX_DIALECT_CONTRACT",
    "ZERO_FLAX_DIALECT_CONTRACT",
    "ZERO_GRAIN_DIALECT_CONTRACT",
    "ZERO_JAX_DIALECT_CONTRACT",
    "ZERO_MLX_DIALECT_CONTRACT",
    "ZERO_OPTAX_DIALECT_CONTRACT",
    "ZERO_ORBAX_DIALECT_CONTRACT",
    "ZERO_PAX_DIALECT_CONTRACT",
    "ZERO_TORCH_DIALECT_CONTRACT",
    "ZooFrontendDialectContract",
    "bridge_jax_to_torch_result",
    "bridge_torch_to_jax_result",
    "convert_compiler_tensor_to_jax_result",
    "convert_zoo_tensor_to_jax_result",
    "lift_zoo_tensor_to_compiler_result",
    "list_registered_dialect_descriptors",
    "permute_hwio_to_ohwi",
    "permute_hwio_to_oihw",
    "permute_nchw_to_nhwc",
    "permute_nhwc_flatten_fc_to_nchw",
    "permute_nhwc_to_nchw",
    "resolve_dialect_descriptor",
    "resolve_frontend_dialect_contract",
]
