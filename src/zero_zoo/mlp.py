"""MLP architectures and 8-dialect canonical Eager/AoT IR specs across `zero-*`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import zero_jax
import zero_jax.numpy as jnp
import zero_keras
import zero_mlx as zmx
import zero_mlx.nn as mlx_nn
import zero_tensorflow as ztf
import zero_torch
from ml_switcheroo_compiler.contracts import TensorTree
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_ir import Err, LogicalGraph, Ok, Result
from zero_flax import linen, nnx
from zero_flax.core import FrozenDict, freeze
from zero_jax import random
from zero_jax._algebra.dialect import PurePyTreeModule
from zero_keras import layers as keras_layers
from zero_mlx.array import array as MlxArray
from zero_pax._algebra.dialect import ZERO_PAX_TENSOR_ISO
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.layers import (
    BatchNorm as PaxBatchNorm,
)
from zero_pax.praxis.layers import (
    Linear as PaxLinear,
)
from zero_pax.praxis.layers import (
    ReLU as PaxReLU,
)
from zero_pax.types import Tensor as PaxTensor
from zero_pax.types import TensorOrScalar as PaxTensorOrScalar
from zero_tensorflow.core_tensor import Tensor as TfTensor
from zero_tensorflow.core_tensor import _wrap_tensor as wrap_tf_tensor
from zero_torch import nn as torch_nn
from zero_torch.tensor import Tensor as TorchTensor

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
    param_dict_to_frozen_archive,
    raise_on_zoo_err,
    require_initialized,
)
from ._types import (
    EagerExecutionScope,
    JaxArray,
    JaxForwardFn,
    JaxModelPair,
    KerasTensor,
    ParamDict,
    as_jax,
    assign_keras_var,
    extract_linen_leaf,
    flax_ones_init,
    to_compiler_tensor,
    to_jax_array,
)
from .compiler_bridge import (
    IrSemanticContract,
    ZooWorkloadDialectSpec,
    trace_module_with_dialect_contract,
)
from .data_gen import generate_random_tensor

MLP_SEMANTIC_CONTRACT: IrSemanticContract = IrSemanticContract(
    workload="mlp",
    required_op_families=(
        frozenset({"MatMul", "Dot", "Gemm", "Einsum", "Linear"}),
        frozenset({"Relu", "Maximum", "Max", "Where"}),
    ),
    forbidden_op_patterns=("onehot",),
    min_input_arity=5,
    min_node_count=4,
    max_node_count=128,
    expected_output_shape=(4, 2),
)


@dataclass(frozen=True)
class CanonicalMlpWeights:
    """Canonical shared weights for 8-dialect MLP equivalence and IR verification.

    Attributes:
        w1: First linear weight of shape `(2, 4)` (`in_features, hidden_features`).
        b1: First linear bias of shape `(4,)`.
        bn_scale: BatchNorm affine scale (`gamma`) of shape `(4,)`.
        bn_bias: BatchNorm affine offset (`beta`) of shape `(4,)`.
        bn_mean: BatchNorm running mean of shape `(4,)`.
        bn_var: BatchNorm positive running variance of shape `(4,)`.
        w2: Second linear weight of shape `(4, 2)` (`hidden_features, out_features`).
        b2: Second linear bias of shape `(2,)`.
        archive: Deterministic `FrozenTensorArchive` witness over all weight tensors.
    """

    w1: JaxArray
    b1: JaxArray
    bn_scale: JaxArray
    bn_bias: JaxArray
    bn_mean: JaxArray
    bn_var: JaxArray
    w2: JaxArray
    b2: JaxArray
    archive: FrozenTensorArchive


def build_canonical_mlp_weights(seed: int = 42) -> CanonicalMlpWeights:
    """Synthesize deterministic `CanonicalMlpWeights` backed by a `FrozenTensorArchive`.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Populated `CanonicalMlpWeights` instance with strictly positive `bn_var`.
    """
    with EagerExecutionScope(True):
        w1 = generate_random_tensor((2, 4), seed=seed) * 0.5
        b1 = generate_random_tensor((4,), seed=seed + 1) * 0.1
        bn_scale = (
            as_jax(jnp.ones((4,))) + generate_random_tensor((4,), seed=seed + 2) * 0.1
        )
        bn_bias = generate_random_tensor((4,), seed=seed + 3) * 0.1
        bn_mean = generate_random_tensor((4,), seed=seed + 4) * 0.1
        bn_var_raw = generate_random_tensor((4,), seed=seed + 5)
        bn_var = as_jax(jnp.ones((4,))) * 0.75 + as_jax(jnp.abs(bn_var_raw)) * 0.5
        w2 = generate_random_tensor((4, 2), seed=seed + 6) * 0.5
        b2 = generate_random_tensor((2,), seed=seed + 7) * 0.1
        archive = param_dict_to_frozen_archive(
            {
                "w1": w1,
                "b1": b1,
                "bn_scale": bn_scale,
                "bn_bias": bn_bias,
                "bn_mean": bn_mean,
                "bn_var": bn_var,
                "w2": w2,
                "b2": b2,
            }
        )
        return CanonicalMlpWeights(
            w1=w1,
            b1=b1,
            bn_scale=bn_scale,
            bn_bias=bn_bias,
            bn_mean=bn_mean,
            bn_var=bn_var,
            w2=w2,
            b2=b2,
            archive=archive,
        )


class ZeroPyTorchMLP(torch_nn.Module):
    """Two-layer MLP with BatchNorm and ReLU in `zero-pytorch`.

    Attributes:
        fc1: First linear projection layer `(in_features -> hidden_features)`.
        bn: 1-D batch normalization layer over `hidden_features`.
        relu: ReLU activation module.
        fc2: Second linear projection layer `(hidden_features -> out_features)`.
    """

    def __init__(
        self,
        in_features: int = 2,
        hidden_features: int = 4,
        out_features: int = 2,
    ) -> None:
        """Initialize the `ZeroPyTorchMLP` model with deterministic parameters.

        Args:
            in_features: Input feature dimension.
            hidden_features: Hidden layer dimension.
            out_features: Output feature dimension.
        """
        with EagerExecutionScope(True):
            super().__init__()
            self.fc1 = torch_nn.Linear(in_features, hidden_features)
            self.bn = torch_nn.BatchNorm1d(hidden_features)
            self.relu = torch_nn.ReLU()
            self.fc2 = torch_nn.Linear(hidden_features, out_features)
            w1 = raise_on_zoo_err(
                require_initialized(self.fc1.weight, "ZeroPyTorchMLP.fc1.weight")
            )
            b1 = raise_on_zoo_err(
                require_initialized(self.fc1.bias, "ZeroPyTorchMLP.fc1.bias")
            )
            w2 = raise_on_zoo_err(
                require_initialized(self.fc2.weight, "ZeroPyTorchMLP.fc2.weight")
            )
            b2 = raise_on_zoo_err(
                require_initialized(self.fc2.bias, "ZeroPyTorchMLP.fc2.bias")
            )
            w1.copy_(zero_torch.full((hidden_features, in_features), 0.5))
            b1.copy_(zero_torch.zeros((hidden_features,)))
            w2.copy_(zero_torch.full((out_features, hidden_features), 0.5))
            b2.copy_(zero_torch.zeros((out_features,)))

    def forward(self, x: TorchTensor) -> TorchTensor:
        """Compute the forward pass of the PyTorch MLP in Eager or AoT mode.

        Args:
            x: Input tensor of shape `(batch, in_features)`.

        Returns:
            Output tensor of shape `(batch, out_features)`.
        """
        h = self.fc1(x)
        h = self.bn(h)
        h = self.relu(h)
        return self.fc2(h)


def get_zero_pytorch_mlp() -> ZeroPyTorchMLP:
    """Construct a `ZeroPyTorchMLP` instance.

    Returns:
        Initialized `ZeroPyTorchMLP` module.
    """
    with EagerExecutionScope(True):
        return ZeroPyTorchMLP()


def get_native_pytorch_mlp() -> ZeroPyTorchMLP:
    """Construct the reference PyTorch-dialect MLP instance.

    Returns:
        Initialized `ZeroPyTorchMLP` module.
    """
    return get_zero_pytorch_mlp()


def get_pytorch_mlp() -> ZeroPyTorchMLP:
    """Alias returning the canonical PyTorch MLP instance.

    Returns:
        Initialized `ZeroPyTorchMLP` module.
    """
    return get_zero_pytorch_mlp()


def get_zero_keras_mlp() -> zero_keras.Sequential:
    """Construct a 2-layer MLP with BatchNorm and ReLU in `zero-keras`.

    Returns:
        Initialized `zero_keras.Sequential` MLP model with deterministic weights.
    """
    with EagerExecutionScope(True):
        dense1 = keras_layers.Dense(
            4,
            kernel_initializer="ones",
            bias_initializer="zeros",
        )
        bn = keras_layers.BatchNormalization(epsilon=1e-5)
        relu = keras_layers.ReLU()
        dense2 = keras_layers.Dense(
            2,
            kernel_initializer="ones",
            bias_initializer="zeros",
        )
        model = zero_keras.Sequential([dense1, bn, relu, dense2])
        probe = zero_keras.ops.ones((1, 2))
        _ = model(probe)
        assign_keras_var(dense1.kernel, zero_keras.ops.full((2, 4), 0.5))
        assign_keras_var(dense1.bias, zero_keras.ops.zeros((4,)))
        assign_keras_var(dense2.kernel, zero_keras.ops.full((4, 2), 0.5))
        assign_keras_var(dense2.bias, zero_keras.ops.zeros((2,)))
        return model


def get_native_keras_mlp() -> zero_keras.Sequential:
    """Construct the reference Keras-dialect MLP instance.

    Returns:
        Initialized `zero_keras.Sequential` MLP model.
    """
    return get_zero_keras_mlp()


def get_keras_mlp() -> zero_keras.Sequential:
    """Alias returning the canonical Keras MLP instance.

    Returns:
        Initialized `zero_keras.Sequential` MLP model.
    """
    return get_zero_keras_mlp()


class ZeroTensorFlowMLP(ztf.Module):
    """Two-layer MLP with BatchNorm and ReLU in `zero-tensorflow`.

    Attributes:
        w1: First layer weight variable of shape `(2, 4)`.
        b1: First layer bias variable of shape `(4,)`.
        bn_gamma: BatchNorm scale variable of shape `(4,)`.
        bn_beta: BatchNorm offset variable of shape `(4,)`.
        bn_mean: BatchNorm running mean tensor of shape `(4,)`.
        bn_var: BatchNorm running variance tensor of shape `(4,)`.
        bn_eps: BatchNorm variance stabilization epsilon.
        w2: Second layer weight variable of shape `(4, 2)`.
        b2: Second layer bias variable of shape `(2,)`.
    """

    def __init__(self, name: str | None = None) -> None:
        """Initialize the `ZeroTensorFlowMLP` variables.

        Args:
            name: Optional module name.
        """
        with EagerExecutionScope(True):
            super().__init__(name=name)
            self.w1 = ztf.Variable(ztf.ones((2, 4)) * 0.5)
            self.b1 = ztf.Variable(ztf.zeros((4,)))
            self.bn_gamma = ztf.Variable(ztf.ones((4,)))
            self.bn_beta = ztf.Variable(ztf.zeros((4,)))
            self.bn_mean: TfTensor = ztf.zeros((4,))
            self.bn_var: TfTensor = ztf.ones((4,))
            self.bn_eps: float = 0.0
            self.w2 = ztf.Variable(ztf.ones((4, 2)) * 0.5)
            self.b2 = ztf.Variable(ztf.zeros((2,)))

    def __call__(self, x: TfTensor, is_training: bool = False) -> TfTensor:
        """Execute the forward pass of the TensorFlow MLP in Eager or AoT mode.

        Args:
            x: Input tensor of shape `(batch, 2)`.
            is_training: If `True`, normalize hidden activations by batch moments;
                if `False`, normalize using running `(bn_mean, bn_var)`.

        Returns:
            Output tensor of shape `(batch, 2)`.
        """
        h = ztf.matmul(x, self.w1) + self.b1
        if is_training:
            mean = ztf.reduce_mean(h, axis=0)
            diff = h - mean
            var = ztf.reduce_mean(diff * diff, axis=0)
            h = (diff / ztf.sqrt(var + 1e-5)) * self.bn_gamma + self.bn_beta
        else:
            diff_eval = h - self.bn_mean
            h = (
                diff_eval / ztf.sqrt(self.bn_var + self.bn_eps)
            ) * self.bn_gamma + self.bn_beta
        h = ztf.nn.relu(h)
        return ztf.matmul(h, self.w2) + self.b2


def get_zero_tensorflow_mlp() -> ZeroTensorFlowMLP:
    """Construct a `ZeroTensorFlowMLP` instance.

    Returns:
        Initialized `ZeroTensorFlowMLP` module.
    """
    with EagerExecutionScope(True):
        return ZeroTensorFlowMLP()


def get_zero_jax_mlp() -> JaxModelPair:
    """Construct pure `zero-jax` `(init_fn, forward_fn)` callables for a 2-layer MLP.

    Returns:
        Tuple of `(init_fn, forward_fn)`.
    """

    def init_params(key: JaxArray) -> ParamDict:
        """Initialize MLP parameters deterministically from `key`.

        Args:
            key: PRNG key array.

        Returns:
            Dictionary of initialized JAX parameter arrays.
        """
        with EagerExecutionScope(True):
            keys = as_jax(random.split(key, 2))
            k1 = keys[0]
            k2 = keys[1]
            return {
                "w1": as_jax(random.normal(k1, (2, 4))) * 0.5,
                "b1": as_jax(jnp.zeros((4,))),
                "bn_gamma": as_jax(jnp.ones((4,))),
                "bn_beta": as_jax(jnp.zeros((4,))),
                "bn_mean": as_jax(jnp.zeros((4,))),
                "bn_var": as_jax(jnp.ones((4,))),
                "w2": as_jax(random.normal(k2, (4, 2))) * 0.5,
                "b2": as_jax(jnp.zeros((2,))),
            }

    def forward(
        params: ParamDict,
        x: JaxArray,
        is_training: bool = True,
    ) -> JaxArray:
        """Compute the forward pass of the pure JAX MLP in Eager or AoT mode.

        Args:
            params: Parameter dictionary produced by `init_params`.
            x: Input array of shape `(batch, 2)`.
            is_training: Whether to normalize using batch statistics.

        Returns:
            Output array of shape `(batch, 2)`.
        """
        h: JaxArray = x.dot(params["w1"]) + params["b1"]
        if is_training:
            mean: JaxArray = h.mean(axis=0)
            var: JaxArray = h.var(axis=0)
            h_norm: JaxArray = (h - mean) / as_jax(jnp.sqrt(var + 1e-5))
            h = h_norm * params["bn_gamma"] + params["bn_beta"]
        elif "bn_mean" in params and "bn_var" in params:
            h_eval: JaxArray = (h - params["bn_mean"]) / as_jax(
                jnp.sqrt(params["bn_var"] + 1e-5)
            )
            h = h_eval * params["bn_gamma"] + params["bn_beta"]
        else:
            h = h * params["bn_gamma"] + params["bn_beta"]
        h = as_jax(zero_jax.nn.relu(h))
        out: JaxArray = h.dot(params["w2"]) + params["b2"]
        return out

    forward_fn: JaxForwardFn = forward
    return init_params, forward_fn


def get_native_jax_mlp() -> JaxModelPair:
    """Construct the reference pure-JAX MLP `(init_fn, forward_fn)` pair.

    Returns:
        Tuple of `(init_fn, forward_fn)`.
    """
    return get_zero_jax_mlp()


class ZeroFlaxNNXMLP(nnx.Module):
    """Two-layer MLP with BatchNorm and ReLU in `zero-flax` NNX.

    Attributes:
        linear1: First `nnx.Linear` layer `(2 -> 4)`.
        bn: `nnx.BatchNorm` layer over `4` features.
        linear2: Second `nnx.Linear` layer `(4 -> 2)`.
    """

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Initialize the `ZeroFlaxNNXMLP` module.

        Args:
            rngs: Flax NNX random number generator streams.
        """
        with EagerExecutionScope(True):
            super().__init__()
            self.linear1 = self.register_child(
                "linear1",
                nnx.Linear(
                    2,
                    4,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.bn = self.register_child(
                "bn",
                nnx.BatchNorm(
                    4,
                    use_running_average=False,
                    epsilon=1e-5,
                    rngs=rngs,
                ),
            )
            self.linear2 = self.register_child(
                "linear2",
                nnx.Linear(
                    4,
                    2,
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.finish_init()

    def __call__(
        self,
        x: JaxArray,
        use_running_average: bool | None = None,
    ) -> JaxArray:
        """Compute the forward pass of the Flax NNX MLP in Eager or AoT mode.

        Args:
            x: Input array of shape `(batch, 2)`.
            use_running_average: Optional override controlling BatchNorm running stats.

        Returns:
            Output array of shape `(batch, 2)`.
        """
        eff_running = (
            bool(self.bn.use_running_average)
            if use_running_average is None
            else use_running_average
        )
        h = as_jax(self.linear1(x))
        h = as_jax(self.bn(h, use_running_average=eff_running))
        h = as_jax(nnx.relu(h))
        return as_jax(self.linear2(h))


def get_zero_flax_nnx_mlp() -> type[ZeroFlaxNNXMLP]:
    """Return the `ZeroFlaxNNXMLP` class.

    Returns:
        The `ZeroFlaxNNXMLP` class.
    """
    return ZeroFlaxNNXMLP


def get_native_flax_nnx_mlp() -> type[ZeroFlaxNNXMLP]:
    """Return the reference Flax NNX MLP class.

    Returns:
        The `ZeroFlaxNNXMLP` class.
    """
    return ZeroFlaxNNXMLP


class ZeroFlaxLinenMLP(linen.Module):
    """Stateless `zero_flax.linen.Module` 2-layer MLP with BatchNorm and ReLU.

    Attributes:
        hidden_features: Hidden dense projection width.
        out_features: Output dense projection width.
        use_running_average: Default BatchNorm running-statistics flag.
    """

    hidden_features: int = 4
    out_features: int = 2
    use_running_average: bool = False

    def __init__(
        self,
        hidden_features: int = 4,
        out_features: int = 2,
        use_running_average: bool = False,
        name: str | None = None,
    ) -> None:
        """Initialize the stateless Linen MLP module.

        Args:
            hidden_features: Hidden dense projection width.
            out_features: Output dense projection width.
            use_running_average: Default BatchNorm running-statistics flag.
            name: Optional module scope name.
        """
        super().__init__(name=name)
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.use_running_average = use_running_average

    @linen.compact
    def __call__(
        self,
        x: JaxArray,
        use_running_average: bool | None = None,
    ) -> JaxArray:
        """Apply `Dense -> BatchNorm -> relu -> Dense` to `x`.

        Args:
            x: Input `JaxArray` of shape `(batch, 2)`.
            use_running_average: Optional override for `self.use_running_average`.

        Returns:
            Output `JaxArray` of shape `(batch, 2)`.
        """
        eff_running = (
            self.use_running_average
            if use_running_average is None
            else use_running_average
        )
        dense1 = linen.Dense(
            self.hidden_features,
            kernel_init=flax_ones_init,
            name="dense1",
        )
        bn = linen.BatchNorm(
            use_running_average=eff_running,
            epsilon=1e-5,
            name="bn",
        )
        dense2 = linen.Dense(
            self.out_features,
            kernel_init=flax_ones_init,
            name="dense2",
        )
        h = dense1(x)
        h = bn(h, use_running_average=eff_running)
        h = as_jax(linen.relu(h))
        return as_jax(dense2(h))


def _param_dict_to_linen_mlp_variables(params: ParamDict) -> FrozenDict:
    """Pack flat `ParamDict` MLP entries into a Linen `FrozenDict` variable collection.

    Args:
        params: Flat parameter dictionary (`w1`, `b1`, `bn_scale`, `bn_bias`, `bn_mean`,
            `bn_var`, `w2`, `b2`).

    Returns:
        `FrozenDict` structured for `ZeroFlaxLinenMLP.apply` and `.bind`.
    """
    return freeze(
        {
            "params": {
                "dense1": {"kernel": params["w1"], "bias": params["b1"]},
                "bn": {"scale": params["bn_scale"], "bias": params["bn_bias"]},
                "dense2": {"kernel": params["w2"], "bias": params["b2"]},
            },
            "batch_stats": {
                "bn": {"mean": params["bn_mean"], "var": params["bn_var"]},
            },
        }
    )


class ZeroFlaxLinenMLPAdapter:
    """Stateless `.init` / `.apply` adapter backed by real `ZeroFlaxLinenMLP`.

    Attributes:
        default_seed: Default integer seed used when called directly via `__call__`.
        linen_module: Underlying `ZeroFlaxLinenMLP` (`zero_flax.linen.Module`).
    """

    def __init__(self, default_seed: int = 0) -> None:
        """Initialize the Linen MLP adapter.

        Args:
            default_seed: Default seed used for direct `__call__` invocation.
        """
        with EagerExecutionScope(True):
            self.default_seed: int = default_seed
            self.linen_module: ZeroFlaxLinenMLP = ZeroFlaxLinenMLP()

    def init(self, key: JaxArray, x: JaxArray) -> ParamDict:
        """Initialize parameters via `ZeroFlaxLinenMLP.init` and return `ParamDict`.

        Args:
            key: PRNG key array.
            x: Sample input array of shape `(batch, 2)`.

        Returns:
            Dictionary of initialized parameter arrays (`w1`, `b1`, `bn_scale`,
            `bn_bias`, `bn_mean`, `bn_var`, `w2`, `b2`).
        """
        with EagerExecutionScope(True):
            variables = self.linen_module.init(key, x, use_running_average=True)
            return {
                "w1": extract_linen_leaf(
                    variables, ("params", "dense1", "kernel"), as_jax(jnp.ones((2, 4)))
                ),
                "b1": extract_linen_leaf(
                    variables, ("params", "dense1", "bias"), as_jax(jnp.zeros((4,)))
                ),
                "bn_scale": extract_linen_leaf(
                    variables, ("params", "bn", "scale"), as_jax(jnp.ones((4,)))
                ),
                "bn_bias": extract_linen_leaf(
                    variables, ("params", "bn", "bias"), as_jax(jnp.zeros((4,)))
                ),
                "bn_mean": extract_linen_leaf(
                    variables, ("batch_stats", "bn", "mean"), as_jax(jnp.zeros((4,)))
                ),
                "bn_var": extract_linen_leaf(
                    variables, ("batch_stats", "bn", "var"), as_jax(jnp.ones((4,)))
                ),
                "w2": extract_linen_leaf(
                    variables, ("params", "dense2", "kernel"), as_jax(jnp.ones((4, 2)))
                ),
                "b2": extract_linen_leaf(
                    variables, ("params", "dense2", "bias"), as_jax(jnp.zeros((2,)))
                ),
            }

    def apply(
        self,
        params: ParamDict,
        x: JaxArray,
        use_running_average: bool = False,
    ) -> JaxArray:
        """Statelessly apply `ZeroFlaxLinenMLP.apply` using explicit `params`.

        Args:
            params: Parameter dictionary returned by `init`.
            x: Input array of shape `(batch, 2)`.
            use_running_average: Whether BatchNorm uses running statistics.

        Returns:
            Output array of shape `(batch, 2)`.
        """
        linen_vars = _param_dict_to_linen_mlp_variables(params)
        if use_running_average:
            out_eval = self.linen_module.apply(
                linen_vars,
                x,
                use_running_average=True,
                mutable=False,
            )
            return as_jax(out_eval[0] if isinstance(out_eval, tuple) else out_eval)
        out_train = self.linen_module.apply(
            linen_vars,
            x,
            use_running_average=False,
            mutable=["batch_stats"],
        )
        return as_jax(out_train[0] if isinstance(out_train, tuple) else out_train)

    def __call__(
        self,
        x: JaxArray,
        use_running_average: bool = False,
    ) -> JaxArray:
        """Execute the forward pass directly with default seed parameters.

        Args:
            x: Input array of shape `(batch, 2)`.
            use_running_average: Whether BatchNorm uses running statistics.

        Returns:
            Output array of shape `(batch, 2)`.
        """
        with EagerExecutionScope(True):
            key = as_jax(random.PRNGKey(self.default_seed))
            params = self.init(key, x)
        return self.apply(params, x, use_running_average=use_running_average)


def get_zero_flax_linen_mlp() -> ZeroFlaxLinenMLPAdapter:
    """Construct a `ZeroFlaxLinenMLPAdapter` instance.

    Returns:
        Initialized `ZeroFlaxLinenMLPAdapter`.
    """
    return ZeroFlaxLinenMLPAdapter()


def get_native_flax_linen_mlp() -> ZeroFlaxLinenMLPAdapter:
    """Construct the reference Flax Linen MLP adapter instance.

    Returns:
        Initialized `ZeroFlaxLinenMLPAdapter`.
    """
    return ZeroFlaxLinenMLPAdapter()


def get_flax_mlp() -> ZeroFlaxLinenMLPAdapter:
    """Alias returning the canonical Flax MLP instance.

    Returns:
        Initialized `ZeroFlaxLinenMLPAdapter`.
    """
    return ZeroFlaxLinenMLPAdapter()


class ZeroMlxMLP(mlx_nn.Module):
    """Two-layer MLP with BatchNorm and ReLU in `zero-mlx`.

    Attributes:
        fc1: First `mlx_nn.Linear` layer `(2 -> 4)`.
        bn: `mlx_nn.BatchNorm` layer over `4` features.
        relu: `mlx_nn.ReLU` activation layer.
        fc2: Second `mlx_nn.Linear` layer `(4 -> 2)`.
    """

    def __init__(self) -> None:
        """Initialize the `ZeroMlxMLP` layers with deterministic weights."""
        with EagerExecutionScope(True):
            super().__init__()
            self.fc1 = mlx_nn.Linear(2, 4)
            self.bn = mlx_nn.BatchNorm(4, eps=1e-5)
            self.relu = mlx_nn.ReLU()
            self.fc2 = mlx_nn.Linear(4, 2)
            self.fc1.weight = zmx.full((4, 2), 0.5)
            self.fc1.bias = zmx.zeros((4,))
            self.fc2.weight = zmx.full((2, 4), 0.5)
            self.fc2.bias = zmx.zeros((2,))

    def __call__(self, x: MlxArray) -> MlxArray:
        """Compute the forward pass of the MLX MLP in Eager or AoT mode.

        Args:
            x: Input MLX array of shape `(batch, 2)`.

        Returns:
            Output MLX array of shape `(batch, 2)`.
        """
        h = self.fc1(x)
        h = self.bn(h)
        h = self.relu(h)
        return self.fc2(h)


def get_zero_mlx_mlp() -> ZeroMlxMLP:
    """Construct a `ZeroMlxMLP` instance.

    Returns:
        Initialized `ZeroMlxMLP` module.
    """
    with EagerExecutionScope(True):
        return ZeroMlxMLP()


def get_native_mlx_mlp() -> ZeroMlxMLP:
    """Construct the reference MLX-dialect MLP instance.

    Returns:
        Initialized `ZeroMlxMLP` module.
    """
    return get_zero_mlx_mlp()


@dataclass(frozen=True)
class _PaxMlpSublayers:
    """Immutable product type bundling initialized Praxis MLP sublayers.

    Attributes:
        fc1: First `PaxLinear` projection `(2 -> 4)`.
        bn: `PaxBatchNorm` layer over `4` features.
        relu: `PaxReLU` activation layer.
        fc2: Second `PaxLinear` projection `(4 -> 2)`.
    """

    fc1: PaxLinear
    bn: PaxBatchNorm
    relu: PaxReLU
    fc2: PaxLinear


class ZeroPaxMLP(BasePraxisLayer):
    """Two-layer MLP in `zero-pax` (Praxis) subclassing `BasePraxisLayer`.

    Attributes:
        eval_mode: Whether BatchNorm uses running statistics (`force_eval_mode`).
        fc1: First `PaxLinear` projection `(2 -> 4)`.
        bn: `PaxBatchNorm` layer over `4` features.
        relu: `PaxReLU` activation layer.
        fc2: Second `PaxLinear` projection `(4 -> 2)`.
    """

    eval_mode: bool = False
    fc1: PaxLinear | None = None
    bn: PaxBatchNorm | None = None
    relu: PaxReLU | None = None
    fc2: PaxLinear | None = None

    @property
    def is_setup(self) -> bool:
        """Return whether `setup()` has been executed on this Praxis MLP.

        Returns:
            `True` once sublayers have been instantiated.
        """
        return self.fc1 is not None

    def _ensure_sublayers(self) -> _PaxMlpSublayers:
        """Return initialized `_PaxMlpSublayers` bundle, running `setup()` if needed.

        Returns:
            Concrete `_PaxMlpSublayers` record with all four Praxis sublayers.
        """
        if (
            self.fc1 is not None
            and self.bn is not None
            and self.relu is not None
            and self.fc2 is not None
        ):
            return _PaxMlpSublayers(
                fc1=self.fc1,
                bn=self.bn,
                relu=self.relu,
                fc2=self.fc2,
            )
        created = _PaxMlpSublayers(
            fc1=PaxLinear(input_dims=2, output_dims=4),
            bn=PaxBatchNorm(dim=4, epsilon=1e-5, force_eval_mode=self.eval_mode),
            relu=PaxReLU(),
            fc2=PaxLinear(input_dims=4, output_dims=2),
        )
        self.fc1 = created.fc1
        self.bn = created.bn
        self.relu = created.relu
        self.fc2 = created.fc2
        self._is_setup = True
        self._sync_declared_sublayers()
        return created

    def setup(self) -> None:
        """Instantiate Praxis sublayers for the MLP."""
        _ = self._ensure_sublayers()

    def __call__(
        self,
        inputs: PaxTensorOrScalar,
        *args: PaxTensorOrScalar,
        **kwargs: PaxTensorOrScalar,
    ) -> PaxTensor:
        """Compute the forward pass of the Praxis MLP in Eager or AoT mode.

        Args:
            inputs: Input `PaxTensor` of shape `(batch, 2)`.
            *args: Unused additional positional operands.
            **kwargs: Unused additional keyword operands.

        Returns:
            Output `PaxTensor` of shape `(batch, 2)`.
        """
        _ = args, kwargs
        sub = self._ensure_sublayers()
        x_t = self._to_tensor(inputs)
        b1 = self.get_variable("b1", (4,))
        b2 = self.get_variable("b2", (2,))
        h = sub.fc1(x_t) + b1
        h = sub.bn(h)
        h = sub.relu(h)
        return sub.fc2(h) + b2


def get_zero_pax_mlp() -> ZeroPaxMLP:
    """Construct and set up a `ZeroPaxMLP` instance.

    Returns:
        Initialized and set-up `ZeroPaxMLP` layer.
    """
    with EagerExecutionScope(True):
        layer = ZeroPaxMLP()
        layer.setup()
        return layer


def get_native_pax_mlp() -> ZeroPaxMLP:
    """Construct the reference Pax-dialect MLP instance.

    Returns:
        Initialized and set-up `ZeroPaxMLP` layer.
    """
    return get_zero_pax_mlp()


def _jax_to_pax(arr: JaxArray) -> PaxTensor:
    """Convert a `JaxArray` into a `PaxTensor` via `ZERO_PAX_TENSOR_ISO`.

    Args:
        arr: Source `JaxArray`.

    Returns:
        Zero-copy wrapped `PaxTensor`.
    """
    _ = ZERO_PAX_TENSOR_ISO
    return PaxTensor.from_compiler_tensor(to_compiler_tensor(arr))


def _jax_to_keras(arr: JaxArray) -> KerasTensor:
    """Convert a `JaxArray` into a `KerasTensor` via `KERAS_FRONTEND_CONTRACT`.

    Args:
        arr: Source `JaxArray`.

    Returns:
        Concrete `KerasTensor` wrapping `arr`'s compiler tensor.
    """
    return KerasTensor(
        shape=concrete_jax_shape(arr),
        dtype="float32",
        data=to_compiler_tensor(arr),
    )


def _build_jax_pure_mlp_module(weights: CanonicalMlpWeights) -> PurePyTreeModule:
    """Build a `PurePyTreeModule` wrapping pure `zero_jax` MLP inference forward pass.

    Args:
        weights: Canonical MLP weight bundle.

    Returns:
        `PurePyTreeModule` ready for `ZERO_JAX_DIALECT_CONTRACT` AoT tracing.
    """
    _, fwd_fn = get_zero_jax_mlp()
    params_tree: dict[str, SwitcherooTensor] = {
        "w1": to_compiler_tensor(weights.w1),
        "b1": to_compiler_tensor(weights.b1),
        "bn_gamma": to_compiler_tensor(weights.bn_scale),
        "bn_beta": to_compiler_tensor(weights.bn_bias),
        "bn_mean": to_compiler_tensor(weights.bn_mean),
        "bn_var": to_compiler_tensor(weights.bn_var),
        "w2": to_compiler_tensor(weights.w2),
        "b2": to_compiler_tensor(weights.b2),
    }

    def pure_forward(
        p_tree: TensorTree,
        b_tree: TensorTree,
        inputs: tuple[SwitcherooTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute pure `zero_jax` MLP forward pass on compiler `Tensor` trees.

        Args:
            p_tree: Mapping of parameter `SwitcherooTensor` leaves.
            b_tree: Non-trainable buffer `TensorTree`.
            inputs: Single-element input tuple `(x_tensor,)`.

        Returns:
            `Ok((output_tensor, b_tree))` or `Err(InvariantViolationFault)`.
        """
        if not isinstance(p_tree, Mapping) or len(inputs) == 0:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_zoo.mlp.jax",
                    invariant="valid_pytree_inputs",
                    context="Expected mapping params and non-empty inputs.",
                )
            )
        jax_params: ParamDict = {
            k: JaxArray(v) for k, v in p_tree.items() if isinstance(v, SwitcherooTensor)
        }
        out_jax = fwd_fn(jax_params, JaxArray(inputs[0]), is_training=False)
        return Ok((to_compiler_tensor(out_jax), b_tree))

    return PurePyTreeModule(params=params_tree, buffers={}, forward_fn=pure_forward)


def build_canonical_mlp_specs(
    seed: int = 42,
) -> dict[FrontendDialectId, ZooWorkloadDialectSpec]:
    """Build 8-dialect dual-mode (Eager + AoT) MLP specs sharing `CanonicalMlpWeights`.

    Injects identical `CanonicalMlpWeights` and input activations `(4, 2)` into
    `flax_nnx`, `flax_linen`, `zero_pax`, `zero_jax`, `zero_keras`, `zero_mlx`,
    `zero_torch`, and `zero_tensorflow` in deterministic BatchNorm eval mode.

    Args:
        seed: Deterministic integer seed for weights and sample input batch.

    Returns:
        Mapping from each `FrontendDialectId` to its `ZooWorkloadDialectSpec`.
    """
    with EagerExecutionScope(True):
        weights = build_canonical_mlp_weights(seed=seed)
        x_jax = generate_random_tensor((4, 2), seed=seed + 100)
        x_sw = to_compiler_tensor(x_jax)

        # 1. Flax NNX
        nnx_model = ZeroFlaxNNXMLP(rngs=nnx.Rngs(seed))
        nnx_model.bn.use_running_average = True
        nnx_model.linear1.kernel.value = weights.w1
        nnx_b1 = raise_on_zoo_err(
            require_initialized(nnx_model.linear1.bias, "nnx.linear1.bias")
        )
        nnx_b1.value = weights.b1
        nnx_scale = raise_on_zoo_err(
            require_initialized(nnx_model.bn.scale, "nnx.bn.scale")
        )
        nnx_scale.value = weights.bn_scale
        nnx_bias = raise_on_zoo_err(
            require_initialized(nnx_model.bn.bias, "nnx.bn.bias")
        )
        nnx_bias.value = weights.bn_bias
        nnx_model.bn.mean.value = weights.bn_mean
        nnx_model.bn.var.value = weights.bn_var
        nnx_model.linear2.kernel.value = weights.w2
        nnx_b2 = raise_on_zoo_err(
            require_initialized(nnx_model.linear2.bias, "nnx.linear2.bias")
        )
        nnx_b2.value = weights.b2

        # 2. Flax Linen bound module
        linen_mod = ZeroFlaxLinenMLP(use_running_average=True)
        linen_vars = _param_dict_to_linen_mlp_variables(
            {
                "w1": weights.w1,
                "b1": weights.b1,
                "bn_scale": weights.bn_scale,
                "bn_bias": weights.bn_bias,
                "bn_mean": weights.bn_mean,
                "bn_var": weights.bn_var,
                "w2": weights.w2,
                "b2": weights.b2,
            }
        )
        linen_bound = linen_mod.bind(linen_vars)

        # 3. Pax / Praxis
        pax_model = ZeroPaxMLP(eval_mode=True)
        pax_model.setup()
        x_pax = _jax_to_pax(x_jax)
        _ = pax_model(x_pax)
        pax_sub = pax_model._ensure_sublayers()
        pax_sub.fc1.register_parameter("w", _jax_to_pax(weights.w1))
        pax_model.register_parameter("b1", _jax_to_pax(weights.b1))
        pax_sub.bn.register_parameter("gamma", _jax_to_pax(weights.bn_scale - 1.0))
        pax_sub.bn.register_parameter("beta", _jax_to_pax(weights.bn_bias))
        pax_sub.bn.register_buffer("moving_mean", _jax_to_pax(weights.bn_mean))
        pax_sub.bn.register_buffer("moving_variance", _jax_to_pax(weights.bn_var))
        pax_sub.fc2.register_parameter("w", _jax_to_pax(weights.w2))
        pax_model.register_parameter("b2", _jax_to_pax(weights.b2))

        # 4. Pure JAX
        _, jax_fwd = get_zero_jax_mlp()
        jax_params: ParamDict = {
            "w1": weights.w1,
            "b1": weights.b1,
            "bn_gamma": weights.bn_scale,
            "bn_beta": weights.bn_bias,
            "bn_mean": weights.bn_mean,
            "bn_var": weights.bn_var,
            "w2": weights.w2,
            "b2": weights.b2,
        }
        jax_pure_mod = _build_jax_pure_mlp_module(weights)

        # 5. Keras
        k_d1 = keras_layers.Dense(4)
        k_bn = keras_layers.BatchNormalization(epsilon=1e-5)
        k_relu = keras_layers.ReLU()
        k_d2 = keras_layers.Dense(2)
        keras_model = zero_keras.Sequential([k_d1, k_bn, k_relu, k_d2])
        x_keras = _jax_to_keras(x_jax)
        _ = keras_model(x_keras, training=False)
        assign_keras_var(k_d1.kernel, _jax_to_keras(weights.w1))
        assign_keras_var(k_d1.bias, _jax_to_keras(weights.b1))
        assign_keras_var(k_bn.gamma, _jax_to_keras(weights.bn_scale))
        assign_keras_var(k_bn.beta, _jax_to_keras(weights.bn_bias))
        assign_keras_var(k_bn.moving_mean, _jax_to_keras(weights.bn_mean))
        assign_keras_var(k_bn.moving_variance, _jax_to_keras(weights.bn_var))
        assign_keras_var(k_d2.kernel, _jax_to_keras(weights.w2))
        assign_keras_var(k_d2.bias, _jax_to_keras(weights.b2))

        # 6. MLX (Linear weight is (out, in))
        mlx_model = ZeroMlxMLP()
        mlx_model.eval()
        mlx_model.fc1.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.w1)))
        )
        mlx_model.fc1.bias = MlxArray(to_compiler_tensor(weights.b1))
        mlx_model.bn.weight = MlxArray(to_compiler_tensor(weights.bn_scale))
        mlx_model.bn.bias = MlxArray(to_compiler_tensor(weights.bn_bias))
        mlx_model.bn.running_mean = MlxArray(to_compiler_tensor(weights.bn_mean))
        mlx_model.bn.running_var = MlxArray(to_compiler_tensor(weights.bn_var))
        mlx_model.fc2.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.w2)))
        )
        mlx_model.fc2.bias = MlxArray(to_compiler_tensor(weights.b2))
        x_mlx = MlxArray(x_sw)

        # 7. PyTorch (Linear weight is (out, in))
        torch_model = ZeroPyTorchMLP()
        torch_model.eval()
        pt_w1 = raise_on_zoo_err(
            require_initialized(torch_model.fc1.weight, "pt.fc1.weight")
        )
        pt_b1 = raise_on_zoo_err(
            require_initialized(torch_model.fc1.bias, "pt.fc1.bias")
        )
        pt_bn_w = raise_on_zoo_err(
            require_initialized(torch_model.bn.weight, "pt.bn.weight")
        )
        pt_bn_b = raise_on_zoo_err(
            require_initialized(torch_model.bn.bias, "pt.bn.bias")
        )
        pt_bn_rm = raise_on_zoo_err(
            require_initialized(torch_model.bn.running_mean, "pt.bn.rm")
        )
        pt_bn_rv = raise_on_zoo_err(
            require_initialized(torch_model.bn.running_var, "pt.bn.rv")
        )
        pt_w2 = raise_on_zoo_err(
            require_initialized(torch_model.fc2.weight, "pt.fc2.weight")
        )
        pt_b2 = raise_on_zoo_err(
            require_initialized(torch_model.fc2.bias, "pt.fc2.bias")
        )
        pt_w1.copy_(TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.w1)))))
        pt_b1.copy_(TorchTensor(to_compiler_tensor(weights.b1)))
        pt_bn_w.copy_(TorchTensor(to_compiler_tensor(weights.bn_scale)))
        pt_bn_b.copy_(TorchTensor(to_compiler_tensor(weights.bn_bias)))
        pt_bn_rm.copy_(TorchTensor(to_compiler_tensor(weights.bn_mean)))
        pt_bn_rv.copy_(TorchTensor(to_compiler_tensor(weights.bn_var)))
        pt_w2.copy_(TorchTensor(to_compiler_tensor(as_jax(jnp.transpose(weights.w2)))))
        pt_b2.copy_(TorchTensor(to_compiler_tensor(weights.b2)))
        x_torch = TorchTensor(x_sw)

        # 8. TensorFlow
        tf_model = ZeroTensorFlowMLP()
        tf_model.w1.assign(wrap_tf_tensor(to_compiler_tensor(weights.w1)))
        tf_model.b1.assign(wrap_tf_tensor(to_compiler_tensor(weights.b1)))
        tf_model.bn_gamma.assign(wrap_tf_tensor(to_compiler_tensor(weights.bn_scale)))
        tf_model.bn_beta.assign(wrap_tf_tensor(to_compiler_tensor(weights.bn_bias)))
        tf_model.bn_mean = wrap_tf_tensor(to_compiler_tensor(weights.bn_mean))
        tf_model.bn_var = wrap_tf_tensor(to_compiler_tensor(weights.bn_var))
        tf_model.bn_eps = 1e-5
        tf_model.w2.assign(wrap_tf_tensor(to_compiler_tensor(weights.w2)))
        tf_model.b2.assign(wrap_tf_tensor(to_compiler_tensor(weights.b2)))
        x_tf = wrap_tf_tensor(x_sw)

    def _run_nnx() -> JaxArray:
        """Execute Flax NNX MLP eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return nnx_model(x_jax, use_running_average=True)

    def _trace_nnx() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace Flax NNX MLP to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_nnx()
        return trace_module_with_dialect_contract(
            ZERO_FLAX_DIALECT_CONTRACT,
            nnx_model,
            (x_sw,),
            ref,
            "mlp",
            "flax_nnx",
        )

    def _run_linen() -> JaxArray:
        """Execute bound Flax Linen MLP eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return as_jax(linen_bound(x_jax))

    def _trace_linen() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace bound Flax Linen MLP to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_linen()
        return trace_module_with_dialect_contract(
            ZERO_FLAX_DIALECT_CONTRACT,
            linen_bound,
            (x_sw,),
            ref,
            "mlp",
            "flax_linen",
        )

    def _run_pax() -> JaxArray:
        """Execute Praxis MLP eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return to_jax_array(pax_model(x_pax))

    def _trace_pax() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace Praxis MLP to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_pax()
        return trace_module_with_dialect_contract(
            ZERO_PAX_DIALECT_CONTRACT,
            pax_model,
            (x_sw,),
            ref,
            "mlp",
            "zero_pax",
        )

    def _run_jax() -> JaxArray:
        """Execute pure `zero_jax` MLP eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return jax_fwd(jax_params, x_jax, is_training=False)

    def _trace_jax() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace pure `zero_jax` MLP to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_jax()
        return trace_module_with_dialect_contract(
            ZERO_JAX_DIALECT_CONTRACT,
            jax_pure_mod,
            (x_sw,),
            ref,
            "mlp",
            "zero_jax",
        )

    def _run_keras() -> JaxArray:
        """Execute `zero_keras` MLP eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return to_jax_array(keras_model(x_keras, training=False))

    def _trace_keras() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_keras` MLP to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_keras()
        return trace_module_with_dialect_contract(
            KERAS_FRONTEND_CONTRACT,
            keras_model,
            (x_sw,),
            ref,
            "mlp",
            "zero_keras",
        )

    def _run_mlx() -> JaxArray:
        """Execute `zero_mlx` MLP eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return to_jax_array(mlx_model(x_mlx))

    def _trace_mlx() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_mlx` MLP to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_mlx()
        return trace_module_with_dialect_contract(
            ZERO_MLX_DIALECT_CONTRACT,
            mlx_model,
            (x_sw,),
            ref,
            "mlp",
            "zero_mlx",
        )

    def _run_torch() -> JaxArray:
        """Execute `zero_torch` MLP eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return to_jax_array(torch_model(x_torch))

    def _trace_torch() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_torch` MLP to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_torch()
        return trace_module_with_dialect_contract(
            ZERO_TORCH_DIALECT_CONTRACT,
            torch_model,
            (x_sw,),
            ref,
            "mlp",
            "zero_torch",
        )

    def _run_tf() -> JaxArray:
        """Execute `zero_tensorflow` MLP eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return to_jax_array(tf_model(x_tf, is_training=False))

    def _trace_tf() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_tensorflow` MLP to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_tf()
        return trace_module_with_dialect_contract(
            TENSORFLOW_FRONTEND_CONTRACT,
            tf_model,
            (x_sw,),
            ref,
            "mlp",
            "zero_tensorflow",
        )

    return {
        "flax_nnx": ZooWorkloadDialectSpec(
            workload="mlp",
            dialect="flax_nnx",
            eager_runner=_run_nnx,
            aot_tracer=_trace_nnx,
            semantic_contract=MLP_SEMANTIC_CONTRACT,
        ),
        "flax_linen": ZooWorkloadDialectSpec(
            workload="mlp",
            dialect="flax_linen",
            eager_runner=_run_linen,
            aot_tracer=_trace_linen,
            semantic_contract=MLP_SEMANTIC_CONTRACT,
        ),
        "zero_pax": ZooWorkloadDialectSpec(
            workload="mlp",
            dialect="zero_pax",
            eager_runner=_run_pax,
            aot_tracer=_trace_pax,
            semantic_contract=MLP_SEMANTIC_CONTRACT,
        ),
        "zero_jax": ZooWorkloadDialectSpec(
            workload="mlp",
            dialect="zero_jax",
            eager_runner=_run_jax,
            aot_tracer=_trace_jax,
            semantic_contract=MLP_SEMANTIC_CONTRACT,
        ),
        "zero_keras": ZooWorkloadDialectSpec(
            workload="mlp",
            dialect="zero_keras",
            eager_runner=_run_keras,
            aot_tracer=_trace_keras,
            semantic_contract=MLP_SEMANTIC_CONTRACT,
        ),
        "zero_mlx": ZooWorkloadDialectSpec(
            workload="mlp",
            dialect="zero_mlx",
            eager_runner=_run_mlx,
            aot_tracer=_trace_mlx,
            semantic_contract=MLP_SEMANTIC_CONTRACT,
        ),
        "zero_torch": ZooWorkloadDialectSpec(
            workload="mlp",
            dialect="zero_torch",
            eager_runner=_run_torch,
            aot_tracer=_trace_torch,
            semantic_contract=MLP_SEMANTIC_CONTRACT,
        ),
        "zero_tensorflow": ZooWorkloadDialectSpec(
            workload="mlp",
            dialect="zero_tensorflow",
            eager_runner=_run_tf,
            aot_tracer=_trace_tf,
            semantic_contract=MLP_SEMANTIC_CONTRACT,
        ),
    }


__all__ = [
    "CanonicalMlpWeights",
    "MLP_SEMANTIC_CONTRACT",
    "ZeroFlaxLinenMLP",
    "ZeroFlaxLinenMLPAdapter",
    "ZeroFlaxNNXMLP",
    "ZeroMlxMLP",
    "ZeroPaxMLP",
    "ZeroPyTorchMLP",
    "ZeroTensorFlowMLP",
    "build_canonical_mlp_specs",
    "build_canonical_mlp_weights",
    "get_flax_mlp",
    "get_keras_mlp",
    "get_native_flax_linen_mlp",
    "get_native_flax_nnx_mlp",
    "get_native_jax_mlp",
    "get_native_keras_mlp",
    "get_native_mlx_mlp",
    "get_native_pax_mlp",
    "get_native_pytorch_mlp",
    "get_pytorch_mlp",
    "get_zero_flax_linen_mlp",
    "get_zero_flax_nnx_mlp",
    "get_zero_jax_mlp",
    "get_zero_keras_mlp",
    "get_zero_mlx_mlp",
    "get_zero_pax_mlp",
    "get_zero_pytorch_mlp",
    "get_zero_tensorflow_mlp",
]
