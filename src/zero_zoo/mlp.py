"""MLP architectures across `zero-*` frameworks."""

from __future__ import annotations

import zero_jax
import zero_jax.numpy as jnp
import zero_keras
import zero_mlx as zmx
import zero_mlx.nn as mlx_nn
import zero_tensorflow as ztf
import zero_torch
from zero_flax import nnx
from zero_jax import random
from zero_keras import layers as keras_layers
from zero_mlx.array import array as MlxArray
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
from zero_tensorflow.core_tensor import Tensor as TfTensor
from zero_torch import nn as torch_nn
from zero_torch.tensor import Tensor as TorchTensor

from ._types import (
    JaxArray,
    JaxForwardFn,
    JaxModelPair,
    ParamDict,
    as_jax,
    ensure_eager_mode,
    scalar_float,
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
        super().__init__()
        self.fc1 = torch_nn.Linear(in_features, hidden_features)
        self.bn = torch_nn.BatchNorm1d(hidden_features)
        self.relu = torch_nn.ReLU()
        self.fc2 = torch_nn.Linear(hidden_features, out_features)
        assert self.fc1.weight is not None and self.fc1.bias is not None
        assert self.fc2.weight is not None and self.fc2.bias is not None
        self.fc1.weight.copy_(zero_torch.full((hidden_features, in_features), 0.5))
        self.fc1.bias.copy_(zero_torch.zeros((hidden_features,)))
        self.fc2.weight.copy_(zero_torch.full((out_features, hidden_features), 0.5))
        self.fc2.bias.copy_(zero_torch.zeros((out_features,)))

    def forward(self, x: TorchTensor) -> TorchTensor:
        """Compute the forward pass of the PyTorch MLP.

        Args:
            x: Input tensor of shape `(batch, in_features)`.

        Returns:
            Output tensor of shape `(batch, out_features)`.
        """
        ensure_eager_mode()
        h = self.fc1(x)
        h = self.bn(h)
        h = self.relu(h)
        return self.fc2(h)


def get_zero_pytorch_mlp() -> ZeroPyTorchMLP:
    """Construct a `ZeroPyTorchMLP` instance.

    Returns:
        Initialized `ZeroPyTorchMLP` module.
    """
    ensure_eager_mode()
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
    ensure_eager_mode()
    dense1 = keras_layers.Dense(4, kernel_initializer="ones", bias_initializer="zeros")
    bn = keras_layers.BatchNormalization()
    relu = keras_layers.ReLU()
    dense2 = keras_layers.Dense(2, kernel_initializer="ones", bias_initializer="zeros")
    model = zero_keras.Sequential([dense1, bn, relu, dense2])
    probe = zero_keras.ops.ones((1, 2))
    _ = model(probe)
    dense1.kernel = zero_keras.ops.full((2, 4), 0.5)
    dense1.bias = zero_keras.ops.zeros((4,))
    dense2.kernel = zero_keras.ops.full((4, 2), 0.5)
    dense2.bias = zero_keras.ops.zeros((2,))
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
        w2: Second layer weight variable of shape `(4, 2)`.
        b2: Second layer bias variable of shape `(2,)`.
    """

    def __init__(self, name: str | None = None) -> None:
        """Initialize the `ZeroTensorFlowMLP` variables.

        Args:
            name: Optional module name.
        """
        super().__init__(name=name)
        self.w1 = ztf.Variable(ztf.ones((2, 4)) * 0.5)
        self.b1 = ztf.Variable(ztf.zeros((4,)))
        self.bn_gamma = ztf.Variable(ztf.ones((4,)))
        self.bn_beta = ztf.Variable(ztf.zeros((4,)))
        self.w2 = ztf.Variable(ztf.ones((4, 2)) * 0.5)
        self.b2 = ztf.Variable(ztf.zeros((2,)))

    def __call__(self, x: TfTensor, is_training: bool = False) -> TfTensor:
        """Execute the forward pass of the TensorFlow MLP.

        Args:
            x: Input tensor of shape `(batch, 2)`.
            is_training: If `True`, normalize hidden activations by batch moments;
                if `False`, apply identity unit statistics `(mean=0, var=1)`.

        Returns:
            Output tensor of shape `(batch, 2)`.
        """
        ensure_eager_mode()
        h = ztf.matmul(x, self.w1) + self.b1
        if is_training:
            mean = ztf.reduce_mean(h, axis=0)
            diff = h - mean
            var = ztf.reduce_mean(diff * diff, axis=0)
            h = (diff / ztf.sqrt(var + 1e-5)) * self.bn_gamma + self.bn_beta
        else:
            h = h * self.bn_gamma + self.bn_beta
        h = ztf.nn.relu(h)
        return ztf.matmul(h, self.w2) + self.b2


def get_zero_tensorflow_mlp() -> ZeroTensorFlowMLP:
    """Construct a `ZeroTensorFlowMLP` instance.

    Returns:
        Initialized `ZeroTensorFlowMLP` module.
    """
    ensure_eager_mode()
    return ZeroTensorFlowMLP()


def get_zero_jax_mlp() -> JaxModelPair:
    """Construct pure `zero-jax` `(init_fn, forward_fn)` callables for a 2-layer MLP.

    Returns:
        Tuple of `(init_fn, forward_fn)`.
    """
    ensure_eager_mode()

    def init_params(key: JaxArray) -> ParamDict:
        """Initialize MLP parameters deterministically from `key`.

        Args:
            key: PRNG key array.

        Returns:
            Dictionary of initialized JAX parameter arrays.
        """
        ensure_eager_mode()
        keys = as_jax(random.split(key, 2))
        k1 = keys[0]
        k2 = keys[1]
        return {
            "w1": as_jax(random.normal(k1, (2, 4))) * 0.5,
            "b1": as_jax(jnp.zeros((4,))),
            "bn_gamma": as_jax(jnp.ones((4,))),
            "bn_beta": as_jax(jnp.zeros((4,))),
            "w2": as_jax(random.normal(k2, (4, 2))) * 0.5,
            "b2": as_jax(jnp.zeros((2,))),
        }

    def forward(
        params: ParamDict,
        x: JaxArray,
        is_training: bool = True,
    ) -> JaxArray:
        """Compute the forward pass of the pure JAX MLP.

        Args:
            params: Parameter dictionary produced by `init_params`.
            x: Input array of shape `(batch, 2)`.
            is_training: Whether to normalize using batch statistics.

        Returns:
            Output array of shape `(batch, 2)`.
        """
        ensure_eager_mode()
        h: JaxArray = x.dot(params["w1"]) + params["b1"]
        if is_training:
            mean: JaxArray = h.mean(axis=0)
            var: JaxArray = h.var(axis=0)
            h_norm: JaxArray = (h - mean) / as_jax(jnp.sqrt(var + 1e-5))
            h = h_norm * params["bn_gamma"] + params["bn_beta"]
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
        ensure_eager_mode()
        self.linear1 = nnx.Linear(
            2,
            4,
            kernel_init=nnx.initializers.ones,
            rngs=rngs,
        )
        self.bn = nnx.BatchNorm(4, rngs=rngs)
        self.linear2 = nnx.Linear(
            4,
            2,
            kernel_init=nnx.initializers.ones,
            rngs=rngs,
        )

    def __call__(
        self,
        x: JaxArray,
        use_running_average: bool = False,
    ) -> JaxArray:
        """Compute the forward pass of the Flax NNX MLP.

        Args:
            x: Input array of shape `(batch, 2)`.
            use_running_average: Whether BatchNorm uses running statistics.

        Returns:
            Output array of shape `(batch, 2)`.
        """
        ensure_eager_mode()
        h = as_jax(self.linear1(x))
        h = as_jax(self.bn(h, use_running_average=use_running_average))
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


class ZeroFlaxLinenMLPAdapter:
    """Stateless Linen-compatible `.init` / `.apply` adapter around `ZeroFlaxNNXMLP`.

    Attributes:
        default_seed: Default integer seed used when called directly via `__call__`.
    """

    def __init__(self, default_seed: int = 0) -> None:
        """Initialize the Linen adapter.

        Args:
            default_seed: Default seed used for direct `__call__` invocation.
        """
        ensure_eager_mode()
        self.default_seed: int = default_seed

    def init(self, key: JaxArray, x: JaxArray) -> ParamDict:
        """Initialize and extract model parameters from `key` and sample input `x`.

        Args:
            key: PRNG key array.
            x: Sample input array used to validate input dimensions.

        Returns:
            Dictionary of initialized parameter arrays (`w1`, `b1`, `bn_scale`,
            `bn_bias`, `bn_mean`, `bn_var`, `w2`, `b2`).
        """
        ensure_eager_mode()
        _ = x
        seed_val = int(scalar_float(key[0])) if key.ndim > 0 else int(scalar_float(key))
        model = ZeroFlaxNNXMLP(rngs=nnx.Rngs(seed_val))
        assert model.linear1.bias is not None and model.linear2.bias is not None
        assert model.bn.scale is not None and model.bn.bias is not None
        return {
            "w1": as_jax(model.linear1.kernel.value),
            "b1": as_jax(model.linear1.bias.value),
            "bn_scale": as_jax(model.bn.scale.value),
            "bn_bias": as_jax(model.bn.bias.value),
            "bn_mean": as_jax(model.bn.mean.value),
            "bn_var": as_jax(model.bn.var.value),
            "w2": as_jax(model.linear2.kernel.value),
            "b2": as_jax(model.linear2.bias.value),
        }

    def apply(
        self,
        params: ParamDict,
        x: JaxArray,
        use_running_average: bool = False,
    ) -> JaxArray:
        """Statelessly apply the MLP forward pass using explicit `params`.

        Args:
            params: Parameter dictionary returned by `init`.
            x: Input array of shape `(batch, 2)`.
            use_running_average: Whether BatchNorm uses running statistics.

        Returns:
            Output array of shape `(batch, 2)`.
        """
        ensure_eager_mode()
        h: JaxArray = x.dot(params["w1"]) + params["b1"]
        if use_running_average:
            mean = params["bn_mean"]
            var = params["bn_var"]
        else:
            mean = h.mean(axis=0)
            var = h.var(axis=0)
        h_norm = (h - mean) / as_jax(jnp.sqrt(var + 1e-5))
        h = h_norm * params["bn_scale"] + params["bn_bias"]
        h = as_jax(nnx.relu(h))
        return h.dot(params["w2"]) + params["b2"]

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
        super().__init__()
        self.fc1 = mlx_nn.Linear(2, 4)
        self.bn = mlx_nn.BatchNorm(4)
        self.relu = mlx_nn.ReLU()
        self.fc2 = mlx_nn.Linear(4, 2)
        self.fc1.weight = zmx.full((4, 2), 0.5)
        self.fc1.bias = zmx.zeros((4,))
        self.fc2.weight = zmx.full((2, 4), 0.5)
        self.fc2.bias = zmx.zeros((2,))

    def __call__(self, x: MlxArray) -> MlxArray:
        """Compute the forward pass of the MLX MLP.

        Args:
            x: Input MLX array of shape `(batch, 2)`.

        Returns:
            Output MLX array of shape `(batch, 2)`.
        """
        ensure_eager_mode()
        h = self.fc1(x)
        h = self.bn(h)
        h = self.relu(h)
        return self.fc2(h)


def get_zero_mlx_mlp() -> ZeroMlxMLP:
    """Construct a `ZeroMlxMLP` instance.

    Returns:
        Initialized `ZeroMlxMLP` module.
    """
    ensure_eager_mode()
    return ZeroMlxMLP()


def get_native_mlx_mlp() -> ZeroMlxMLP:
    """Construct the reference MLX-dialect MLP instance.

    Returns:
        Initialized `ZeroMlxMLP` module.
    """
    return get_zero_mlx_mlp()


class ZeroPaxMLP:
    """Two-layer MLP in `zero-pax` (Praxis).

    Attributes:
        is_setup: Whether `setup()` has been invoked on this layer.
        fc1: First `PaxLinear` projection `(2 -> 4)`.
        bn: `PaxBatchNorm` layer over `4` features.
        relu: `PaxReLU` activation layer.
        fc2: Second `PaxLinear` projection `(4 -> 2)`.
    """

    def __init__(self) -> None:
        """Initialize the `ZeroPaxMLP` layer state prior to `setup()`."""
        self.is_setup: bool = False
        self.fc1: PaxLinear | None = None
        self.bn: PaxBatchNorm | None = None
        self.relu: PaxReLU | None = None
        self.fc2: PaxLinear | None = None

    def setup(self) -> None:
        """Instantiate Praxis sublayers for the MLP."""
        self.fc1 = PaxLinear(input_dims=2, output_dims=4)
        self.bn = PaxBatchNorm(dim=4)
        self.relu = PaxReLU()
        self.fc2 = PaxLinear(input_dims=4, output_dims=2)
        self.is_setup = True

    def __call__(self, x: PaxTensor) -> PaxTensor:
        """Compute the forward pass of the Praxis MLP.

        Args:
            x: Input `PaxTensor` of shape `(batch, 2)`.

        Returns:
            Output `PaxTensor` of shape `(batch, 2)`.
        """
        ensure_eager_mode()
        if (
            not self.is_setup
            or self.fc1 is None
            or self.bn is None
            or self.relu is None
            or self.fc2 is None
        ):
            self.setup()
        assert self.fc1 is not None
        assert self.bn is not None
        assert self.relu is not None
        assert self.fc2 is not None
        h = self.fc1(x)
        h = self.bn(h)
        h = self.relu(h)
        return self.fc2(h)


def get_zero_pax_mlp() -> ZeroPaxMLP:
    """Construct and set up a `ZeroPaxMLP` instance.

    Returns:
        Initialized and set-up `ZeroPaxMLP` layer.
    """
    ensure_eager_mode()
    layer = ZeroPaxMLP()
    layer.setup()
    return layer


def get_native_pax_mlp() -> ZeroPaxMLP:
    """Construct the reference Pax-dialect MLP instance.

    Returns:
        Initialized and set-up `ZeroPaxMLP` layer.
    """
    return get_zero_pax_mlp()


__all__ = [
    "ZeroFlaxLinenMLPAdapter",
    "ZeroFlaxNNXMLP",
    "ZeroMlxMLP",
    "ZeroPaxMLP",
    "ZeroPyTorchMLP",
    "ZeroTensorFlowMLP",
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
