"""CNN architectures and 8-dialect canonical Eager/AoT IR specs across `zero-*`."""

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
from zero_jax import lax as jlax
from zero_jax import random
from zero_jax._algebra.dialect import PurePyTreeModule
from zero_keras import layers as keras_layers
from zero_pax._algebra.dialect import ZERO_PAX_TENSOR_ISO
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.layers import (
    BatchNorm as PaxBatchNorm,
)
from zero_pax.praxis.layers import (
    Conv2D as PaxConv2D,
)
from zero_pax.praxis.layers import (
    Linear as PaxLinear,
)
from zero_pax.praxis.layers import (
    ReLU as PaxReLU,
)
from zero_pax.types import TensorOrScalar as PaxTensorOrScalar
from zero_tensorflow.core_tensor import _wrap_tensor as wrap_tf_tensor
from zero_torch import nn as torch_nn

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
    permute_hwio_to_ohwi,
    permute_hwio_to_oihw,
    permute_nhwc_flatten_fc_to_nchw,
    permute_nhwc_to_nchw,
    raise_on_zoo_err,
    require_initialized,
)
from ._types import (
    EagerExecutionScope,
    JaxArray,
    JaxModelPair,
    KerasTensor,
    MlxArray,
    ParamDict,
    PaxTensor,
    TfTensor,
    TorchTensor,
    as_jax,
    assign_keras_var,
    extract_linen_leaf,
    flax_ones_init,
    scalar_float,
    to_compiler_tensor,
    to_jax_array,
)
from .compiler_bridge import (
    IrSemanticContract,
    ZooWorkloadDialectSpec,
    trace_module_with_dialect_contract,
)
from .data_gen import generate_random_tensor

CNN_SEMANTIC_CONTRACT: IrSemanticContract = IrSemanticContract(
    workload="cnn",
    required_op_families=(
        frozenset(
            {
                "Conv",
                "Conv2D",
                "Conv2d",
                "ConvGeneralDilated",
                "conv_general_dilated",
                "Slice",
            }
        ),
        frozenset({"Relu", "Maximum", "Max", "Where"}),
        frozenset({"MatMul", "Dot", "Gemm", "Einsum", "Linear"}),
    ),
    forbidden_op_patterns=("onehot",),
    min_input_arity=5,
    min_node_count=4,
    max_node_count=160,
    expected_output_shape=(4, 2),
)


@dataclass(frozen=True)
class CanonicalCnnWeights:
    """Canonical shared weights (`HWIO` + `NHWC` head) for 8-dialect CNN parity.

    Attributes:
        conv_w: Spatial 2-D convolution filter of shape `(3, 3, 1, 2)` (`HWIO`).
        conv_b: Convolution channel bias of shape `(2,)`.
        bn_scale: BatchNorm affine scale of shape `(2,)`.
        bn_bias: BatchNorm affine offset of shape `(2,)`.
        bn_mean: BatchNorm running mean of shape `(2,)`.
        bn_var: BatchNorm positive running variance of shape `(2,)`.
        fc_w: Output linear head weight of shape `(32, 2)` (`NHWC` flatten order).
        fc_b: Output linear head bias of shape `(2,)`.
        archive: Deterministic `FrozenTensorArchive` witness over all CNN weights.
    """

    conv_w: JaxArray
    conv_b: JaxArray
    bn_scale: JaxArray
    bn_bias: JaxArray
    bn_mean: JaxArray
    bn_var: JaxArray
    fc_w: JaxArray
    fc_b: JaxArray
    archive: FrozenTensorArchive


def build_canonical_cnn_weights(seed: int = 42) -> CanonicalCnnWeights:
    """Synthesize deterministic `CanonicalCnnWeights` backed by a `FrozenTensorArchive`.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Populated `CanonicalCnnWeights` instance with strictly positive `bn_var`.
    """
    with EagerExecutionScope(True):
        conv_w = generate_random_tensor((3, 3, 1, 2), seed=seed) * 0.25
        conv_b = generate_random_tensor((2,), seed=seed + 1) * 0.1
        bn_scale = (
            as_jax(jnp.ones((2,))) + generate_random_tensor((2,), seed=seed + 2) * 0.1
        )
        bn_bias = generate_random_tensor((2,), seed=seed + 3) * 0.1
        bn_mean = generate_random_tensor((2,), seed=seed + 4) * 0.1
        bn_var_raw = generate_random_tensor((2,), seed=seed + 5)
        bn_var = as_jax(jnp.ones((2,))) * 0.8 + as_jax(jnp.abs(bn_var_raw)) * 0.4
        fc_w = generate_random_tensor((32, 2), seed=seed + 6) * 0.2
        fc_b = generate_random_tensor((2,), seed=seed + 7) * 0.1
        archive = param_dict_to_frozen_archive(
            {
                "conv_w": conv_w,
                "conv_b": conv_b,
                "bn_scale": bn_scale,
                "bn_bias": bn_bias,
                "bn_mean": bn_mean,
                "bn_var": bn_var,
                "fc_w": fc_w,
                "fc_b": fc_b,
            }
        )
        return CanonicalCnnWeights(
            conv_w=conv_w,
            conv_b=conv_b,
            bn_scale=bn_scale,
            bn_bias=bn_bias,
            bn_mean=bn_mean,
            bn_var=bn_var,
            fc_w=fc_w,
            fc_b=fc_b,
            archive=archive,
        )


# -----------------------------------------------------------------------------
# PyTorch (NCHW)
# -----------------------------------------------------------------------------
class ZeroPyTorchCNN(torch_nn.Module):
    """Zero PyTorch 2-D CNN with batch normalization, ReLU, flatten, and linear head.

    Attributes:
        conv1: 2-D convolution mapping 1 input channel to 2 output channels.
        bn: 2-D batch normalization over 2 channels.
        relu: ReLU activation module.
        flatten: Flatten module collapsing spatial and channel dimensions.
        fc: Output linear projection from 32 flattened features to 2 classes.
    """

    def __init__(self) -> None:
        """Initialize the Zero PyTorch CNN layers with deterministic weights."""
        with EagerExecutionScope(True):
            super().__init__()
            self.conv1 = torch_nn.Conv2d(1, 2, kernel_size=3, padding=1)
            self.bn = torch_nn.BatchNorm2d(2, eps=1e-5)
            self.relu = torch_nn.ReLU()
            self.flatten = torch_nn.Flatten(start_dim=1)
            self.fc = torch_nn.Linear(32, 2)
            conv_w = raise_on_zoo_err(
                require_initialized(self.conv1.weight, "ZeroPyTorchCNN.conv1.weight")
            )
            conv_b = raise_on_zoo_err(
                require_initialized(self.conv1.bias, "ZeroPyTorchCNN.conv1.bias")
            )
            fc_w = raise_on_zoo_err(
                require_initialized(self.fc.weight, "ZeroPyTorchCNN.fc.weight")
            )
            fc_b = raise_on_zoo_err(
                require_initialized(self.fc.bias, "ZeroPyTorchCNN.fc.bias")
            )
            conv_w.copy_(zero_torch.full((2, 1, 3, 3), 0.1))
            conv_b.copy_(zero_torch.zeros((2,)))
            fc_w.copy_(zero_torch.full((2, 32), 0.25))
            fc_b.copy_(zero_torch.zeros((2,)))

    def forward(self, x: TorchTensor) -> TorchTensor:
        """Run the forward pass of the Zero PyTorch CNN in Eager or AoT mode.

        Args:
            x: Input tensor of shape `(batch_size, 1, 4, 4)`.

        Returns:
            Output tensor of shape `(batch_size, 2)`.
        """
        batch_size = x.shape[0]
        h = self.conv1(x)
        h = self.bn(h)
        h = self.relu(h)
        h_flat = self.flatten(h).reshape(batch_size, 32)
        out: TorchTensor = self.fc(h_flat)
        return out


def get_zero_pytorch_cnn() -> ZeroPyTorchCNN:
    """Construct and return a `ZeroPyTorchCNN` instance.

    Returns:
        Initialized `ZeroPyTorchCNN` module.
    """
    with EagerExecutionScope(True):
        return ZeroPyTorchCNN()


def get_native_pytorch_cnn() -> ZeroPyTorchCNN:
    """Construct and return the reference PyTorch CNN module.

    Returns:
        Initialized reference `ZeroPyTorchCNN` module.
    """
    return get_zero_pytorch_cnn()


# -----------------------------------------------------------------------------
# Keras / TensorFlow (NHWC)
# -----------------------------------------------------------------------------
def get_zero_keras_cnn() -> zero_keras.Model:
    """Construct and return a Zero Keras functional CNN model.

    Returns:
        Initialized `zero_keras.Model` for `(batch_size, 4, 4, 1)` inputs.
    """
    with EagerExecutionScope(True):
        inputs = zero_keras.Input(shape=(4, 4, 1))
        conv = keras_layers.Conv2D(
            2,
            3,
            padding="same",
            kernel_initializer="ones",
            bias_initializer="zeros",
        )
        bn = keras_layers.BatchNormalization(epsilon=1e-5)
        relu = keras_layers.ReLU()
        flatten = keras_layers.Flatten()
        dense = keras_layers.Dense(
            2,
            kernel_initializer="ones",
            bias_initializer="zeros",
        )
        x = conv(inputs)
        x = bn(x)
        x = relu(x)
        x = flatten(x)
        outputs = dense(x)
        model = zero_keras.Model(inputs=inputs, outputs=outputs)
        _ = model(zero_keras.ops.ones((1, 4, 4, 1)))
        assign_keras_var(dense.kernel, zero_keras.ops.full((32, 2), 0.25))
        assign_keras_var(dense.bias, zero_keras.ops.zeros((2,)))
        return model


def get_native_keras_cnn() -> zero_keras.Model:
    """Construct and return the reference Keras functional CNN model.

    Returns:
        Initialized reference `zero_keras.Model`.
    """
    return get_zero_keras_cnn()


class ZeroTensorFlowCNN(ztf.Module):
    """Zero TensorFlow 2-D CNN (`Conv2D -> BatchNorm -> ReLU -> Flatten -> Linear`).

    Attributes:
        filters: Convolution filter variable of shape `(3, 3, 1, 2)`.
        conv_bias: Convolution channel bias variable of shape `(2,)`.
        bn_gamma: BatchNorm scale variable of shape `(2,)`.
        bn_beta: BatchNorm offset variable of shape `(2,)`.
        bn_mean: BatchNorm running mean tensor of shape `(2,)`.
        bn_var: BatchNorm running variance tensor of shape `(2,)`.
        bn_eps: BatchNorm variance stabilization epsilon.
        w_fc: Fully-connected weight variable of shape `(32, 2)`.
        b_fc: Fully-connected bias variable of shape `(2,)`.
    """

    def __init__(self, name: str | None = None) -> None:
        """Initialize the Zero TensorFlow CNN variables.

        Args:
            name: Optional module name.
        """
        with EagerExecutionScope(True):
            super().__init__(name=name)
            self.filters = ztf.Variable(ztf.ones((3, 3, 1, 2)) * 0.1)
            self.conv_bias = ztf.Variable(ztf.zeros((2,)))
            self.bn_gamma = ztf.Variable(ztf.ones((2,)))
            self.bn_beta = ztf.Variable(ztf.zeros((2,)))
            self.bn_mean: TfTensor = ztf.zeros((2,))
            self.bn_var: TfTensor = ztf.ones((2,))
            self.bn_eps: float = 1e-5
            self.w_fc = ztf.Variable(ztf.ones((32, 2)) * 0.25)
            self.b_fc = ztf.Variable(ztf.zeros((2,)))

    def __call__(self, x: TfTensor, is_training: bool = False) -> TfTensor:
        """Execute the forward pass of the Zero TensorFlow CNN in Eager or AoT mode.

        Args:
            x: Input `TfTensor` of shape `(batch_size, 4, 4, 1)`.
            is_training: If `True`, normalize across batch and spatial axes `(0, 1, 2)`;
                if `False`, normalize using `(bn_mean, bn_var)`.

        Returns:
            Output `TfTensor` of shape `(batch_size, 2)`.
        """
        batch_size = x.shape[0]
        h = (
            ztf.nn.conv2d(x, self.filters, strides=[1, 1, 1, 1], padding="SAME")
            + self.conv_bias
        )
        if is_training:
            mean = ztf.reduce_mean(h, axis=[0, 1, 2], keepdims=True)
            diff = h - mean
            var = ztf.reduce_mean(diff * diff, axis=[0, 1, 2], keepdims=True)
            h = (diff / ztf.sqrt(var + self.bn_eps)) * self.bn_gamma + self.bn_beta
        else:
            diff_eval = h - self.bn_mean
            h = (
                diff_eval / ztf.sqrt(self.bn_var + self.bn_eps)
            ) * self.bn_gamma + self.bn_beta
        h = ztf.nn.relu(h)
        h_flat = ztf.reshape(h, (batch_size, 32))
        out: TfTensor = ztf.matmul(h_flat, self.w_fc) + self.b_fc
        return out


def get_zero_tensorflow_cnn() -> ZeroTensorFlowCNN:
    """Construct and return a `ZeroTensorFlowCNN` instance.

    Returns:
        Initialized `ZeroTensorFlowCNN` model.
    """
    with EagerExecutionScope(True):
        return ZeroTensorFlowCNN()


# -----------------------------------------------------------------------------
# JAX (Pure — spatial `lax.conv_general_dilated`)
# -----------------------------------------------------------------------------
def _jax_spatial_conv2d_same(
    x: JaxArray,
    kernel: JaxArray,
    bias: JaxArray,
) -> JaxArray:
    """Apply `3x3` `SAME`-padded spatial 2-D convolution via `lax.conv_general_dilated`.

    Args:
        x: Input `JaxArray` of shape `(batch, 4, 4, 1)` (`NHWC`).
        kernel: Convolution filter `JaxArray` of shape `(3, 3, 1, 2)` (`HWIO`).
        bias: Channel bias `JaxArray` of shape `(2,)`.

    Returns:
        Convolved `JaxArray` of shape `(batch, 4, 4, 2)` (`ConvGeneralDilated` IR).
    """
    conv_out = as_jax(
        jlax.conv_general_dilated(
            x,
            kernel,
            window_strides=(1, 1),
            padding="SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
    )
    return conv_out + bias


def get_zero_jax_cnn() -> JaxModelPair:
    """Return Zero JAX CNN initializer and spatial `conv_general_dilated` forward fn.

    Returns:
        Tuple `(init_params, forward)` for the functional JAX CNN.
    """

    def init_params(key: JaxArray) -> ParamDict:
        """Initialize functional parameters for the Zero JAX CNN.

        Args:
            key: PRNG key array.

        Returns:
            Dictionary of initialized convolution, batch-norm, and dense parameters.
        """
        with EagerExecutionScope(True):
            split_keys = as_jax(random.split(key))
            k1 = split_keys[0]
            k2 = split_keys[1]
            s1 = int(scalar_float(k1[1]))
            s2 = int(scalar_float(k2[1]))
            return {
                "w1": generate_random_tensor((3, 3, 1, 2), seed=s1),
                "b1": as_jax(jnp.zeros((2,))),
                "w2": generate_random_tensor((32, 2), seed=s2),
                "b2": as_jax(jnp.zeros((2,))),
                "bn_gamma": as_jax(jnp.ones((2,))),
                "bn_beta": as_jax(jnp.zeros((2,))),
                "bn_mean": as_jax(jnp.zeros((2,))),
                "bn_var": as_jax(jnp.ones((2,))),
            }

    def forward(
        params: ParamDict,
        x: JaxArray,
        is_training: bool = True,
    ) -> JaxArray:
        """Compute the 2-D spatial convolution forward pass of the pure JAX CNN.

        Args:
            params: Parameter dictionary produced by `init_params`.
            x: Input array of shape `(batch_size, 4, 4, 1)`.
            is_training: Whether batch statistics are computed from the current batch.

        Returns:
            Output array of shape `(batch_size, 2)`.
        """
        batch = int(x.shape[0]) if isinstance(x.shape[0], int) else 1
        conv_2d: JaxArray = _jax_spatial_conv2d_same(x, params["w1"], params["b1"])
        if is_training:
            mean: JaxArray = conv_2d.mean(axis=(0, 1, 2))
            var: JaxArray = conv_2d.var(axis=(0, 1, 2))
        else:
            mean = params.get("bn_mean", as_jax(jnp.zeros((2,))))
            var = params.get("bn_var", as_jax(jnp.ones((2,))))
        h_norm: JaxArray = (conv_2d - mean) / as_jax(jnp.sqrt(var + 1e-5))
        h_scaled: JaxArray = h_norm * params["bn_gamma"] + params["bn_beta"]
        h_act: JaxArray = as_jax(zero_jax.nn.relu(h_scaled)).reshape((batch, 32))
        out: JaxArray = h_act.dot(params["w2"]) + params["b2"]
        return out

    return init_params, forward


def get_native_jax_cnn() -> JaxModelPair:
    """Return reference JAX CNN parameter initializer and forward function.

    Returns:
        Tuple `(init_params, forward)` for the reference functional JAX CNN.
    """
    return get_zero_jax_cnn()


# -----------------------------------------------------------------------------
# Flax (NNX & Real `zero_flax.linen.Module`)
# -----------------------------------------------------------------------------
class ZeroFlaxNNXCNN(nnx.Module):
    """Zero Flax NNX CNN architecture.

    Attributes:
        conv1: 2-D spatial convolution from 1 to 2 channels with `(3, 3)` kernel.
        bn: Batch normalization over 2 channels.
        fc: Output linear projection from 32 flattened features to 2 classes.
    """

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Initialize the Zero Flax NNX CNN.

        Args:
            rngs: Flax NNX random number generator streams.
        """
        with EagerExecutionScope(True):
            super().__init__()
            self.conv1 = self.register_child(
                "conv1",
                nnx.Conv(
                    1,
                    2,
                    kernel_size=(3, 3),
                    padding="SAME",
                    kernel_init=flax_ones_init,
                    rngs=rngs,
                ),
            )
            self.bn = self.register_child(
                "bn",
                nnx.BatchNorm(
                    2,
                    use_running_average=False,
                    epsilon=1e-5,
                    rngs=rngs,
                ),
            )
            self.fc = self.register_child(
                "fc",
                nnx.Linear(
                    32,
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
        """Run the forward pass of the Zero Flax NNX CNN in Eager or AoT mode.

        Args:
            x: Input `JaxArray` of shape `(batch_size, 4, 4, 1)`.
            use_running_average: Optional override controlling BatchNorm running stats.

        Returns:
            Output `JaxArray` of shape `(batch_size, 2)`.
        """
        eff_running = (
            bool(self.bn.use_running_average)
            if use_running_average is None
            else use_running_average
        )
        batch = int(x.shape[0]) if isinstance(x.shape[0], int) else 1
        h = self.conv1(x)
        h = self.bn(h, use_running_average=eff_running)
        h_act = as_jax(nnx.relu(h))
        h_flat: JaxArray = h_act.reshape((batch, 32))
        out: JaxArray = self.fc(h_flat)
        return out


class ZeroFlaxLinenCNN(linen.Module):
    """Stateless `zero_flax.linen.Module` CNN (`Conv -> BatchNorm -> relu -> Dense`).

    Attributes:
        out_channels: Number of convolution output channels.
        num_classes: Number of output classes.
        use_running_average: Default BatchNorm running-statistics flag.
    """

    out_channels: int = 2
    num_classes: int = 2
    use_running_average: bool = False

    def __init__(
        self,
        out_channels: int = 2,
        num_classes: int = 2,
        use_running_average: bool = False,
        name: str | None = None,
    ) -> None:
        """Initialize the stateless Linen CNN module.

        Args:
            out_channels: Number of convolution output channels.
            num_classes: Number of output classes.
            use_running_average: Default BatchNorm running-statistics flag.
            name: Optional module scope name.
        """
        super().__init__(name=name)
        self.out_channels = out_channels
        self.num_classes = num_classes
        self.use_running_average = use_running_average

    @linen.compact
    def __call__(
        self,
        x: JaxArray,
        use_running_average: bool | None = None,
    ) -> JaxArray:
        """Apply `linen.Conv`, `linen.BatchNorm`, `linen.relu`, and `linen.Dense`.

        Args:
            x: Input `JaxArray` of shape `(batch, 4, 4, 1)`.
            use_running_average: Optional override for `self.use_running_average`.

        Returns:
            Output `JaxArray` of shape `(batch, 2)`.
        """
        eff_running = (
            self.use_running_average
            if use_running_average is None
            else use_running_average
        )
        batch = int(x.shape[0]) if isinstance(x.shape[0], int) else 1
        conv1 = linen.Conv(
            features=self.out_channels,
            kernel_size=(3, 3),
            padding="SAME",
            kernel_init=flax_ones_init,
            name="conv1",
        )
        bn = linen.BatchNorm(
            use_running_average=eff_running,
            epsilon=1e-5,
            name="bn",
        )
        fc = linen.Dense(
            features=self.num_classes,
            kernel_init=flax_ones_init,
            name="fc",
        )
        h = conv1(x)
        h = bn(h, use_running_average=eff_running)
        h_act = as_jax(linen.relu(h))
        h_flat = as_jax(jnp.reshape(h_act, (batch, 32)))
        return as_jax(fc(h_flat))


def _param_dict_to_linen_cnn_variables(params: ParamDict) -> FrozenDict:
    """Pack flat `ParamDict` CNN entries into a Linen `FrozenDict` variable collection.

    Args:
        params: Flat CNN parameter dictionary (`w1`, `b1`, `bn_scale`, `bn_bias`,
            `bn_mean`, `bn_var`, `w2`, `b2`).

    Returns:
        `FrozenDict` structured for `ZeroFlaxLinenCNN.apply` and `.bind`.
    """
    return freeze(
        {
            "params": {
                "conv1": {"kernel": params["w1"], "bias": params["b1"]},
                "bn": {"scale": params["bn_scale"], "bias": params["bn_bias"]},
                "fc": {"kernel": params["w2"], "bias": params["b2"]},
            },
            "batch_stats": {
                "bn": {"mean": params["bn_mean"], "var": params["bn_var"]},
            },
        }
    )


class ZeroFlaxLinenCNNAdapter:
    """Stateless `.init` / `.apply` adapter backed by real `ZeroFlaxLinenCNN`.

    Attributes:
        default_seed: Default integer seed used when called directly via `__call__`.
        linen_module: Underlying `ZeroFlaxLinenCNN` (`zero_flax.linen.Module`).
    """

    def __init__(self, default_seed: int = 0) -> None:
        """Initialize the Linen CNN adapter.

        Args:
            default_seed: Default seed used for direct `__call__` invocation.
        """
        with EagerExecutionScope(True):
            self.default_seed: int = default_seed
            self.linen_module: ZeroFlaxLinenCNN = ZeroFlaxLinenCNN()

    def init(self, key: JaxArray, x: JaxArray) -> ParamDict:
        """Initialize CNN parameters via `ZeroFlaxLinenCNN.init` and return `ParamDict`.

        Args:
            key: PRNG key array.
            x: Sample input array of shape `(batch_size, 4, 4, 1)`.

        Returns:
            Dictionary of initialized CNN parameter arrays (`w1`, `b1`, `bn_scale`,
            `bn_bias`, `bn_mean`, `bn_var`, `w2`, `b2`).
        """
        with EagerExecutionScope(True):
            variables = self.linen_module.init(key, x, use_running_average=True)
            return {
                "w1": extract_linen_leaf(
                    variables,
                    ("params", "conv1", "kernel"),
                    as_jax(jnp.ones((3, 3, 1, 2))),
                ),
                "b1": extract_linen_leaf(
                    variables, ("params", "conv1", "bias"), as_jax(jnp.zeros((2,)))
                ),
                "bn_scale": extract_linen_leaf(
                    variables, ("params", "bn", "scale"), as_jax(jnp.ones((2,)))
                ),
                "bn_bias": extract_linen_leaf(
                    variables, ("params", "bn", "bias"), as_jax(jnp.zeros((2,)))
                ),
                "bn_mean": extract_linen_leaf(
                    variables, ("batch_stats", "bn", "mean"), as_jax(jnp.zeros((2,)))
                ),
                "bn_var": extract_linen_leaf(
                    variables, ("batch_stats", "bn", "var"), as_jax(jnp.ones((2,)))
                ),
                "w2": extract_linen_leaf(
                    variables, ("params", "fc", "kernel"), as_jax(jnp.ones((32, 2)))
                ),
                "b2": extract_linen_leaf(
                    variables, ("params", "fc", "bias"), as_jax(jnp.zeros((2,)))
                ),
            }

    def apply(
        self,
        params: ParamDict,
        x: JaxArray,
        use_running_average: bool = False,
    ) -> JaxArray:
        """Statelessly apply `ZeroFlaxLinenCNN.apply` using explicit `params`.

        Args:
            params: Parameter dictionary returned by `init`.
            x: Input array of shape `(batch_size, 4, 4, 1)`.
            use_running_average: Whether to use running average in batch norm.

        Returns:
            Output array of shape `(batch_size, 2)`.
        """
        linen_vars = _param_dict_to_linen_cnn_variables(params)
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
        """Invoke the CNN forward pass with default seed parameters.

        Args:
            x: Input array of shape `(batch_size, 4, 4, 1)`.
            use_running_average: Whether to use running average in batch norm.

        Returns:
            Output array of shape `(batch_size, 2)`.
        """
        with EagerExecutionScope(True):
            key = as_jax(random.PRNGKey(self.default_seed))
            params = self.init(key, x)
        return self.apply(params, x, use_running_average=use_running_average)


def get_zero_flax_linen_cnn() -> ZeroFlaxLinenCNNAdapter:
    """Return a Linen-compatible Zero Flax CNN adapter.

    Returns:
        Initialized `ZeroFlaxLinenCNNAdapter`.
    """
    return ZeroFlaxLinenCNNAdapter()


def get_native_flax_linen_cnn() -> ZeroFlaxLinenCNNAdapter:
    """Return the reference Linen-compatible Flax CNN adapter.

    Returns:
        Initialized `ZeroFlaxLinenCNNAdapter`.
    """
    return get_zero_flax_linen_cnn()


def get_zero_flax_nnx_cnn() -> type[ZeroFlaxNNXCNN]:
    """Return the `ZeroFlaxNNXCNN` module class.

    Returns:
        The `ZeroFlaxNNXCNN` class accepting `rngs: nnx.Rngs`.
    """
    return ZeroFlaxNNXCNN


def get_native_flax_nnx_cnn() -> type[ZeroFlaxNNXCNN]:
    """Return the reference Flax NNX CNN module class.

    Returns:
        The `ZeroFlaxNNXCNN` class.
    """
    return get_zero_flax_nnx_cnn()


# -----------------------------------------------------------------------------
# MLX (NHWC activations, OHWI conv kernel)
# -----------------------------------------------------------------------------
class ZeroMlxCNN(mlx_nn.Module):
    """Zero MLX 2-D CNN with batch normalization, ReLU, and linear output head.

    Attributes:
        conv1: 2-D convolution from 1 to 2 channels with kernel size 3 and padding 1.
        bn: Batch normalization over 2 channels.
        fc: Output linear projection from 32 features to 2 classes.
    """

    def __init__(self) -> None:
        """Initialize the Zero MLX CNN with deterministic weights."""
        with EagerExecutionScope(True):
            super().__init__()
            self.conv1 = mlx_nn.Conv2d(1, 2, 3, padding=1)
            self.bn = mlx_nn.BatchNorm(2, eps=1e-5)
            self.fc = mlx_nn.Linear(32, 2)
            self.conv1.weight = zmx.full((2, 3, 3, 1), 0.1)
            self.conv1.bias = zmx.zeros((2,))
            self.fc.weight = zmx.full((2, 32), 0.25)
            self.fc.bias = zmx.zeros((2,))

    def __call__(self, x: MlxArray) -> MlxArray:
        """Execute the forward pass of the Zero MLX CNN in Eager or AoT mode.

        Args:
            x: Input `MlxArray` of shape `(batch_size, 4, 4, 1)`.

        Returns:
            Output `MlxArray` of shape `(batch_size, 2)`.
        """
        h = self.conv1(x)
        h = self.bn(h)
        h = mlx_nn.relu(h)
        h_flat = h.reshape((x.shape[0], 32))
        out: MlxArray = self.fc(h_flat)
        return out


def get_zero_mlx_cnn() -> ZeroMlxCNN:
    """Construct and return a `ZeroMlxCNN` instance.

    Returns:
        Initialized `ZeroMlxCNN` module.
    """
    with EagerExecutionScope(True):
        return ZeroMlxCNN()


def get_native_mlx_cnn() -> ZeroMlxCNN:
    """Construct and return the reference MLX CNN module.

    Returns:
        Initialized reference `ZeroMlxCNN` module.
    """
    return get_zero_mlx_cnn()


# -----------------------------------------------------------------------------
# Pax / Praxis (NHWC, HWIO conv kernel)
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class _PaxCnnSublayers:
    """Immutable product type bundling initialized Praxis CNN sublayers.

    Attributes:
        conv1: Praxis 2-D convolution layer.
        bn: Praxis batch normalization layer.
        relu: Praxis ReLU activation layer.
        fc: Praxis linear output layer.
    """

    conv1: PaxConv2D
    bn: PaxBatchNorm
    relu: PaxReLU
    fc: PaxLinear


class ZeroPaxCNN(BasePraxisLayer):
    """Zero Pax / Praxis CNN layer subclassing `BasePraxisLayer`.

    Attributes:
        filter_shape: 4-tuple `(height, width, in_channels, out_channels)`.
        flattened_dims: Flattened spatial-channel dimension before the linear head.
        output_dims: Number of output classes.
        eval_mode: Whether BatchNorm uses running statistics (`force_eval_mode`).
        conv1: Praxis 2-D convolution layer.
        bn: Praxis batch normalization layer.
        relu: Praxis ReLU activation layer.
        fc: Praxis linear output layer.
    """

    filter_shape: tuple[int, int, int, int] = (3, 3, 1, 2)
    flattened_dims: int = 32
    output_dims: int = 2
    eval_mode: bool = False
    conv1: PaxConv2D | None = None
    bn: PaxBatchNorm | None = None
    relu: PaxReLU | None = None
    fc: PaxLinear | None = None

    @property
    def is_setup(self) -> bool:
        """Return whether `setup` has been executed on this Praxis CNN.

        Returns:
            `True` once all four CNN sublayers are instantiated.
        """
        return self.conv1 is not None

    def _ensure_sublayers(self) -> _PaxCnnSublayers:
        """Return initialized `_PaxCnnSublayers` bundle, running `setup()` if needed.

        Returns:
            Concrete `_PaxCnnSublayers` record with all four Praxis sublayers.
        """
        if (
            self.conv1 is not None
            and self.bn is not None
            and self.relu is not None
            and self.fc is not None
        ):
            return _PaxCnnSublayers(
                conv1=self.conv1,
                bn=self.bn,
                relu=self.relu,
                fc=self.fc,
            )
        created = _PaxCnnSublayers(
            conv1=PaxConv2D(
                filter_shape=self.filter_shape,
                filter_stride=(1, 1),
                padding="SAME",
                bias=True,
            ),
            bn=PaxBatchNorm(
                dim=self.filter_shape[3],
                epsilon=1e-5,
                force_eval_mode=self.eval_mode,
            ),
            relu=PaxReLU(),
            fc=PaxLinear(
                input_dims=self.flattened_dims,
                output_dims=self.output_dims,
            ),
        )
        self.conv1 = created.conv1
        self.bn = created.bn
        self.relu = created.relu
        self.fc = created.fc
        self._is_setup = True
        self._sync_declared_sublayers()
        return created

    def setup(self) -> None:
        """Configure the Praxis sublayers for the CNN."""
        _ = self._ensure_sublayers()

    def __call__(
        self,
        inputs: PaxTensorOrScalar,
        *args: PaxTensorOrScalar,
        **kwargs: PaxTensorOrScalar,
    ) -> PaxTensor:
        """Run the forward pass of the Zero Pax CNN in Eager or AoT mode.

        Args:
            inputs: Input `PaxTensor` of shape `(batch_size, 4, 4, 1)`.
            *args: Unused additional positional operands.
            **kwargs: Unused additional keyword operands.

        Returns:
            Output `PaxTensor` of shape `(batch_size, 2)`.
        """
        _ = args, kwargs
        sub = self._ensure_sublayers()
        x_t = self._to_tensor(inputs)
        b_fc = self.get_variable("b_fc", (self.output_dims,))
        h = sub.conv1(x_t)
        h = sub.bn(h)
        h = sub.relu(h)
        h_flat = h.reshape((x_t.shape[0], self.flattened_dims))
        out: PaxTensor = sub.fc(h_flat) + b_fc
        return out


def get_zero_pax_cnn() -> ZeroPaxCNN:
    """Construct and return a `ZeroPaxCNN` layer.

    Returns:
        Initialized `ZeroPaxCNN` Praxis layer.
    """
    with EagerExecutionScope(True):
        layer = ZeroPaxCNN()
        layer.setup()
        return layer


def get_native_pax_cnn() -> ZeroPaxCNN:
    """Construct and return the reference Pax CNN layer.

    Returns:
        Initialized reference `ZeroPaxCNN` Praxis layer.
    """
    return get_zero_pax_cnn()


get_pytorch_cnn = get_native_pytorch_cnn
get_flax_cnn = get_native_flax_linen_cnn
get_keras_cnn = get_native_keras_cnn


def _jax_to_pax_cnn(arr: JaxArray) -> PaxTensor:
    """Convert a `JaxArray` into a `PaxTensor` via `ZERO_PAX_TENSOR_ISO`.

    Args:
        arr: Source `JaxArray`.

    Returns:
        Zero-copy wrapped `PaxTensor`.
    """
    _ = ZERO_PAX_TENSOR_ISO
    return PaxTensor.from_compiler_tensor(to_compiler_tensor(arr))


def _jax_to_keras_cnn(arr: JaxArray) -> KerasTensor:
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


def _build_jax_pure_cnn_module(weights: CanonicalCnnWeights) -> PurePyTreeModule:
    """Build a `PurePyTreeModule` wrapping pure `zero_jax` spatial CNN forward pass.

    Args:
        weights: Canonical CNN weight bundle.

    Returns:
        `PurePyTreeModule` ready for `ZERO_JAX_DIALECT_CONTRACT` AoT tracing.
    """
    _, fwd_fn = get_zero_jax_cnn()
    params_tree: dict[str, SwitcherooTensor] = {
        "w1": to_compiler_tensor(weights.conv_w),
        "b1": to_compiler_tensor(weights.conv_b),
        "bn_gamma": to_compiler_tensor(weights.bn_scale),
        "bn_beta": to_compiler_tensor(weights.bn_bias),
        "bn_mean": to_compiler_tensor(weights.bn_mean),
        "bn_var": to_compiler_tensor(weights.bn_var),
        "w2": to_compiler_tensor(weights.fc_w),
        "b2": to_compiler_tensor(weights.fc_b),
    }

    def pure_forward(
        p_tree: TensorTree,
        b_tree: TensorTree,
        inputs: tuple[SwitcherooTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute pure `zero_jax` spatial CNN forward pass on compiler `Tensor` trees.

        Args:
            p_tree: Mapping of CNN parameter `SwitcherooTensor` leaves.
            b_tree: Non-trainable buffer `TensorTree`.
            inputs: Single-element input tuple `(x_nhwc_tensor,)`.

        Returns:
            `Ok((output_tensor, b_tree))` or `Err(InvariantViolationFault)`.
        """
        if not isinstance(p_tree, Mapping) or len(inputs) == 0:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_zoo.cnn.jax",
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


def build_canonical_cnn_specs(
    seed: int = 42,
) -> dict[FrontendDialectId, ZooWorkloadDialectSpec]:
    """Build 8-dialect dual-mode (Eager + AoT) CNN specs with `NCHW <-> NHWC` parity.

    Applies layout-aware input transposition (`NHWC -> NCHW`), conv kernel permutation
    (`HWIO -> OIHW` for PyTorch, `HWIO -> OHWI` for MLX), and dense-head column
    permutation (`permute_nhwc_flatten_fc_to_nchw`) so all 8 dialects match exactly.

    Args:
        seed: Deterministic integer seed for weights and `(4, 4, 4, 1)` image batch.

    Returns:
        Mapping from each `FrontendDialectId` to its `ZooWorkloadDialectSpec`.
    """
    with EagerExecutionScope(True):
        weights = build_canonical_cnn_weights(seed=seed)
        x_nhwc = generate_random_tensor((4, 4, 4, 1), seed=seed + 100)
        x_nchw = permute_nhwc_to_nchw(x_nhwc)
        x_nhwc_sw = to_compiler_tensor(x_nhwc)
        x_nchw_sw = to_compiler_tensor(x_nchw)

        # 1. Flax NNX (NHWC, HWIO)
        nnx_model = ZeroFlaxNNXCNN(rngs=nnx.Rngs(seed))
        nnx_model.bn.use_running_average = True
        nnx_model.conv1.kernel.value = weights.conv_w
        nnx_cb = raise_on_zoo_err(
            require_initialized(nnx_model.conv1.bias, "nnx.conv1.bias")
        )
        nnx_cb.value = weights.conv_b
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
        nnx_model.fc.kernel.value = weights.fc_w
        nnx_fb = raise_on_zoo_err(require_initialized(nnx_model.fc.bias, "nnx.fc.bias"))
        nnx_fb.value = weights.fc_b

        # 2. Flax Linen bound module (NHWC, HWIO)
        linen_mod = ZeroFlaxLinenCNN(use_running_average=True)
        linen_vars = _param_dict_to_linen_cnn_variables(
            {
                "w1": weights.conv_w,
                "b1": weights.conv_b,
                "bn_scale": weights.bn_scale,
                "bn_bias": weights.bn_bias,
                "bn_mean": weights.bn_mean,
                "bn_var": weights.bn_var,
                "w2": weights.fc_w,
                "b2": weights.fc_b,
            }
        )
        linen_bound = linen_mod.bind(linen_vars)

        # 3. Pax / Praxis (NHWC, HWIO)
        pax_model = ZeroPaxCNN(eval_mode=True)
        pax_model.setup()
        x_pax = _jax_to_pax_cnn(x_nhwc)
        _ = pax_model(x_pax)
        pax_sub = pax_model._ensure_sublayers()
        pax_sub.conv1.register_parameter("w", _jax_to_pax_cnn(weights.conv_w))
        pax_sub.conv1.register_parameter("b", _jax_to_pax_cnn(weights.conv_b))
        pax_sub.bn.register_parameter("gamma", _jax_to_pax_cnn(weights.bn_scale - 1.0))
        pax_sub.bn.register_parameter("beta", _jax_to_pax_cnn(weights.bn_bias))
        pax_sub.bn.register_buffer("moving_mean", _jax_to_pax_cnn(weights.bn_mean))
        pax_sub.bn.register_buffer("moving_variance", _jax_to_pax_cnn(weights.bn_var))
        pax_sub.fc.register_parameter("w", _jax_to_pax_cnn(weights.fc_w))
        pax_model.register_parameter("b_fc", _jax_to_pax_cnn(weights.fc_b))

        # 4. Pure JAX (NHWC, HWIO)
        _, jax_fwd = get_zero_jax_cnn()
        jax_params: ParamDict = {
            "w1": weights.conv_w,
            "b1": weights.conv_b,
            "bn_gamma": weights.bn_scale,
            "bn_beta": weights.bn_bias,
            "bn_mean": weights.bn_mean,
            "bn_var": weights.bn_var,
            "w2": weights.fc_w,
            "b2": weights.fc_b,
        }
        jax_pure_mod = _build_jax_pure_cnn_module(weights)

        # 5. Keras (NHWC, HWIO)
        k_conv = keras_layers.Conv2D(2, 3, padding="same")
        k_bn = keras_layers.BatchNormalization(epsilon=1e-5)
        k_relu = keras_layers.ReLU()
        k_flat = keras_layers.Flatten()
        k_fc = keras_layers.Dense(2)
        keras_model = zero_keras.Sequential([k_conv, k_bn, k_relu, k_flat, k_fc])
        x_keras = _jax_to_keras_cnn(x_nhwc)
        _ = keras_model(x_keras, training=False)
        assign_keras_var(k_conv.kernel, _jax_to_keras_cnn(weights.conv_w))
        assign_keras_var(k_conv.bias, _jax_to_keras_cnn(weights.conv_b))
        assign_keras_var(k_bn.gamma, _jax_to_keras_cnn(weights.bn_scale))
        assign_keras_var(k_bn.beta, _jax_to_keras_cnn(weights.bn_bias))
        assign_keras_var(k_bn.moving_mean, _jax_to_keras_cnn(weights.bn_mean))
        assign_keras_var(k_bn.moving_variance, _jax_to_keras_cnn(weights.bn_var))
        assign_keras_var(k_fc.kernel, _jax_to_keras_cnn(weights.fc_w))
        assign_keras_var(k_fc.bias, _jax_to_keras_cnn(weights.fc_b))

        # 6. MLX (NHWC activations, OHWI conv kernel, (out, in) Linear)
        mlx_model = ZeroMlxCNN()
        mlx_model.eval()
        mlx_model.conv1.weight = MlxArray(
            to_compiler_tensor(permute_hwio_to_ohwi(weights.conv_w))
        )
        mlx_model.conv1.bias = MlxArray(to_compiler_tensor(weights.conv_b))
        mlx_model.bn.weight = MlxArray(to_compiler_tensor(weights.bn_scale))
        mlx_model.bn.bias = MlxArray(to_compiler_tensor(weights.bn_bias))
        mlx_model.bn.running_mean = MlxArray(to_compiler_tensor(weights.bn_mean))
        mlx_model.bn.running_var = MlxArray(to_compiler_tensor(weights.bn_var))
        mlx_model.fc.weight = MlxArray(
            to_compiler_tensor(as_jax(jnp.transpose(weights.fc_w)))
        )
        mlx_model.fc.bias = MlxArray(to_compiler_tensor(weights.fc_b))
        x_mlx = MlxArray(x_nhwc_sw)

        # 7. PyTorch (NCHW activations, OIHW kernel, NCHW-flattened (out, in) Linear)
        torch_model = ZeroPyTorchCNN()
        torch_model.eval()
        pt_cw = raise_on_zoo_err(
            require_initialized(torch_model.conv1.weight, "pt.conv1.weight")
        )
        pt_cb = raise_on_zoo_err(
            require_initialized(torch_model.conv1.bias, "pt.conv1.bias")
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
        pt_fw = raise_on_zoo_err(
            require_initialized(torch_model.fc.weight, "pt.fc.weight")
        )
        pt_fb = raise_on_zoo_err(require_initialized(torch_model.fc.bias, "pt.fc.bias"))
        pt_cw.copy_(
            TorchTensor(to_compiler_tensor(permute_hwio_to_oihw(weights.conv_w)))
        )
        pt_cb.copy_(TorchTensor(to_compiler_tensor(weights.conv_b)))
        pt_bn_w.copy_(TorchTensor(to_compiler_tensor(weights.bn_scale)))
        pt_bn_b.copy_(TorchTensor(to_compiler_tensor(weights.bn_bias)))
        pt_bn_rm.copy_(TorchTensor(to_compiler_tensor(weights.bn_mean)))
        pt_bn_rv.copy_(TorchTensor(to_compiler_tensor(weights.bn_var)))
        pt_fc_nchw = permute_nhwc_flatten_fc_to_nchw(
            weights.fc_w,
            height=4,
            width=4,
            channels=2,
        )
        pt_fw.copy_(TorchTensor(to_compiler_tensor(pt_fc_nchw)))
        pt_fb.copy_(TorchTensor(to_compiler_tensor(weights.fc_b)))
        x_torch = TorchTensor(x_nchw_sw)

        # 8. TensorFlow (NHWC, HWIO)
        tf_model = ZeroTensorFlowCNN()
        tf_model.filters.assign(wrap_tf_tensor(to_compiler_tensor(weights.conv_w)))
        tf_model.conv_bias.assign(wrap_tf_tensor(to_compiler_tensor(weights.conv_b)))
        tf_model.bn_gamma.assign(wrap_tf_tensor(to_compiler_tensor(weights.bn_scale)))
        tf_model.bn_beta.assign(wrap_tf_tensor(to_compiler_tensor(weights.bn_bias)))
        tf_model.bn_mean = wrap_tf_tensor(to_compiler_tensor(weights.bn_mean))
        tf_model.bn_var = wrap_tf_tensor(to_compiler_tensor(weights.bn_var))
        tf_model.bn_eps = 1e-5
        tf_model.w_fc.assign(wrap_tf_tensor(to_compiler_tensor(weights.fc_w)))
        tf_model.b_fc.assign(wrap_tf_tensor(to_compiler_tensor(weights.fc_b)))
        x_tf = wrap_tf_tensor(x_nhwc_sw)

    def _run_nnx() -> JaxArray:
        """Execute Flax NNX CNN eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return nnx_model(x_nhwc, use_running_average=True)

    def _trace_nnx() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace Flax NNX CNN to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_nnx()
        return trace_module_with_dialect_contract(
            ZERO_FLAX_DIALECT_CONTRACT,
            nnx_model,
            (x_nhwc_sw,),
            ref,
            "cnn",
            "flax_nnx",
        )

    def _run_linen() -> JaxArray:
        """Execute bound Flax Linen CNN eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return as_jax(linen_bound(x_nhwc))

    def _trace_linen() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace bound Flax Linen CNN to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_linen()
        return trace_module_with_dialect_contract(
            ZERO_FLAX_DIALECT_CONTRACT,
            linen_bound,
            (x_nhwc_sw,),
            ref,
            "cnn",
            "flax_linen",
        )

    def _run_pax() -> JaxArray:
        """Execute Praxis CNN eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return to_jax_array(pax_model(x_pax))

    def _trace_pax() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace Praxis CNN to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_pax()
        return trace_module_with_dialect_contract(
            ZERO_PAX_DIALECT_CONTRACT,
            pax_model,
            (x_nhwc_sw,),
            ref,
            "cnn",
            "zero_pax",
        )

    def _run_jax() -> JaxArray:
        """Execute pure `zero_jax` CNN eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return jax_fwd(jax_params, x_nhwc, is_training=False)

    def _trace_jax() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace pure `zero_jax` CNN to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_jax()
        return trace_module_with_dialect_contract(
            ZERO_JAX_DIALECT_CONTRACT,
            jax_pure_mod,
            (x_nhwc_sw,),
            ref,
            "cnn",
            "zero_jax",
        )

    def _run_keras() -> JaxArray:
        """Execute `zero_keras` CNN eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return to_jax_array(keras_model(x_keras, training=False))

    def _trace_keras() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_keras` CNN to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_keras()
        return trace_module_with_dialect_contract(
            KERAS_FRONTEND_CONTRACT,
            keras_model,
            (x_nhwc_sw,),
            ref,
            "cnn",
            "zero_keras",
        )

    def _run_mlx() -> JaxArray:
        """Execute `zero_mlx` CNN eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return to_jax_array(mlx_model(x_mlx))

    def _trace_mlx() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_mlx` CNN to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_mlx()
        return trace_module_with_dialect_contract(
            ZERO_MLX_DIALECT_CONTRACT,
            mlx_model,
            (x_nhwc_sw,),
            ref,
            "cnn",
            "zero_mlx",
        )

    def _run_torch() -> JaxArray:
        """Execute `zero_torch` (`NCHW`) CNN eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return to_jax_array(torch_model(x_torch))

    def _trace_torch() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_torch` (`NCHW`) CNN to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_torch()
        return trace_module_with_dialect_contract(
            ZERO_TORCH_DIALECT_CONTRACT,
            torch_model,
            (x_nchw_sw,),
            ref,
            "cnn",
            "zero_torch",
        )

    def _run_tf() -> JaxArray:
        """Execute `zero_tensorflow` CNN eagerly and return `JaxArray`.

        Returns:
            Eager `JaxArray` output of shape `(4, 2)`.
        """
        return to_jax_array(tf_model(x_tf, is_training=False))

    def _trace_tf() -> Result[
        ZeroZooDomainError,
        tuple[LogicalGraph, dict[str, SwitcherooTensor], JaxArray],
    ]:
        """Trace `zero_tensorflow` CNN to AoT IR.

        Returns:
            `Ok((graph, bound_inputs, eager_ref))` or `Err(ZeroZooDomainError)`.
        """
        with EagerExecutionScope(True):
            ref = _run_tf()
        return trace_module_with_dialect_contract(
            TENSORFLOW_FRONTEND_CONTRACT,
            tf_model,
            (x_nhwc_sw,),
            ref,
            "cnn",
            "zero_tensorflow",
        )

    return {
        "flax_nnx": ZooWorkloadDialectSpec(
            workload="cnn",
            dialect="flax_nnx",
            eager_runner=_run_nnx,
            aot_tracer=_trace_nnx,
            semantic_contract=CNN_SEMANTIC_CONTRACT,
        ),
        "flax_linen": ZooWorkloadDialectSpec(
            workload="cnn",
            dialect="flax_linen",
            eager_runner=_run_linen,
            aot_tracer=_trace_linen,
            semantic_contract=CNN_SEMANTIC_CONTRACT,
        ),
        "zero_pax": ZooWorkloadDialectSpec(
            workload="cnn",
            dialect="zero_pax",
            eager_runner=_run_pax,
            aot_tracer=_trace_pax,
            semantic_contract=CNN_SEMANTIC_CONTRACT,
        ),
        "zero_jax": ZooWorkloadDialectSpec(
            workload="cnn",
            dialect="zero_jax",
            eager_runner=_run_jax,
            aot_tracer=_trace_jax,
            semantic_contract=CNN_SEMANTIC_CONTRACT,
        ),
        "zero_keras": ZooWorkloadDialectSpec(
            workload="cnn",
            dialect="zero_keras",
            eager_runner=_run_keras,
            aot_tracer=_trace_keras,
            semantic_contract=CNN_SEMANTIC_CONTRACT,
        ),
        "zero_mlx": ZooWorkloadDialectSpec(
            workload="cnn",
            dialect="zero_mlx",
            eager_runner=_run_mlx,
            aot_tracer=_trace_mlx,
            semantic_contract=CNN_SEMANTIC_CONTRACT,
        ),
        "zero_torch": ZooWorkloadDialectSpec(
            workload="cnn",
            dialect="zero_torch",
            eager_runner=_run_torch,
            aot_tracer=_trace_torch,
            semantic_contract=CNN_SEMANTIC_CONTRACT,
        ),
        "zero_tensorflow": ZooWorkloadDialectSpec(
            workload="cnn",
            dialect="zero_tensorflow",
            eager_runner=_run_tf,
            aot_tracer=_trace_tf,
            semantic_contract=CNN_SEMANTIC_CONTRACT,
        ),
    }


__all__ = [
    "CNN_SEMANTIC_CONTRACT",
    "CanonicalCnnWeights",
    "ZeroFlaxLinenCNN",
    "ZeroFlaxLinenCNNAdapter",
    "ZeroFlaxNNXCNN",
    "ZeroMlxCNN",
    "ZeroPaxCNN",
    "ZeroPyTorchCNN",
    "ZeroTensorFlowCNN",
    "build_canonical_cnn_specs",
    "build_canonical_cnn_weights",
    "get_flax_cnn",
    "get_keras_cnn",
    "get_native_flax_linen_cnn",
    "get_native_flax_nnx_cnn",
    "get_native_jax_cnn",
    "get_native_keras_cnn",
    "get_native_mlx_cnn",
    "get_native_pax_cnn",
    "get_native_pytorch_cnn",
    "get_pytorch_cnn",
    "get_zero_flax_linen_cnn",
    "get_zero_flax_nnx_cnn",
    "get_zero_jax_cnn",
    "get_zero_keras_cnn",
    "get_zero_mlx_cnn",
    "get_zero_pax_cnn",
    "get_zero_pytorch_cnn",
    "get_zero_tensorflow_cnn",
]
