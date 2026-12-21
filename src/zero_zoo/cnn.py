"""Canonical 8-dialect 2-D CNN (`Conv2D -> BatchNorm -> ReLU -> Linear`) zoo suite."""

from __future__ import annotations

import zero_jax
import zero_jax.numpy as jnp
import zero_keras
import zero_mlx as zmx
import zero_mlx.nn as mlx_nn
import zero_pax.ops as pax_ops
import zero_tensorflow as ztf
from ml_switcheroo_compiler.contracts.frontend_dialect import (
    permute_4d_activation,
)
from ml_switcheroo_compiler.serialization.codecs import FrozenTensorArchive
from ml_switcheroo_compiler.verification import (
    IrSemanticContract,
    build_seeded_tensor_archive,
    generate_seeded_tensor,
)
from ml_switcheroo_types import SpatialLayout
from zero_flax import linen, nnx
from zero_flax._algebra import (
    ZERO_FLAX_DIALECT_CONTRACT,
    hydrate_linen_variables_from_archive,
    hydrate_nnx_module_from_archive,
)
from zero_jax import lax as jlax
from zero_jax._algebra import (
    ZERO_JAX_DIALECT_CONTRACT,
    hydrate_jax_params_from_archive,
    wrap_jax_model_pair,
)
from zero_jax.numpy import ndarray as JaxArray
from zero_keras import layers as keras_layers
from zero_keras.contracts import (
    KERAS_FRONTEND_CONTRACT,
    hydrate_keras_layer_from_archive,
)
from zero_keras.core_layers import NestedTensorLike
from zero_keras.types import ConfigValue, TensorLike
from zero_mlx._contracts import (
    ZERO_MLX_DIALECT_CONTRACT,
    hydrate_mlx_module_from_archive,
)
from zero_mlx.array import array as MlxArray
from zero_pax._algebra import (
    ZERO_PAX_DIALECT_CONTRACT,
    hydrate_pax_layer_from_archive,
)
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.layers import BatchNorm as PaxBatchNorm
from zero_pax.praxis.layers import Bias as PaxBias
from zero_pax.praxis.layers import Conv2D as PaxConv2D
from zero_pax.praxis.layers import Linear as PaxLinear
from zero_pax.praxis.layers import ReLU as PaxReLU
from zero_pax.types import Tensor as PaxTensor
from zero_pax.types import TensorOrScalar as PaxTensorOrScalar
from zero_tensorflow.contracts import (
    TENSORFLOW_FRONTEND_CONTRACT,
    hydrate_tf_module_from_archive,
)
from zero_tensorflow.core_tensor import Tensor as TfTensor
from zero_torch import nn as torch_nn
from zero_torch._algebra import (
    ZERO_TORCH_DIALECT_CONTRACT,
    hydrate_torch_module_from_archive,
)
from zero_torch.tensor import Tensor as TorchTensor

from ._errors import unwrap_or_raise_compiler
from ._registry import DialectId, ZooDialectWorkload, ZooModelSuite, ZooWorkloadEntry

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

_CNN_WEIGHT_SPECS: dict[str, tuple[int, ...]] = {
    "conv_w": (3, 3, 1, 2),
    "conv_b": (2,),
    "bn_scale": (2,),
    "bn_bias": (2,),
    "bn_mean": (2,),
    "bn_var": (2,),
    "fc_w": (32, 2),
    "fc_b": (2,),
}


def build_cnn_archive(seed: int = 42) -> FrozenTensorArchive:
    """Build a deterministic `FrozenTensorArchive` (`HWIO` + `NHWC` head) for CNN.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Canonical `FrozenTensorArchive` with strictly positive `bn_var`.
    """
    base = build_seeded_tensor_archive(_CNN_WEIGHT_SPECS, seed=seed, scale=0.25)
    raw = dict(base.to_dict())
    raw["bn_scale"] = tuple(1.0 + v * 0.25 for v in raw["bn_scale"])
    raw["bn_var"] = tuple(0.8 + abs(v) for v in raw["bn_var"])
    return FrozenTensorArchive.from_dict(raw)


class ZeroFlaxNNXCNN(nnx.Module):
    """2-D CNN implemented in `zero_flax.nnx` (`NHWC`)."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Construct `ZeroFlaxNNXCNN` sublayers.

        Args:
            rngs: `nnx.Rngs` PRNG container.
        """
        super().__init__()
        self.conv = self.register_child(
            "conv",
            nnx.Conv(1, 2, kernel_size=(3, 3), padding="SAME", rngs=rngs),
        )
        self.bn = self.register_child(
            "bn",
            nnx.BatchNorm(2, epsilon=1e-5, use_running_average=True, rngs=rngs),
        )
        self.fc = self.register_child("fc", nnx.Linear(32, 2, rngs=rngs))

    def __call__(self, x: JaxArray) -> JaxArray:
        """Run eval-mode CNN forward pass on `(B, 4, 4, 1)` `NHWC` input `x`.

        Args:
            x: Input `JaxArray` of shape `(B, 4, 4, 1)`.

        Returns:
            Output logits `JaxArray` of shape `(B, 2)`.
        """
        batch = x.concrete_shape[0]
        h = zero_jax.nn.relu(self.bn(self.conv(x), use_running_average=True))
        return self.fc(jnp.reshape(h, (batch, 32)))


class ZeroFlaxLinenCNN(linen.Module):
    """2-D CNN implemented in `zero_flax.linen` (`NHWC`)."""

    @linen.compact
    def __call__(self, x: JaxArray) -> JaxArray:
        """Run eval-mode Linen CNN forward pass on `(B, 4, 4, 1)` input `x`.

        Args:
            x: Input `JaxArray` of shape `(B, 4, 4, 1)`.

        Returns:
            Output logits `JaxArray` of shape `(B, 2)`.
        """
        batch = x.concrete_shape[0]
        h = linen.Conv(features=2, kernel_size=(3, 3), padding="SAME", name="conv")(x)
        h = linen.BatchNorm(
            use_running_average=True,
            epsilon=1e-5,
            name="bn",
        )(h)
        h = zero_jax.nn.relu(h)
        return linen.Dense(2, name="fc")(jnp.reshape(h, (batch, 32)))


class ZeroPaxCNN(BasePraxisLayer):
    """2-D CNN implemented in `zero_pax.praxis` (`NHWC`)."""

    def setup(self) -> None:
        """Register eager Praxis conv, batch-norm, ReLU, and linear sublayers."""
        self.register_sublayer(
            "conv",
            PaxConv2D(
                filter_shape=(3, 3, 1, 2),
                filter_stride=(1, 1),
                padding="SAME",
                bias=True,
            ),
        )
        self.register_sublayer(
            "bn",
            PaxBatchNorm(dim=2, epsilon=1e-5, direct_scale=True, eval_mode=True),
        )
        self.register_sublayer("act", PaxReLU())
        self.register_sublayer("fc", PaxLinear(input_dims=32, output_dims=2))
        self.register_sublayer("fc_bias", PaxBias(dims=2))

    def __call__(
        self,
        inputs: PaxTensorOrScalar,
        *args: PaxTensorOrScalar,
        **kwargs: PaxTensorOrScalar,
    ) -> PaxTensor:
        """Run eval-mode Praxis CNN forward pass on `(B, 4, 4, 1)` `inputs`.

        Args:
            inputs: Input `PaxTensor` of shape `(B, 4, 4, 1)`.
            *args: Unused variadic positional Praxis arguments.
            **kwargs: Unused variadic keyword Praxis arguments.

        Returns:
            Output logits `PaxTensor` of shape `(B, 2)`.
        """
        _ = (args, kwargs)
        h = self.sublayers["conv"](inputs)
        batch = int(h.shape[0])
        h = self.sublayers["bn"](h)
        h = self.sublayers["act"](h)
        return self.sublayers["fc_bias"](
            self.sublayers["fc"](pax_ops.reshape(h, (batch, 32)))
        )


def _jax_cnn_forward(params: dict[str, JaxArray], x: JaxArray) -> JaxArray:
    """Pure functional `zero_jax` CNN forward pass on `(B, 4, 4, 1)` `NHWC` input `x`.

    Args:
        params: Unified parameter and buffer dictionary.
        x: Input `JaxArray` of shape `(B, 4, 4, 1)`.

    Returns:
        Output logits `JaxArray` of shape `(B, 2)`.
    """
    batch = x.concrete_shape[0]
    h = jlax.conv_general_dilated(
        x,
        params["conv_w"],
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    h = h + params["conv_b"]
    inv_std = jlax.rsqrt(params["bn_var"] + 1e-5)
    h_bn = (h - params["bn_mean"]) * inv_std * params["bn_scale"] + params["bn_bias"]
    flat = jnp.reshape(zero_jax.nn.relu(h_bn), (batch, 32))
    return jnp.matmul(flat, params["fc_w"]) + params["fc_b"]


class ZeroKerasCNN(keras_layers.Layer):
    """2-D CNN implemented in `zero_keras` (`NHWC`)."""

    def __init__(self) -> None:
        """Construct `ZeroKerasCNN` sublayers."""
        super().__init__(name="zero_keras_cnn")
        self.conv = keras_layers.Conv2D(2, kernel_size=3, padding="same", name="conv")
        self.bn = keras_layers.BatchNormalization(epsilon=1e-5, name="bn")
        self.act = keras_layers.ReLU(name="act")
        self.flatten = keras_layers.Flatten(name="flatten")
        self.fc = keras_layers.Dense(2, name="fc")

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run eval-mode Keras CNN forward pass on `(B, 4, 4, 1)` `inputs`.

        Args:
            inputs: Input tensor of shape `(B, 4, 4, 1)`.
            *args: Unused positional Keras arguments.
            **kwargs: Unused keyword Keras arguments.

        Returns:
            Output logits tensor of shape `(B, 2)`.
        """
        _ = (args, kwargs)
        h = self.act(self.bn(self.conv(inputs), training=False))
        return self.fc(self.flatten(h))


class ZeroMlxCNN(mlx_nn.Module):
    """2-D CNN implemented in `zero_mlx.nn` (`NHWC` activations, `OHWI` weights)."""

    def __init__(self) -> None:
        """Construct `ZeroMlxCNN` sublayers."""
        super().__init__()
        self.conv = mlx_nn.Conv2d(
            in_channels=1,
            out_channels=2,
            kernel_size=3,
            padding=1,
        )
        self.bn = mlx_nn.BatchNorm(2, eps=1e-5)
        self.fc = mlx_nn.Linear(32, 2)

    def __call__(self, x: MlxArray) -> MlxArray:
        """Run eval-mode MLX CNN forward pass on `(B, 4, 4, 1)` input `x`.

        Args:
            x: Input `MlxArray` of shape `(B, 4, 4, 1)`.

        Returns:
            Output logits `MlxArray` of shape `(B, 2)`.
        """
        batch = int(x.shape[0])
        h = mlx_nn.relu(self.bn(self.conv(x)))
        return self.fc(zmx.reshape(h, (batch, 32)))


class ZeroPyTorchCNN(torch_nn.Module):
    """2-D CNN implemented in `zero_torch.nn` (`NCHW` activations, `OIHW` weights)."""

    def __init__(self) -> None:
        """Construct `ZeroPyTorchCNN` sublayers."""
        super().__init__()
        self.conv = torch_nn.Conv2d(1, 2, kernel_size=3, padding=1)
        self.bn = torch_nn.BatchNorm2d(2, eps=1e-5)
        self.act = torch_nn.ReLU()
        self.fc = torch_nn.Linear(32, 2)

    def forward(self, x: TorchTensor) -> TorchTensor:
        """Run eval-mode PyTorch CNN forward pass on `(B, 1, 4, 4)` `NCHW` input `x`.

        Args:
            x: Input `TorchTensor` of shape `(B, 1, 4, 4)`.

        Returns:
            Output logits `TorchTensor` of shape `(B, 2)`.
        """
        batch = int(x.shape[0])
        h = self.act(self.bn(self.conv(x)))
        return self.fc(h.reshape((batch, 32)))


class ZeroTensorFlowCNN(ztf.Module):
    """2-D CNN implemented in `zero_tensorflow` using `ztf.keras.layers` (`NHWC`)."""

    def __init__(self) -> None:
        """Construct `ZeroTensorFlowCNN` with `TfTensor`-typed Keras layers."""
        super().__init__(name="zero_tf_cnn")
        self.conv = ztf.keras.layers.Conv2D(
            2, kernel_size=3, padding="same", name="conv"
        )
        self.bn = ztf.keras.layers.BatchNormalization(epsilon=1e-5, name="bn")
        self.act = ztf.keras.layers.ReLU(name="act")
        self.flatten = ztf.keras.layers.Flatten(name="flatten")
        self.fc = ztf.keras.layers.Dense(2, name="fc")

    def __call__(self, x: TfTensor) -> TfTensor:
        """Run eval-mode TensorFlow CNN forward pass on `(B, 4, 4, 1)` input `x`.

        Args:
            x: Input `TfTensor` of shape `(B, 4, 4, 1)`.

        Returns:
            Output logits `TfTensor` of shape `(B, 2)`.
        """
        h = self.act(self.bn(self.conv(x), training=False))
        return self.fc(self.flatten(h))


def build_cnn_suite(*, seed: int = 42) -> ZooModelSuite:
    """Build the 8-dialect `ZooModelSuite` for the canonical 2-D CNN workload.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Hydrated 8-dialect `ZooModelSuite` for `'cnn'`.
    """
    archive = build_cnn_archive(seed=seed)
    x_nhwc = generate_seeded_tensor((4, 4, 4, 1), seed=seed + 202, scale=0.4)
    x_nchw = permute_4d_activation(x_nhwc, SpatialLayout.NHWC, SpatialLayout.NCHW)

    nnx_mod = ZeroFlaxNNXCNN(rngs=nnx.Rngs(0))
    hydrate_nnx_module_from_archive(
        nnx_mod,
        archive,
        {
            "conv.kernel": "conv_w",
            "conv.bias": "conv_b",
            "bn.scale": "bn_scale",
            "bn.bias": "bn_bias",
            "bn.mean": "bn_mean",
            "bn.var": "bn_var",
            "fc.kernel": "fc_w",
            "fc.bias": "fc_b",
        },
    )

    linen_mod = ZeroFlaxLinenCNN()
    linen_vars = hydrate_linen_variables_from_archive(
        archive,
        {
            ("params", "conv", "kernel"): "conv_w",
            ("params", "conv", "bias"): "conv_b",
            ("params", "bn", "scale"): "bn_scale",
            ("params", "bn", "bias"): "bn_bias",
            ("batch_stats", "bn", "mean"): "bn_mean",
            ("batch_stats", "bn", "var"): "bn_var",
            ("params", "fc", "kernel"): "fc_w",
            ("params", "fc", "bias"): "fc_b",
        },
        shapes={
            ("params", "conv", "kernel"): (3, 3, 1, 2),
            ("params", "conv", "bias"): (2,),
            ("params", "bn", "scale"): (2,),
            ("params", "bn", "bias"): (2,),
            ("batch_stats", "bn", "mean"): (2,),
            ("batch_stats", "bn", "var"): (2,),
            ("params", "fc", "kernel"): (32, 2),
            ("params", "fc", "bias"): (2,),
        },
    )

    pax_mod = ZeroPaxCNN().eval()
    hydrate_pax_layer_from_archive(
        pax_mod,
        archive,
        {
            "conv/w": "conv_w",
            "conv/b": "conv_b",
            "bn/gamma": "bn_scale",
            "bn/beta": "bn_bias",
            "bn/moving_mean": "bn_mean",
            "bn/moving_variance": "bn_var",
            "fc/w": "fc_w",
            "fc_bias/b": "fc_b",
        },
    )

    jax_params = hydrate_jax_params_from_archive(archive, shapes=_CNN_WEIGHT_SPECS)
    jax_mod = wrap_jax_model_pair(
        jax_params,
        _jax_cnn_forward,
        buffer_keys=("bn_mean", "bn_var"),
    )

    keras_raw = ZeroKerasCNN()
    _ = keras_raw(zero_keras.ops.ones((4, 4, 4, 1)))
    keras_mod = unwrap_or_raise_compiler(
        hydrate_keras_layer_from_archive(
            keras_raw,
            archive,
            {
                "conv.kernel": "conv_w",
                "conv.bias": "conv_b",
                "bn.gamma": "bn_scale",
                "bn.beta": "bn_bias",
                "bn.moving_mean": "bn_mean",
                "bn.moving_variance": "bn_var",
                "fc.kernel": "fc_w",
                "fc.bias": "fc_b",
            },
        ),
        workload="cnn",
        dialect_or_backend="zero_keras",
    )

    mlx_raw = ZeroMlxCNN()
    mlx_raw.eval()
    mlx_mod = unwrap_or_raise_compiler(
        hydrate_mlx_module_from_archive(
            mlx_raw,
            archive,
            {
                "conv.weight": "conv_w",
                "conv.bias": "conv_b",
                "bn.weight": "bn_scale",
                "bn.bias": "bn_bias",
                "bn.running_mean": "bn_mean",
                "bn.running_var": "bn_var",
                "fc.weight": "fc_w",
                "fc.bias": "fc_b",
            },
            transpose_linear=("fc.weight",),
            permute_conv_hwio_to_ohwi=("conv.weight",),
        ),
        workload="cnn",
        dialect_or_backend="zero_mlx",
    )
    mlx_mod.eval()

    torch_raw = ZeroPyTorchCNN()
    torch_raw.eval()
    torch_mod = unwrap_or_raise_compiler(
        hydrate_torch_module_from_archive(
            torch_raw,
            archive,
            {
                "conv.weight": "conv_w",
                "conv.bias": "conv_b",
                "bn.weight": "bn_scale",
                "bn.bias": "bn_bias",
                "bn.running_mean": "bn_mean",
                "bn.running_var": "bn_var",
                "fc.weight": "fc_w",
                "fc.bias": "fc_b",
            },
            transpose_linear=("fc_w",),
            permute_conv_hwio_to_oihw=("conv_w",),
            flatten_nhwc_to_nchw_linear={"fc.weight": (4, 4, 2)},
        ),
        workload="cnn",
        dialect_or_backend="zero_torch",
    )
    torch_mod.eval()

    tf_raw = ZeroTensorFlowCNN()
    _ = tf_raw(ztf.ones((4, 4, 4, 1)))
    tf_mod = unwrap_or_raise_compiler(
        hydrate_tf_module_from_archive(
            tf_raw,
            archive,
            {
                "conv.kernel": "conv_w",
                "conv.bias": "conv_b",
                "bn.gamma": "bn_scale",
                "bn.beta": "bn_bias",
                "bn.moving_mean": "bn_mean",
                "bn.moving_variance": "bn_var",
                "fc.kernel": "fc_w",
                "fc.bias": "fc_b",
            },
        ),
        workload="cnn",
        dialect_or_backend="zero_tensorflow",
    )

    dialects: dict[DialectId, ZooWorkloadEntry] = {
        "flax_nnx": ZooDialectWorkload(
            "cnn",
            "flax_nnx",
            ZERO_FLAX_DIALECT_CONTRACT,
            nnx_mod,
            (x_nhwc,),
            SpatialLayout.NHWC,
            CNN_SEMANTIC_CONTRACT,
        ),
        "flax_linen": ZooDialectWorkload(
            "cnn",
            "flax_linen",
            ZERO_FLAX_DIALECT_CONTRACT,
            (linen_mod, linen_vars),
            (x_nhwc,),
            SpatialLayout.NHWC,
            CNN_SEMANTIC_CONTRACT,
        ),
        "zero_pax": ZooDialectWorkload(
            "cnn",
            "zero_pax",
            ZERO_PAX_DIALECT_CONTRACT,
            pax_mod,
            (x_nhwc,),
            SpatialLayout.NHWC,
            CNN_SEMANTIC_CONTRACT,
        ),
        "zero_jax": ZooDialectWorkload(
            "cnn",
            "zero_jax",
            ZERO_JAX_DIALECT_CONTRACT,
            jax_mod,
            (x_nhwc,),
            SpatialLayout.NHWC,
            CNN_SEMANTIC_CONTRACT,
        ),
        "zero_keras": ZooDialectWorkload(
            "cnn",
            "zero_keras",
            KERAS_FRONTEND_CONTRACT,
            keras_mod,
            (x_nhwc,),
            SpatialLayout.NHWC,
            CNN_SEMANTIC_CONTRACT,
        ),
        "zero_mlx": ZooDialectWorkload(
            "cnn",
            "zero_mlx",
            ZERO_MLX_DIALECT_CONTRACT,
            mlx_mod,
            (x_nhwc,),
            SpatialLayout.NHWC,
            CNN_SEMANTIC_CONTRACT,
        ),
        "zero_torch": ZooDialectWorkload(
            "cnn",
            "zero_torch",
            ZERO_TORCH_DIALECT_CONTRACT,
            torch_mod,
            (x_nchw,),
            SpatialLayout.NHWC,
            CNN_SEMANTIC_CONTRACT,
        ),
        "zero_tensorflow": ZooDialectWorkload(
            "cnn",
            "zero_tensorflow",
            TENSORFLOW_FRONTEND_CONTRACT,
            tf_mod,
            (x_nhwc,),
            SpatialLayout.NHWC,
            CNN_SEMANTIC_CONTRACT,
        ),
    }
    return ZooModelSuite(
        workload="cnn",
        semantic_contract=CNN_SEMANTIC_CONTRACT,
        canonical_archive=archive,
        dialects=dialects,
    )


__all__ = [
    "CNN_SEMANTIC_CONTRACT",
    "ZeroFlaxLinenCNN",
    "ZeroFlaxNNXCNN",
    "ZeroKerasCNN",
    "ZeroMlxCNN",
    "ZeroPaxCNN",
    "ZeroPyTorchCNN",
    "ZeroTensorFlowCNN",
    "build_cnn_archive",
    "build_cnn_suite",
]
