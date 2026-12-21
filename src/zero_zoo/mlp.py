"""Canonical 8-dialect 2-layer MLP (`Linear -> BatchNorm -> ReLU -> Linear`) suite."""

from __future__ import annotations

import zero_jax
import zero_jax.numpy as jnp
import zero_keras
import zero_mlx.nn as mlx_nn
import zero_tensorflow as ztf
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

_MLP_WEIGHT_SPECS: dict[str, tuple[int, ...]] = {
    "w1": (2, 4),
    "b1": (4,),
    "bn_scale": (4,),
    "bn_bias": (4,),
    "bn_mean": (4,),
    "bn_var": (4,),
    "w2": (4, 2),
    "b2": (2,),
}


def build_mlp_archive(seed: int = 42) -> FrozenTensorArchive:
    """Build a deterministic `FrozenTensorArchive` for the 8-dialect MLP workload.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Canonical `FrozenTensorArchive` with strictly positive `bn_var`.
    """
    base = build_seeded_tensor_archive(_MLP_WEIGHT_SPECS, seed=seed, scale=0.3)
    raw = dict(base.to_dict())
    raw["bn_scale"] = tuple(1.0 + v * 0.3 for v in raw["bn_scale"])
    raw["bn_var"] = tuple(0.75 + abs(v) for v in raw["bn_var"])
    return FrozenTensorArchive.from_dict(raw)


class ZeroFlaxNNXMLP(nnx.Module):
    """2-layer MLP implemented in `zero_flax.nnx`."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Construct `ZeroFlaxNNXMLP` sublayers.

        Args:
            rngs: `nnx.Rngs` PRNG container.
        """
        super().__init__()
        self.fc1 = self.register_child("fc1", nnx.Linear(2, 4, rngs=rngs))
        self.bn = self.register_child(
            "bn",
            nnx.BatchNorm(4, epsilon=1e-5, use_running_average=True, rngs=rngs),
        )
        self.fc2 = self.register_child("fc2", nnx.Linear(4, 2, rngs=rngs))

    def __call__(self, x: JaxArray) -> JaxArray:
        """Run eval-mode MLP forward pass on `(B, 2)` input `x`.

        Args:
            x: Input `JaxArray` of shape `(B, 2)`.

        Returns:
            Output logits `JaxArray` of shape `(B, 2)`.
        """
        h = self.bn(self.fc1(x), use_running_average=True)
        return self.fc2(zero_jax.nn.relu(h))


class ZeroFlaxLinenMLP(linen.Module):
    """2-layer MLP implemented in `zero_flax.linen`."""

    @linen.compact
    def __call__(self, x: JaxArray) -> JaxArray:
        """Run eval-mode Linen MLP forward pass on `(B, 2)` input `x`.

        Args:
            x: Input `JaxArray` of shape `(B, 2)`.

        Returns:
            Output logits `JaxArray` of shape `(B, 2)`.
        """
        h = linen.Dense(4, name="fc1")(x)
        h = linen.BatchNorm(
            use_running_average=True,
            epsilon=1e-5,
            name="bn",
        )(h)
        return linen.Dense(2, name="fc2")(zero_jax.nn.relu(h))


class ZeroPaxMLP(BasePraxisLayer):
    """2-layer MLP implemented in `zero_pax.praxis`."""

    def setup(self) -> None:
        """Register eager Praxis linear, bias, batch-norm, and activation sublayers."""
        self.register_sublayer("fc1", PaxLinear(input_dims=2, output_dims=4))
        self.register_sublayer("bias1", PaxBias(dims=4))
        self.register_sublayer(
            "bn",
            PaxBatchNorm(dim=4, epsilon=1e-5, direct_scale=True, eval_mode=True),
        )
        self.register_sublayer("act", PaxReLU())
        self.register_sublayer("fc2", PaxLinear(input_dims=4, output_dims=2))
        self.register_sublayer("bias2", PaxBias(dims=2))

    def __call__(
        self,
        inputs: PaxTensorOrScalar,
        *args: PaxTensorOrScalar,
        **kwargs: PaxTensorOrScalar,
    ) -> PaxTensor:
        """Run eval-mode Praxis MLP forward pass on `(B, 2)` `inputs`.

        Args:
            inputs: Input `PaxTensor` of shape `(B, 2)`.
            *args: Unused variadic positional Praxis arguments.
            **kwargs: Unused variadic keyword Praxis arguments.

        Returns:
            Output logits `PaxTensor` of shape `(B, 2)`.
        """
        _ = (args, kwargs)
        h = self.sublayers["bias1"](self.sublayers["fc1"](inputs))
        h = self.sublayers["bn"](h)
        h = self.sublayers["act"](h)
        return self.sublayers["bias2"](self.sublayers["fc2"](h))


def _jax_mlp_forward(params: dict[str, JaxArray], x: JaxArray) -> JaxArray:
    """Pure functional `zero_jax` MLP forward pass on `(B, 2)` input `x`.

    Args:
        params: Unified parameter and buffer dictionary.
        x: Input `JaxArray` of shape `(B, 2)`.

    Returns:
        Output logits `JaxArray` of shape `(B, 2)`.
    """
    h = jnp.matmul(x, params["w1"]) + params["b1"]
    inv_std = jlax.rsqrt(params["bn_var"] + 1e-5)
    h_bn = (h - params["bn_mean"]) * inv_std * params["bn_scale"] + params["bn_bias"]
    return jnp.matmul(zero_jax.nn.relu(h_bn), params["w2"]) + params["b2"]


class ZeroKerasMLP(keras_layers.Layer):
    """2-layer MLP implemented in `zero_keras`."""

    def __init__(self) -> None:
        """Construct `ZeroKerasMLP` sublayers."""
        super().__init__(name="zero_keras_mlp")
        self.fc1 = keras_layers.Dense(4, name="fc1")
        self.bn = keras_layers.BatchNormalization(epsilon=1e-5, name="bn")
        self.act = keras_layers.ReLU(name="act")
        self.fc2 = keras_layers.Dense(2, name="fc2")

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run eval-mode Keras MLP forward pass on `(B, 2)` `inputs`.

        Args:
            inputs: Input tensor of shape `(B, 2)`.
            *args: Unused positional Keras arguments.
            **kwargs: Unused keyword Keras arguments.

        Returns:
            Output logits tensor of shape `(B, 2)`.
        """
        _ = (args, kwargs)
        h = self.bn(self.fc1(inputs), training=False)
        return self.fc2(self.act(h))


class ZeroMlxMLP(mlx_nn.Module):
    """2-layer MLP implemented in `zero_mlx.nn`."""

    def __init__(self) -> None:
        """Construct `ZeroMlxMLP` sublayers."""
        super().__init__()
        self.fc1 = mlx_nn.Linear(2, 4)
        self.bn = mlx_nn.BatchNorm(4, eps=1e-5)
        self.fc2 = mlx_nn.Linear(4, 2)

    def __call__(self, x: MlxArray) -> MlxArray:
        """Run eval-mode MLX MLP forward pass on `(B, 2)` input `x`.

        Args:
            x: Input `MlxArray` of shape `(B, 2)`.

        Returns:
            Output logits `MlxArray` of shape `(B, 2)`.
        """
        return self.fc2(mlx_nn.relu(self.bn(self.fc1(x))))


class ZeroPyTorchMLP(torch_nn.Module):
    """2-layer MLP implemented in `zero_torch.nn`."""

    def __init__(self) -> None:
        """Construct `ZeroPyTorchMLP` sublayers."""
        super().__init__()
        self.fc1 = torch_nn.Linear(2, 4)
        self.bn = torch_nn.BatchNorm1d(4, eps=1e-5)
        self.act = torch_nn.ReLU()
        self.fc2 = torch_nn.Linear(4, 2)

    def forward(self, x: TorchTensor) -> TorchTensor:
        """Run eval-mode PyTorch MLP forward pass on `(B, 2)` input `x`.

        Args:
            x: Input `TorchTensor` of shape `(B, 2)`.

        Returns:
            Output logits `TorchTensor` of shape `(B, 2)`.
        """
        return self.fc2(self.act(self.bn(self.fc1(x))))


class ZeroTensorFlowMLP(ztf.Module):
    """2-layer MLP implemented in `zero_tensorflow` using `ztf.keras.layers`."""

    def __init__(self) -> None:
        """Construct `ZeroTensorFlowMLP` with `TfTensor`-typed Keras layers."""
        super().__init__(name="zero_tf_mlp")
        self.fc1 = ztf.keras.layers.Dense(4, name="fc1")
        self.bn = ztf.keras.layers.BatchNormalization(epsilon=1e-5, name="bn")
        self.act = ztf.keras.layers.ReLU(name="act")
        self.fc2 = ztf.keras.layers.Dense(2, name="fc2")

    def __call__(self, x: TfTensor) -> TfTensor:
        """Run eval-mode TensorFlow MLP forward pass on `(B, 2)` input `x`.

        Args:
            x: Input `TfTensor` of shape `(B, 2)`.

        Returns:
            Output logits `TfTensor` of shape `(B, 2)`.
        """
        return self.fc2(self.act(self.bn(self.fc1(x), training=False)))


def build_mlp_suite(*, seed: int = 42) -> ZooModelSuite:
    """Build the 8-dialect `ZooModelSuite` for the canonical 2-layer MLP workload.

    Args:
        seed: Deterministic integer PRNG seed.

    Returns:
        Hydrated 8-dialect `ZooModelSuite` for `'mlp'`.
    """
    archive = build_mlp_archive(seed=seed)
    x_sample = (generate_seeded_tensor((4, 2), seed=seed + 101, scale=0.5),)

    nnx_mod = ZeroFlaxNNXMLP(rngs=nnx.Rngs(0))
    hydrate_nnx_module_from_archive(
        nnx_mod,
        archive,
        {
            "fc1.kernel": "w1",
            "fc1.bias": "b1",
            "bn.scale": "bn_scale",
            "bn.bias": "bn_bias",
            "bn.mean": "bn_mean",
            "bn.var": "bn_var",
            "fc2.kernel": "w2",
            "fc2.bias": "b2",
        },
    )

    linen_mod = ZeroFlaxLinenMLP()
    linen_vars = hydrate_linen_variables_from_archive(
        archive,
        {
            ("params", "fc1", "kernel"): "w1",
            ("params", "fc1", "bias"): "b1",
            ("params", "bn", "scale"): "bn_scale",
            ("params", "bn", "bias"): "bn_bias",
            ("batch_stats", "bn", "mean"): "bn_mean",
            ("batch_stats", "bn", "var"): "bn_var",
            ("params", "fc2", "kernel"): "w2",
            ("params", "fc2", "bias"): "b2",
        },
        shapes={
            ("params", "fc1", "kernel"): (2, 4),
            ("params", "fc1", "bias"): (4,),
            ("params", "bn", "scale"): (4,),
            ("params", "bn", "bias"): (4,),
            ("batch_stats", "bn", "mean"): (4,),
            ("batch_stats", "bn", "var"): (4,),
            ("params", "fc2", "kernel"): (4, 2),
            ("params", "fc2", "bias"): (2,),
        },
    )

    pax_mod = ZeroPaxMLP().eval()
    hydrate_pax_layer_from_archive(
        pax_mod,
        archive,
        {
            "fc1/w": "w1",
            "bias1/b": "b1",
            "bn/gamma": "bn_scale",
            "bn/beta": "bn_bias",
            "bn/moving_mean": "bn_mean",
            "bn/moving_variance": "bn_var",
            "fc2/w": "w2",
            "bias2/b": "b2",
        },
    )

    jax_params = hydrate_jax_params_from_archive(archive, shapes=_MLP_WEIGHT_SPECS)
    jax_mod = wrap_jax_model_pair(
        jax_params,
        _jax_mlp_forward,
        buffer_keys=("bn_mean", "bn_var"),
    )

    keras_raw = ZeroKerasMLP()
    _ = keras_raw(zero_keras.ops.ones((4, 2)))
    keras_mod = unwrap_or_raise_compiler(
        hydrate_keras_layer_from_archive(
            keras_raw,
            archive,
            {
                "fc1.kernel": "w1",
                "fc1.bias": "b1",
                "bn.gamma": "bn_scale",
                "bn.beta": "bn_bias",
                "bn.moving_mean": "bn_mean",
                "bn.moving_variance": "bn_var",
                "fc2.kernel": "w2",
                "fc2.bias": "b2",
            },
        ),
        workload="mlp",
        dialect_or_backend="zero_keras",
    )

    mlx_raw = ZeroMlxMLP()
    mlx_raw.eval()
    mlx_mod = unwrap_or_raise_compiler(
        hydrate_mlx_module_from_archive(
            mlx_raw,
            archive,
            {
                "fc1.weight": "w1",
                "fc1.bias": "b1",
                "bn.weight": "bn_scale",
                "bn.bias": "bn_bias",
                "bn.running_mean": "bn_mean",
                "bn.running_var": "bn_var",
                "fc2.weight": "w2",
                "fc2.bias": "b2",
            },
            transpose_linear=("fc1.weight", "fc2.weight"),
        ),
        workload="mlp",
        dialect_or_backend="zero_mlx",
    )
    mlx_mod.eval()

    torch_raw = ZeroPyTorchMLP()
    torch_raw.eval()
    torch_mod = unwrap_or_raise_compiler(
        hydrate_torch_module_from_archive(
            torch_raw,
            archive,
            {
                "fc1.weight": "w1",
                "fc1.bias": "b1",
                "bn.weight": "bn_scale",
                "bn.bias": "bn_bias",
                "bn.running_mean": "bn_mean",
                "bn.running_var": "bn_var",
                "fc2.weight": "w2",
                "fc2.bias": "b2",
            },
            transpose_linear=("w1", "w2"),
        ),
        workload="mlp",
        dialect_or_backend="zero_torch",
    )
    torch_mod.eval()

    tf_raw = ZeroTensorFlowMLP()
    _ = tf_raw(ztf.ones((4, 2)))
    tf_mod = unwrap_or_raise_compiler(
        hydrate_tf_module_from_archive(
            tf_raw,
            archive,
            {
                "fc1.kernel": "w1",
                "fc1.bias": "b1",
                "bn.gamma": "bn_scale",
                "bn.beta": "bn_bias",
                "bn.moving_mean": "bn_mean",
                "bn.moving_variance": "bn_var",
                "fc2.kernel": "w2",
                "fc2.bias": "b2",
            },
        ),
        workload="mlp",
        dialect_or_backend="zero_tensorflow",
    )

    dialects: dict[DialectId, ZooWorkloadEntry] = {
        "flax_nnx": ZooDialectWorkload(
            "mlp",
            "flax_nnx",
            ZERO_FLAX_DIALECT_CONTRACT,
            nnx_mod,
            x_sample,
            SpatialLayout.NHWC,
            MLP_SEMANTIC_CONTRACT,
        ),
        "flax_linen": ZooDialectWorkload(
            "mlp",
            "flax_linen",
            ZERO_FLAX_DIALECT_CONTRACT,
            (linen_mod, linen_vars),
            x_sample,
            SpatialLayout.NHWC,
            MLP_SEMANTIC_CONTRACT,
        ),
        "zero_pax": ZooDialectWorkload(
            "mlp",
            "zero_pax",
            ZERO_PAX_DIALECT_CONTRACT,
            pax_mod,
            x_sample,
            SpatialLayout.NHWC,
            MLP_SEMANTIC_CONTRACT,
        ),
        "zero_jax": ZooDialectWorkload(
            "mlp",
            "zero_jax",
            ZERO_JAX_DIALECT_CONTRACT,
            jax_mod,
            x_sample,
            SpatialLayout.NHWC,
            MLP_SEMANTIC_CONTRACT,
        ),
        "zero_keras": ZooDialectWorkload(
            "mlp",
            "zero_keras",
            KERAS_FRONTEND_CONTRACT,
            keras_mod,
            x_sample,
            SpatialLayout.NHWC,
            MLP_SEMANTIC_CONTRACT,
        ),
        "zero_mlx": ZooDialectWorkload(
            "mlp",
            "zero_mlx",
            ZERO_MLX_DIALECT_CONTRACT,
            mlx_mod,
            x_sample,
            SpatialLayout.NHWC,
            MLP_SEMANTIC_CONTRACT,
        ),
        "zero_torch": ZooDialectWorkload(
            "mlp",
            "zero_torch",
            ZERO_TORCH_DIALECT_CONTRACT,
            torch_mod,
            x_sample,
            SpatialLayout.NHWC,
            MLP_SEMANTIC_CONTRACT,
        ),
        "zero_tensorflow": ZooDialectWorkload(
            "mlp",
            "zero_tensorflow",
            TENSORFLOW_FRONTEND_CONTRACT,
            tf_mod,
            x_sample,
            SpatialLayout.NHWC,
            MLP_SEMANTIC_CONTRACT,
        ),
    }
    return ZooModelSuite(
        workload="mlp",
        semantic_contract=MLP_SEMANTIC_CONTRACT,
        canonical_archive=archive,
        dialects=dialects,
    )


__all__ = [
    "MLP_SEMANTIC_CONTRACT",
    "ZeroFlaxLinenMLP",
    "ZeroFlaxNNXMLP",
    "ZeroKerasMLP",
    "ZeroMlxMLP",
    "ZeroPaxMLP",
    "ZeroPyTorchMLP",
    "ZeroTensorFlowMLP",
    "build_mlp_archive",
    "build_mlp_suite",
]
