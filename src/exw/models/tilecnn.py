"""Tile classifier: small depthwise-separable CNN architectures (< 200 000 parameters).

Layers are chosen so that every op has a simple integer implementation shared by the phone
(TensorFlow Lite INT8) and the FPGA accelerator:
    CONV_2D, DEPTHWISE_CONV_2D, AVERAGE_POOL_2D, RESHAPE, FULLY_CONNECTED   (ReLU6 fused)
The network input is the float tensor (pixel - 128) / 128 in [-1, 0.992]. With INT8 input quantization
(scale 1/128, zero point 0) the integer input is simply ``pixel - 128``; see ``preprocess``.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from exw.constants import N_CLASSES


def preprocess(tiles_uint8: np.ndarray) -> np.ndarray:
    """uint8 pixels -> float32 network input in [-1, 0.992] (same as int8 = pixel - 128 at scale 1/128)."""
    return (tiles_uint8.astype(np.float32) - 128.0) / 128.0


def _ch(c: int, width: float) -> int:
    return max(8, int(round(c * width / 8)) * 8)


def build_tilecnn(
    size: int = 96,
    width: float = 1.0,
    n_classes: int = N_CLASSES,
    batch_size: int | None = None,
    dw_kernel: int = 3,
    stages: list[tuple[int, int]] | None = None,
    name: str = "tilecnn",
) -> tf.keras.Model:
    """Parametric depthwise-separable CNN satisfying edge and FPGA hardware constraints.

    Args:
        size: Input tile height/width (default 96).
        width: Channel multiplier (width scaling).
        n_classes: Number of output logits (default 3: EXW-suspect, other, healthy).
        batch_size: Optional fixed batch size for static allocation.
        dw_kernel: Spatial kernel size for depthwise convolutions (default 3x3, can be 5x5).
        stages: Optional list of (channel_count, stride) tuples. Defaults to MobileNet-style 4 stages.
        name: Model identifier name.
    """
    L = tf.keras.layers
    inp = L.Input((size, size, 3), batch_size=batch_size, name="tile")
    init_ch = _ch(16, width)
    x = L.Conv2D(init_ch, 3, strides=2, padding="same", use_bias=False, name="conv1")(inp)
    x = L.BatchNormalization(momentum=0.9, name="bn1")(x)
    x = L.ReLU(6.0, name="relu1")(x)
    fmap = size // 2

    if stages is None:
        stages = [(32, 1), (64, 2), (128, 2), (256, 2)]

    for i, (ch, stride) in enumerate(stages, start=1):
        x = L.DepthwiseConv2D(
            dw_kernel, strides=stride, padding="same", use_bias=False, name=f"dw{i}"
        )(x)
        x = L.BatchNormalization(momentum=0.9, name=f"dw{i}_bn")(x)
        x = L.ReLU(6.0, name=f"dw{i}_relu")(x)
        out_ch = _ch(ch, width)
        x = L.Conv2D(out_ch, 1, use_bias=False, name=f"pw{i}")(x)
        x = L.BatchNormalization(momentum=0.9, name=f"pw{i}_bn")(x)
        x = L.ReLU(6.0, name=f"pw{i}_relu")(x)
        fmap = (fmap + stride - 1) // stride

    x = L.AveragePooling2D(pool_size=fmap, name="gap")(x)
    x = L.Reshape((x.shape[-1],), name="flatten")(x)
    out = L.Dense(n_classes, name="logits")(x)
    model = tf.keras.Model(inp, out, name=name)
    model._build_kwargs = {
        "size": size,
        "width": width,
        "n_classes": n_classes,
        "dw_kernel": dw_kernel,
        "stages": stages,
        "name": name,
    }
    return model


# -----------------------------------------------------------------------------
# Concrete Architecture Variants for Edge Benchmarking
# -----------------------------------------------------------------------------


def tilecnn_nano(
    size: int = 96, n_classes: int = N_CLASSES, batch_size: int | None = None
) -> tf.keras.Model:
    """Ultra-lightweight variant (~13.3k params).

    Optimized for severely resource-constrained microcontrollers, ultra-low power FPGA
    modes, and high-frequency edge execution.
    """
    return build_tilecnn(
        size=size, width=0.5, n_classes=n_classes, batch_size=batch_size, name="tilecnn_nano"
    )


def tilecnn_small(
    size: int = 96, n_classes: int = N_CLASSES, batch_size: int | None = None
) -> tf.keras.Model:
    """Compact balanced variant (~28.8k params, width=0.75)."""
    return build_tilecnn(
        size=size, width=0.75, n_classes=n_classes, batch_size=batch_size, name="tilecnn_small"
    )


def tilecnn_base(
    size: int = 96, n_classes: int = N_CLASSES, batch_size: int | None = None
) -> tf.keras.Model:
    """Standard baseline reference model (~49.8k params, width=1.0)."""
    return build_tilecnn(
        size=size, width=1.0, n_classes=n_classes, batch_size=batch_size, name="tilecnn_base"
    )


def tilecnn_wide(
    size: int = 96, n_classes: int = N_CLASSES, batch_size: int | None = None
) -> tf.keras.Model:
    """High-capacity wide variant (~109.8k params, width=1.5).

    Enhances representation capacity for subtle vascular chlorosis and leaf streak patterns
    while remaining well under the 200,000 parameter on-chip BRAM budget.
    """
    return build_tilecnn(
        size=size, width=1.5, n_classes=n_classes, batch_size=batch_size, name="tilecnn_wide"
    )


def tilecnn_k5(
    size: int = 96, n_classes: int = N_CLASSES, batch_size: int | None = None
) -> tf.keras.Model:
    """Expanded spatial receptive field variant with 5x5 depthwise kernels (~53.7k params).

    Captures extended plant venation context across large enset leaves with minimal
    parameter overhead due to depthwise factorization.
    """
    return build_tilecnn(
        size=size,
        width=1.0,
        dw_kernel=5,
        n_classes=n_classes,
        batch_size=batch_size,
        name="tilecnn_k5",
    )


def tilecnn_deep(
    size: int = 96, n_classes: int = N_CLASSES, batch_size: int | None = None
) -> tf.keras.Model:
    """Deeper 5-stage architecture with feature refinement stage (~71.4k params).

    Adds an additional depthwise-pointwise refinement stage at fine resolution before
    pooling to strengthen high-level disease pattern abstraction.
    """
    stages = [(24, 1), (48, 2), (96, 2), (160, 2), (256, 1)]
    return build_tilecnn(
        size=size,
        width=1.0,
        stages=stages,
        n_classes=n_classes,
        batch_size=batch_size,
        name="tilecnn_deep",
    )


# -----------------------------------------------------------------------------
# Model Registry & Hardware Inspection Utilities
# -----------------------------------------------------------------------------

MODEL_REGISTRY = {
    "nano": tilecnn_nano,
    "small": tilecnn_small,
    "base": tilecnn_base,
    "baseline": tilecnn_base,
    "tilecnn": tilecnn_base,
    "wide": tilecnn_wide,
    "k5": tilecnn_k5,
    "deep": tilecnn_deep,
}


def list_models() -> list[str]:
    """List distinct canonical architecture names available in the registry."""
    return ["nano", "small", "base", "wide", "k5", "deep"]


def get_model(
    name: str = "base", size: int = 96, n_classes: int = N_CLASSES, **kwargs
) -> tf.keras.Model:
    """Factory to instantiate any registered architecture by name."""
    canonical = name.lower().strip()
    if canonical in MODEL_REGISTRY:
        return MODEL_REGISTRY[canonical](size=size, n_classes=n_classes, **kwargs)
    raise ValueError(f"Unknown model architecture '{name}'. Available: {list_models()}")


def count_params(model: tf.keras.Model) -> int:
    """Exact count of all trainable and non-trainable parameters."""
    return int(model.count_params())


def estimate_macs(model: tf.keras.Model, input_shape: tuple[int, int, int] = (96, 96, 3)) -> int:
    """Estimate Multiply-Accumulate operations (MACs) for the network."""
    total_macs = 0
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        try:
            out_shape = layer.output.shape
            in_shape = layer.input.shape
        except Exception:
            continue
        h_out, w_out = (out_shape[1], out_shape[2]) if len(out_shape) == 4 else (1, 1)

        if isinstance(layer, tf.keras.layers.Conv2D):
            k_h, k_w = layer.kernel_size
            c_in = in_shape[-1]
            c_out = layer.filters
            macs = h_out * w_out * k_h * k_w * c_in * c_out
            total_macs += macs
        elif isinstance(layer, tf.keras.layers.DepthwiseConv2D):
            k_h, k_w = layer.kernel_size
            c_in = in_shape[-1]
            macs = h_out * w_out * k_h * k_w * c_in
            total_macs += macs
        elif isinstance(layer, tf.keras.layers.Dense):
            c_in = in_shape[-1]
            c_out = layer.units
            macs = c_in * c_out
            total_macs += macs
        elif isinstance(layer, tf.keras.layers.AveragePooling2D):
            p_h, p_w = (
                layer.pool_size
                if isinstance(layer.pool_size, tuple)
                else (layer.pool_size, layer.pool_size)
            )
            c = in_shape[-1]
            total_macs += h_out * w_out * p_h * p_w * c
    return int(total_macs)


def model_summary_dict(model: tf.keras.Model) -> dict:
    """Return structured edge deployment summary for the model."""
    params = count_params(model)
    macs = estimate_macs(model)
    return {
        "name": model.name,
        "n_params": params,
        "macs": macs,
        "mflops": round(2 * macs / 1e6, 2),
        "fp32_size_kb": round(params * 4 / 1024, 1),
        "int8_size_kb": round(params / 1024, 1),
        "fits_fpga_budget": params < 200_000,
    }
