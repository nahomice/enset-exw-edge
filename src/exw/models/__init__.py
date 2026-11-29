"""Model architectures and factories for edge EXW tile classification."""

from exw.models.tilecnn import (
    MODEL_REGISTRY,
    build_tilecnn,
    count_params,
    estimate_macs,
    get_model,
    list_models,
    model_summary_dict,
    preprocess,
    tilecnn_base,
    tilecnn_deep,
    tilecnn_k5,
    tilecnn_nano,
    tilecnn_small,
    tilecnn_wide,
)

__all__ = [
    "build_tilecnn",
    "tilecnn_nano",
    "tilecnn_small",
    "tilecnn_base",
    "tilecnn_wide",
    "tilecnn_k5",
    "tilecnn_deep",
    "get_model",
    "list_models",
    "MODEL_REGISTRY",
    "count_params",
    "estimate_macs",
    "model_summary_dict",
    "preprocess",
]
