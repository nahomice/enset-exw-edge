"""FP32 training of the tile CNN (Stage 3 of the workflow)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from exw.constants import N_CLASSES
from exw.data.dataset import class_counts
from exw.models.tilecnn import (
    build_tilecnn,
    count_params,
    estimate_macs,
    get_model,
    list_models,
    preprocess,
)


def class_weights(y: np.ndarray) -> dict[int, float]:
    """Inverse-frequency weights (background tiles dominate)."""
    counts = np.array(class_counts(y, N_CLASSES), float)
    w = counts.sum() / (N_CLASSES * np.maximum(counts, 1))
    return {i: float(w[i]) for i in range(N_CLASSES)}


def _augment(x, y, w, aug: str = "none"):
    """Training-only augmentation.
    ``aug="none"``: small colour shifts (yellowing IS the symptom).
    ``aug="strong"``: stronger brightness/contrast + per-channel gain for robustness.
    """
    x = tf.image.random_flip_left_right(x)
    x = x + tf.random.normal(tf.shape(x), 0.0, 0.02)
    if aug == "strong":
        x = tf.image.random_brightness(x, 0.15)
        x = tf.image.random_contrast(x, 0.8, 1.2)
        # Per-channel gain: scale each channel independently
        # make_ds maps one HWC tile before batching, not an NHWC batch.
        gains = tf.random.uniform([1, 1, 3], 0.9, 1.1)
        x = x * gains
    else:
        x = tf.image.random_brightness(x, 0.06)
        x = tf.image.random_contrast(x, 0.9, 1.1)
    return tf.clip_by_value(x, -1.0, 0.9922), y, w


def make_ds(X_uint8, y, weights: dict, batch: int, train: bool, seed: int, aug: str = "none"):
    sw = np.array([weights[int(c)] for c in y], np.float32)
    ds = tf.data.Dataset.from_tensor_slices((preprocess(X_uint8), y.astype(np.int32), sw))
    if train:
        ds = ds.shuffle(min(len(y), 20000), seed=seed, reshuffle_each_iteration=True).map(
            lambda x, y, w: _augment(x, y, w, aug),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


class ValidationHistory(tf.keras.callbacks.Callback):
    def __init__(self, data, validation_labels):
        super().__init__()
        self.data = data
        self.labels = np.asarray(validation_labels)
        self.f1, self.recall = [], []

    def on_epoch_end(self, epoch, logs=None):
        from sklearn.metrics import f1_score

        pred = np.concatenate([self.model(x, training=False).numpy().argmax(1) for x, _, _ in self.data])
        self.f1.append(float(f1_score(self.labels, pred, labels=np.unique(self.labels), average='macro', zero_division=0)))
        positive = self.labels == 0
        self.recall.append(float(np.mean(pred[positive] == 0)) if positive.any() else None)


def train_one(
    cfg: dict,
    tr: dict,
    va: dict,
    seed: int,
    out_dir: str | Path,
    model_name: str | None = None,
    aug: str = "none",
) -> dict:
    """Train one seed; saves ``model_seed{seed}.keras`` and ``history_seed{seed}.json``."""
    tc = cfg["train"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(seed)

    arch = model_name or cfg.get("model", {}).get("name", "base")
    if arch in list_models():
        model = get_model(arch, size=cfg["tiles"]["size"])
    else:
        model = build_tilecnn(cfg["tiles"]["size"], cfg["model"]["width"])

    n_params = count_params(model)
    macs = estimate_macs(model)
    assert n_params < cfg["model"]["max_params"], f"{n_params} parameters exceed the budget"

    cw = class_weights(tr["y"])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(tc["lr"]),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    val_ds = make_ds(va['X'], va['y'], {i: 1.0 for i in range(N_CLASSES)}, tc['batch_size'], False, seed)
    val_history = ValidationHistory(val_ds, va['y'])
    stopping = tf.keras.callbacks.EarlyStopping(patience=tc['patience'], restore_best_weights=True)
    hist = model.fit(
        make_ds(tr["X"], tr["y"], cw, tc["batch_size"], True, seed, aug=aug),
        validation_data=val_ds,
        epochs=tc["epochs"],
        verbose=0,
        callbacks=[val_history, stopping],
    )
    model.save(out_dir / f"model_seed{seed}.keras")
    info = dict(
        model_name=model.name,
        augmentation=aug,
        seed=seed,
        n_params=n_params,
        macs=macs,
        class_weights=cw,
        epochs_run=len(hist.history["loss"]),
        train_loss=[float(v) for v in hist.history["loss"]],
        train_acc=[float(v) for v in hist.history.get("accuracy", [])],
        val_loss=[float(v) for v in hist.history["val_loss"]],
        val_acc=[float(v) for v in hist.history["val_accuracy"]],
        val_macro_f1=val_history.f1,
        val_exw_recall=val_history.recall,
        selected_epoch=stopping.best_epoch + 1,
        val_majority_baseline=float(np.mean(va['y'] == np.bincount(tr['y']).argmax())),
    )
    with open(out_dir / f"history_seed{seed}.json", "w") as f:
        json.dump(info, f, indent=1)
    return info
