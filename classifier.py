"""Loading and inference helpers for the existing Teachable Machine model."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

EXPECTED_CLASSES = ("Bäume", "Beete", "Fahrradständer", "Bänke")
LABEL_ALIASES = {"Blumenbeete": "Beete"}


def read_labels(path: Path) -> list[str]:
    """Read Teachable Machine labels and map its Blumenbeete label to Beete."""
    labels: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value:
            continue
        parts = value.split(maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            value = parts[1].strip()
        labels.append(LABEL_ALIASES.get(value, value))
    if len(labels) != 4 or set(labels) != set(EXPECTED_CLASSES):
        raise ValueError("labels.txt muss genau diese vier Klassen enthalten: " + ", ".join(EXPECTED_CLASSES))
    return labels


def load_model(model_path: str):
    """Load a Teachable Machine H5 model with Keras 3 nested-model compatibility.

    The exported model in this project contains nested Sequential/Functional
    models. Keras 3's legacy H5 loader can misread a one-output Functional model
    as multiple input tensors. The teachable-machine compatibility loader
    reconstructs that legacy structure and restores its saved layer weights.
    """
    from teachable_machine import TeachableMachine

    model_file = Path(model_path)
    labels_file = model_file.with_name("labels.txt")
    if not model_file.is_file():
        raise FileNotFoundError(f"Modelldatei nicht gefunden: {model_file}")
    if not labels_file.is_file():
        raise FileNotFoundError(f"Model-Labels nicht gefunden: {labels_file}")

    compatible_model = TeachableMachine(
        model_path=str(model_file),
        labels_file_path=str(labels_file),
        model_type="h5",
    )
    # TeachableMachine exposes inference through classify_image; this app uses
    # its own crop preprocessing and confidence handling, so reuse the
    # reconstructed Keras model while keeping that existing pipeline intact.
    return compatible_model._model


def classify_crop(model, crop_rgb: np.ndarray, labels: list[str]) -> tuple[str, float, dict[str, float]]:
    """Classify an RGB crop using the dimensions and normalization expected by TM."""
    if crop_rgb.size == 0 or crop_rgb.shape[0] < 8 or crop_rgb.shape[1] < 8:
        raise ValueError("Der erkannte Ausschnitt ist zu klein.")
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    height = int(shape[1]) if len(shape) == 4 and shape[1] else 224
    width = int(shape[2]) if len(shape) == 4 and shape[2] else 224
    # Preserve drawing proportions: resize to fit and pad with white rather than stretching.
    source = crop_rgb[:, :, :3]
    scale = min(width / source.shape[1], height / source.shape[0])
    resized_w = max(1, round(source.shape[1] * scale))
    resized_h = max(1, round(source.shape[0] * scale))
    resized = cv2.resize(source, (resized_w, resized_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    rgb = np.full((height, width, 3), 255, dtype=np.uint8)
    offset_x = (width - resized_w) // 2
    offset_y = (height - resized_h) // 2
    rgb[offset_y:offset_y + resized_h, offset_x:offset_x + resized_w] = resized
    batch = np.expand_dims(rgb.astype(np.float32) / 127.5 - 1.0, axis=0)
    predictions = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
    if predictions.size != len(labels):
        raise ValueError(f"Das Modell liefert {predictions.size} Ausgaben; erwartet werden {len(labels)}.")
    if not np.all(np.isfinite(predictions)):
        raise ValueError("Das Modell hat ungültige Konfidenzwerte geliefert.")
    # Keep the complete class-score vector for diagnostics.
    if np.all(predictions >= 0) and np.all(predictions <= 1) and np.isclose(predictions.sum(), 1.0, atol=0.05):
        scores = predictions
    else:
        shifted = predictions - np.max(predictions)
        exp_scores = np.exp(shifted)
        scores = exp_scores / exp_scores.sum()
    index = int(np.argmax(scores))
    score_map = {label: float(score) for label, score in zip(labels, scores)}
    return labels[index], float(scores[index]), score_map
