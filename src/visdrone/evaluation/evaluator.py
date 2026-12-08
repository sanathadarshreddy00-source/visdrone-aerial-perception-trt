"""Detector evaluation runner using centralized config and leak-free splits."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import yaml

from visdrone.utils import paths
from visdrone.utils.reproducibility import set_seed

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

SPLIT_MAP = {
    "val": "val",
    "test_dev": "test",
    "test": "test",
}


def load_eval_config(config_path: Path | str) -> dict[str, Any]:
    """Load an evaluation YAML configuration relative to ``PROJECT_ROOT``."""
    resolved = paths.resolve_config_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Evaluation config not found: {resolved}")
    with open(resolved, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def evaluate_detector(
    weights_path: Path | str | None = None,
    config_path: Path | str = "configs/eval/default.yaml",
    split: str | None = None,
    conf: float | None = None,
    imgsz: int | None = None,
    visualize: bool = False,
) -> Any:
    """Evaluate a trained YOLO checkpoint on ``val`` or ``test_dev``."""
    from ultralytics import YOLO

    config = load_eval_config(config_path)
    set_seed(int(config.get("seed", 42)))

    resolved_weights = (
        paths.resolve_config_path(weights_path)
        if weights_path is not None
        else paths.find_latest_weights()
    )
    if not resolved_weights.exists():
        raise FileNotFoundError(f"Weights not found: {resolved_weights}")

    requested_split = split or str(config.get("split", "val"))
    if requested_split not in SPLIT_MAP:
        raise ValueError(
            f"Unsupported split {requested_split!r}; expected one of {sorted(SPLIT_MAP)}."
        )
    ultralytics_split = SPLIT_MAP[requested_split]

    template_yaml = paths.resolve_config_path(config["data_yaml"])
    runtime_data_yaml = paths.write_ultralytics_data_yaml(template_path=template_yaml)

    conf_threshold = float(conf) if conf is not None else float(config["conf"])
    eval_imgsz = int(imgsz) if imgsz is not None else int(config["imgsz"])

    model = YOLO(str(resolved_weights))
    metrics = model.val(
        data=str(runtime_data_yaml),
        split=ultralytics_split,
        imgsz=eval_imgsz,
        batch=int(config.get("batch", 4)),
        conf=conf_threshold,
        iou=float(config.get("iou", 0.7)),
        max_det=int(config.get("max_det", 500)),
        plots=bool(config.get("plots", True)),
        save_json=bool(config.get("save_json", True)),
        verbose=True,
    )

    if visualize:
        image_subdir = "test_dev" if ultralytics_split == "test" else "val"
        split_images_dir = paths.DATASET / "images" / image_subdir
        if split_images_dir.exists():
            split_images = sorted(split_images_dir.glob("*.jpg"))
            n_samples = min(int(config.get("visualize_count", 10)), len(split_images))
            sample_images = random.sample(split_images, n_samples)

            output_dir = paths.PREDICTIONS
            paths.ensure_dirs(output_dir)
            for img_path in sample_images:
                model.predict(
                    source=str(img_path),
                    imgsz=eval_imgsz,
                    conf=conf_threshold,
                    iou=float(config.get("iou", 0.7)),
                    max_det=int(config.get("max_det", 500)),
                    save=True,
                    project=str(output_dir),
                    name="visualizations",
                    exist_ok=True,
                )

    return metrics
