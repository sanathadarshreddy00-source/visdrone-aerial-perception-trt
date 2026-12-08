"""Integration tests verifying Ultralytics YOLODataset and model inference."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from visdrone.utils import paths


@pytest.mark.integration
def test_ultralytics_dataloader_instantiation(tmp_path: Path) -> None:
    from ultralytics.data import YOLODataset

    img_dir = tmp_path / "dataset" / "images" / "train"
    lbl_dir = tmp_path / "dataset" / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    for idx in range(2):
        stem = f"0000001_00000_d_{idx:07d}"
        Image.new("RGB", (64, 64), color="green").save(img_dir / f"{stem}.jpg")
        (lbl_dir / f"{stem}.txt").write_text("3 0.5 0.5 0.25 0.25\n", encoding="utf-8")

    data_cfg = {
        "path": str(tmp_path / "dataset"),
        "train": str(img_dir),
        "val": str(img_dir),
        "nc": 10,
        "names": {i: f"cls_{i}" for i in range(10)},
    }
    dataset = YOLODataset(
        img_path=str(img_dir),
        imgsz=64,
        augment=False,
        data=data_cfg,
        task="detect",
    )
    assert len(dataset) == 2
    sample = dataset[0]
    assert "img" in sample
    assert "cls" in sample
    assert "bboxes" in sample


@pytest.mark.integration
def test_single_image_inference_with_trained_weights() -> None:
    from ultralytics import YOLO

    try:
        weights = paths.find_latest_weights()
    except FileNotFoundError:
        pytest.skip("No trained weights found under runs/detect/*/weights/.")

    val_images = sorted((paths.DATASET / "images" / "val").glob("*.jpg"))
    if not val_images:
        pytest.skip("Validation images not materialized yet.")

    model = YOLO(str(weights))
    results = model.predict(source=str(val_images[0]), imgsz=320, conf=0.001, verbose=False)
    assert len(results) == 1
    assert torch.cuda.is_available()
