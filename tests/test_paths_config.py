"""Unit tests for path resolution, runtime data YAML generation, and config validation."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import yaml

from visdrone.training.trainer import validate_optimizer_config
from visdrone.utils import paths


def test_project_root_and_resolve_config_path_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    resolved = paths.resolve_config_path("configs/paths.yaml")
    assert resolved == paths.PROJECT_ROOT / "configs" / "paths.yaml"
    assert resolved.is_file()


def test_visdrone_data_root_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_root = tmp_path / "colab_visdrone"
    monkeypatch.setenv("VISDRONE_DATA_ROOT", str(custom_root))
    loaded = paths.load_paths()
    assert loaded.data_root == custom_root.resolve()
    assert loaded.det_train_images == (custom_root / "VisDrone2019-DET-train/images").resolve()


def test_find_latest_weights_ignores_non_weight_dirs(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs" / "detect"
    valid_run = runs_dir / "yolov8s_run1" / "weights"
    valid_run.mkdir(parents=True)
    best_pt = valid_run / "best.pt"
    best_pt.write_bytes(b"weights")

    # Simulate newer non-weight folders like videos/ and predictions/
    time.sleep(0.02)
    (runs_dir / "videos" / "demo_1").mkdir(parents=True)
    (runs_dir / "predictions" / "visualizations").mkdir(parents=True)

    found = paths.find_latest_weights(runs_dir)
    assert found == best_pt


def test_write_ultralytics_data_yaml_writes_absolute_dataset_path(tmp_path: Path) -> None:
    out_yaml = tmp_path / "visdrone_runtime.yaml"
    dataset_dir = tmp_path / "custom_dataset"
    written = paths.write_ultralytics_data_yaml(output_path=out_yaml, dataset_dir=dataset_dir)
    assert written == out_yaml
    data = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert Path(data["path"]) == dataset_dir.resolve()
    assert data["nc"] == 10
    assert data["test"] == "images/test_dev"


def test_validate_optimizer_config_rejects_silent_auto() -> None:
    with pytest.raises(ValueError, match="silently overrides"):
        validate_optimizer_config({"name": "auto", "allow_auto": False})

    validate_optimizer_config({"name": "auto", "allow_auto": True})
    validate_optimizer_config({"name": "SGD", "allow_auto": False})
