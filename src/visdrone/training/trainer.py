"""Config-faithful Ultralytics YOLO training runner."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from visdrone.utils import paths
from visdrone.utils.logging import save_experiment_config
from visdrone.utils.reproducibility import set_seed

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def load_train_config(config_path: Path | str) -> dict[str, Any]:
    """Load a training YAML configuration relative to ``PROJECT_ROOT``."""
    resolved = paths.resolve_config_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Training config not found: {resolved}")
    with open(resolved, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def validate_optimizer_config(optimizer_cfg: dict[str, Any]) -> None:
    """Reject silent ``optimizer='auto'`` fallback unless explicitly allowed."""
    opt_name = str(optimizer_cfg.get("name", ""))
    allow_auto = bool(optimizer_cfg.get("allow_auto", False))
    if opt_name.lower() == "auto" and not allow_auto:
        raise ValueError(
            "optimizer.name='auto' silently overrides lr0/momentum in Ultralytics. "
            "Set an explicit optimizer (e.g. 'SGD' or 'AdamW') or set optimizer.allow_auto=true."
        )


def _read_split_hashes() -> dict[str, Any] | None:
    manifest_path = paths.SPLITS / "split_manifest.json"
    if not manifest_path.is_file():
        return None
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    return {
        "counts": manifest.get("counts"),
        "sha256": manifest.get("sha256"),
        "sequence_overlaps": manifest.get("sequence_overlaps"),
    }


def train_detector(
    config_path: Path | str = "configs/train/baseline_640.yaml",
    overrides: dict[str, Any] | None = None,
) -> Any:
    """Train a YOLO detector strictly according to YAML config + CLI overrides."""
    from ultralytics import YOLO

    config = load_train_config(config_path)
    overrides = overrides or {}

    if overrides.get("model"):
        config["model"]["name"] = overrides["model"]
    if overrides.get("epochs") is not None:
        config["training"]["epochs"] = int(overrides["epochs"])
    if overrides.get("imgsz") is not None:
        config["training"]["imgsz"] = int(overrides["imgsz"])
    if overrides.get("batch") is not None:
        config["training"]["batch"] = int(overrides["batch"])
    if overrides.get("workers") is not None:
        config["data"]["workers"] = int(overrides["workers"])
    if overrides.get("device") is not None:
        config["training"]["device"] = overrides["device"]

    validate_optimizer_config(config.get("optimizer", {}))

    set_seed(int(config["seed"]))

    template_yaml = paths.resolve_config_path(config["data"]["yaml_path"])
    runtime_data_yaml = paths.write_ultralytics_data_yaml(template_path=template_yaml)

    model_name = str(config["model"]["name"])
    model_ref = model_name if model_name.endswith(".pt") else f"{model_name}.pt"
    model = YOLO(model_ref)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = model_name.removesuffix(".pt")
    experiment_name = f"{stem}_{timestamp}"

    project_dir = paths.resolve_config_path(config["logging"]["project"])
    run_dir = project_dir / experiment_name
    paths.ensure_dirs(run_dir, paths.LOGS)

    metadata = {
        "config_path": str(paths.resolve_config_path(config_path)),
        "runtime_data_yaml": str(runtime_data_yaml),
        "split_manifest": _read_split_hashes(),
    }
    save_experiment_config(config, run_dir, metadata=metadata)

    opt_cfg = config["optimizer"]
    aug_cfg = config["augmentation"]
    loss_cfg = config["loss"]
    inf_cfg = config["inference"]
    log_cfg = config["logging"]
    trn_cfg = config["training"]
    data_cfg = config["data"]

    results = model.train(
        data=str(runtime_data_yaml),
        epochs=int(trn_cfg["epochs"]),
        imgsz=int(trn_cfg["imgsz"]),
        batch=int(trn_cfg["batch"]),
        device=trn_cfg["device"],
        close_mosaic=int(trn_cfg.get("close_mosaic", 10)),
        optimizer=opt_cfg["name"],
        lr0=float(opt_cfg["lr0"]),
        lrf=float(opt_cfg["lrf"]),
        cos_lr=bool(opt_cfg.get("cos_lr", False)),
        momentum=float(opt_cfg["momentum"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        warmup_epochs=float(opt_cfg["warmup_epochs"]),
        warmup_momentum=float(opt_cfg["warmup_momentum"]),
        warmup_bias_lr=float(opt_cfg["warmup_bias_lr"]),
        hsv_h=float(aug_cfg["hsv_h"]),
        hsv_s=float(aug_cfg["hsv_s"]),
        hsv_v=float(aug_cfg["hsv_v"]),
        degrees=float(aug_cfg["degrees"]),
        translate=float(aug_cfg["translate"]),
        scale=float(aug_cfg["scale"]),
        shear=float(aug_cfg["shear"]),
        perspective=float(aug_cfg["perspective"]),
        flipud=float(aug_cfg["flipud"]),
        fliplr=float(aug_cfg["fliplr"]),
        mosaic=float(aug_cfg["mosaic"]),
        mixup=float(aug_cfg["mixup"]),
        copy_paste=float(aug_cfg["copy_paste"]),
        box=float(loss_cfg["box"]),
        cls=float(loss_cfg["cls"]),
        dfl=float(loss_cfg["dfl"]),
        conf=float(inf_cfg["conf"]),
        iou=float(inf_cfg["iou"]),
        max_det=int(inf_cfg["max_det"]),
        project=str(project_dir),
        name=experiment_name,
        exist_ok=bool(log_cfg["exist_ok"]),
        plots=bool(log_cfg["plots"]),
        save_json=bool(log_cfg["save_json"]),
        save=bool(trn_cfg["save"]),
        save_period=int(trn_cfg["save_period"]),
        amp=bool(trn_cfg["amp"]),
        patience=int(trn_cfg["patience"]),
        workers=int(data_cfg["workers"]),
        cache=data_cfg["cache"],
        verbose=bool(log_cfg["verbose"]),
        seed=int(config["seed"]),
        deterministic=bool(config["deterministic"]),
    )
    return results
