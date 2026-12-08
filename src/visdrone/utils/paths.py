"""Central path loader and runtime YAML utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATHS_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"


def _resolve_root_override() -> Path:
    env_root = os.environ.get("VISDRONE_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return PROJECT_ROOT


def _resolve_path(base: Path, raw_value: str | None) -> Path | None:
    if raw_value is None:
        return None
    p = Path(raw_value)
    if p.is_absolute():
        return p.resolve()
    return (base / p).resolve()


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved project paths loaded from ``configs/paths.yaml``."""

    project_root: Path
    data_root: Path
    det_train_images: Path | None
    det_train_annotations: Path | None
    det_val_images: Path | None
    det_val_annotations: Path | None
    det_test_dev_images: Path | None
    det_test_dev_annotations: Path | None
    vid_val_sequences: Path | None
    vid_val_annotations: Path | None
    dataset: Path
    ignored_regions: Path
    splits: Path
    predictions: Path
    verification: Path
    videos: Path
    logs: Path
    runs_project: Path


def load_paths(
    config_path: Path | None = None,
    data_root_override: Path | None = None,
    project_root_override: Path | None = None,
) -> ProjectPaths:
    """Load and resolve paths from ``configs/paths.yaml`` with optional env/arg overrides."""
    proj_root = (
        Path(project_root_override).resolve()
        if project_root_override is not None
        else _resolve_root_override()
    )
    cfg_file = (
        Path(config_path).resolve()
        if config_path is not None
        else proj_root / "configs" / "paths.yaml"
    )
    if not cfg_file.exists():
        raise FileNotFoundError(f"paths config not found: {cfg_file}")

    with open(cfg_file, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_cfg = cfg.get("raw", {})
    proc_cfg = cfg.get("processed", {})
    out_cfg = cfg.get("outputs", {})
    log_cfg = cfg.get("logging", {})

    env_data_root = os.environ.get("VISDRONE_DATA_ROOT")
    if data_root_override is not None:
        data_root = Path(data_root_override).resolve()
    elif env_data_root:
        data_root = Path(env_data_root).resolve()
    else:
        data_root = _resolve_path(proj_root, raw_cfg.get("data_root", "data/raw/VisDrone2019"))
        assert data_root is not None

    return ProjectPaths(
        project_root=proj_root,
        data_root=data_root,
        det_train_images=_resolve_path(data_root, raw_cfg.get("det_train_images")),
        det_train_annotations=_resolve_path(data_root, raw_cfg.get("det_train_annotations")),
        det_val_images=_resolve_path(data_root, raw_cfg.get("det_val_images")),
        det_val_annotations=_resolve_path(data_root, raw_cfg.get("det_val_annotations")),
        det_test_dev_images=_resolve_path(data_root, raw_cfg.get("det_test_dev_images")),
        det_test_dev_annotations=_resolve_path(data_root, raw_cfg.get("det_test_dev_annotations")),
        vid_val_sequences=_resolve_path(data_root, raw_cfg.get("vid_val_sequences")),
        vid_val_annotations=_resolve_path(data_root, raw_cfg.get("vid_val_annotations")),
        dataset=_resolve_path(proj_root, proc_cfg.get("dataset", "dataset")),
        ignored_regions=_resolve_path(
            proj_root, proc_cfg.get("ignored_regions", "dataset/ignored_regions")
        ),
        splits=_resolve_path(proj_root, proc_cfg.get("splits", "splits")),
        predictions=_resolve_path(proj_root, out_cfg.get("predictions", "runs/detect/predictions")),
        verification=_resolve_path(
            proj_root, out_cfg.get("verification", "runs/detect/verification")
        ),
        videos=_resolve_path(proj_root, out_cfg.get("videos", "runs/detect/videos")),
        logs=_resolve_path(proj_root, log_cfg.get("logs", "logs")),
        runs_project=_resolve_path(proj_root, log_cfg.get("runs_project", "runs/detect")),
    )


def resolve_config_path(path_like: str | Path, project_root: Path | None = None) -> Path:
    """Resolve a config or asset path relative to ``PROJECT_ROOT`` (never CWD)."""
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    p = Path(path_like)
    if p.is_absolute():
        return p
    return (root / p).resolve()


def write_ultralytics_data_yaml(
    template_path: Path | None = None,
    output_path: Path | None = None,
    dataset_dir: Path | None = None,
) -> Path:
    """Materialize an absolute-path runtime dataset YAML for Ultralytics."""
    tpl = (
        resolve_config_path(template_path)
        if template_path is not None
        else PROJECT_ROOT / "configs" / "visdrone.yaml"
    )
    if not tpl.exists():
        raise FileNotFoundError(f"Dataset YAML template not found: {tpl}")

    with open(tpl, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f) or {}

    resolved_dataset = Path(dataset_dir).resolve() if dataset_dir is not None else DATASET
    data_cfg["path"] = str(resolved_dataset)

    out = (
        resolve_config_path(output_path)
        if output_path is not None
        else PROJECT_ROOT / "configs" / "visdrone_runtime.yaml"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False)
    return out


def find_latest_weights(runs_project: Path | None = None) -> Path:
    """Locate the newest trained ``best.pt`` (or ``last.pt``) under ``runs_project``."""
    root = Path(runs_project).resolve() if runs_project is not None else RUNS_PROJECT
    if not root.exists():
        raise FileNotFoundError(f"Runs project directory not found: {root}")

    candidates: list[tuple[float, Path]] = []
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        weights_dir = run_dir / "weights"
        if not weights_dir.is_dir():
            continue
        best = weights_dir / "best.pt"
        last = weights_dir / "last.pt"
        if best.is_file():
            candidates.append((run_dir.stat().st_mtime, best))
        elif last.is_file():
            candidates.append((run_dir.stat().st_mtime, last))
        else:
            pts = sorted(weights_dir.glob("*.pt"))
            if pts:
                candidates.append((run_dir.stat().st_mtime, pts[0]))

    if not candidates:
        raise FileNotFoundError(f"No trained weights (weights/*.pt) found under {root}")

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def ensure_dirs(*dir_paths: Path | None) -> None:
    """Create directories for the provided Path objects if they do not exist."""
    for p in dir_paths:
        if p is None:
            continue
        Path(p).mkdir(parents=True, exist_ok=True)


_DEFAULT = load_paths()

DATA_ROOT = _DEFAULT.data_root
DET_TRAIN_IMAGES = _DEFAULT.det_train_images
DET_TRAIN_ANNOTATIONS = _DEFAULT.det_train_annotations
DET_VAL_IMAGES = _DEFAULT.det_val_images
DET_VAL_ANNOTATIONS = _DEFAULT.det_val_annotations
DET_TEST_DEV_IMAGES = _DEFAULT.det_test_dev_images
DET_TEST_DEV_ANNOTATIONS = _DEFAULT.det_test_dev_annotations
VID_VAL_SEQUENCES = _DEFAULT.vid_val_sequences
VID_VAL_ANNOTATIONS = _DEFAULT.vid_val_annotations
DATASET = _DEFAULT.dataset
IGNORED_REGIONS = _DEFAULT.ignored_regions
SPLITS = _DEFAULT.splits
PREDICTIONS = _DEFAULT.predictions
VERIFICATION = _DEFAULT.verification
VIDEOS = _DEFAULT.videos
LOGS = _DEFAULT.logs
RUNS_PROJECT = _DEFAULT.runs_project

__all__ = [
    "DATASET",
    "DATA_ROOT",
    "DET_TEST_DEV_ANNOTATIONS",
    "DET_TEST_DEV_IMAGES",
    "DET_TRAIN_ANNOTATIONS",
    "DET_TRAIN_IMAGES",
    "DET_VAL_ANNOTATIONS",
    "DET_VAL_IMAGES",
    "IGNORED_REGIONS",
    "LOGS",
    "PREDICTIONS",
    "PROJECT_ROOT",
    "RUNS_PROJECT",
    "SPLITS",
    "VERIFICATION",
    "VIDEOS",
    "VID_VAL_ANNOTATIONS",
    "VID_VAL_SEQUENCES",
    "ProjectPaths",
    "ensure_dirs",
    "find_latest_weights",
    "load_paths",
    "resolve_config_path",
    "write_ultralytics_data_yaml",
]
