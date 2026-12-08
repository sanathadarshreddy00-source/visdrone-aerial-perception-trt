# Developer Guide

Quick reference for working in this repository locally (Windows + RTX 3060) and on Google Colab Pro.

## Environment Setup

This repo uses a local Python 3.10 virtual environment managed with `uv`:

```powershell
uv venv --python 3.10 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

Because `pyproject.toml` installs `visdrone` in editable `src`-layout mode, scripts, tests, and tools work from **any** working directory without setting `PYTHONPATH`.

## Path Resolution & Colab Portability

- `configs/paths.yaml` defines raw dataset folders under `raw.data_root` (default `data/raw/VisDrone2019`) and processed/output folders relative to `PROJECT_ROOT`.
- To override the raw dataset root (e.g., on Google Colab Pro), set `VISDRONE_DATA_ROOT`:
  ```bash
  export VISDRONE_DATA_ROOT=/content/drive/MyDrive/datasets/VisDrone2019
  ```
- Never put machine-specific absolute paths in `configs/visdrone.yaml`; `visdrone.utils.paths.write_ultralytics_data_yaml()` generates `configs/visdrone_runtime.yaml` (gitignored) automatically during training and evaluation.

## Testing & Linting

```powershell
# Fast unit + materialized dataset integrity tests
.venv\Scripts\pytest.exe -v -m "not integration"

# Ultralytics dataloader + GPU inference smoke tests
.venv\Scripts\pytest.exe -v -m integration

# Lint check
.venv\Scripts\ruff.exe check src scripts tests tools
```

## Working Rules

- Never train or tune on `test_dev` (`VisDrone2019-DET-test-dev`); keep `splits/det_test_dev.txt` strictly held out.
- Always use `visdrone.utils.paths` helpers rather than CWD-relative or hardcoded paths.
- Keep `runs/detect/yolov8s_20260224_1745502/` untouched as the v1 historical artifact.
