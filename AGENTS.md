# Agent Engineering Rules

Strict operational rules for coding agents working in this repository.
For project history, design rationale, and sprint context, read [DECISIONS.md](DECISIONS.md).
For setup and CLI commands, read [README.md](README.md) and [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md).

## 1. Architecture & Modularity Contracts

- **Package boundary:** `src/visdrone/` owns all reusable Python logic (`src`-layout). `scripts/` must remain thin `argparse` CLI wrappers with zero business logic and zero `sys.path.insert` hacks.
- **Language boundary:** Python (`src/visdrone/`) handles data prep, training, evaluation, and parity reference; C++17 (`cpp/`, Sprints 3–4) owns production TensorRT inference, latency benchmarking, and MOT + CMC.
- **Path resolution:** Resolve every path via `visdrone.utils.paths` (`PROJECT_ROOT`, `resolve_config_path`, `load_paths`). Never rely on CWD-relative paths or hardcode machine-local drive letters (e.g. `E:\`). Keep `VISDRONE_DATA_ROOT` working for Colab Pro and multi-machine portability.
- **Config-faithful execution:** Never silently override YAML hyperparameters in Python code. `optimizer.name: "auto"` is rejected unless `optimizer.allow_auto: true` is explicitly set. Every training/eval run must persist its resolved config, git commit SHA, and split SHA-256 hashes.
- **Single-purpose modules:** Keep functions small, typed, and free of duplicated logic. Do not leave unused imports, dead config keys, or leftover scratch files.

## 2. Data & Evaluation Integrity

- **Held-out test protection:** `DET-test-dev` (`splits/det_test_dev.txt`) is strictly held out. Never train, tune hyperparameters, or run early stopping on `test_dev`.
- **Leakage gate:** Every dataset preparation change must pass `verify_split_integrity()` with `0` file overlap everywhere and `0` sequence-prefix overlap against `test_dev`. Any upstream `train__val` sequence overlap when using external `DET-val` must be explicitly audited in `splits/split_manifest.json`.
- **Honest reporting:** Report overall mAP, per-class AP, COCO size-bucketed `AP_S`/`AP_M`/`AP_L`, latency (mean/p50/p95 ms + FPS), and precision parity deltas (FP32/FP16/INT8) where applicable. Flag limitations, failure modes, and leakage plainly without hype.
- **Canonical artifact preservation:** Never overwrite or delete `runs/detect/yolov8s_20260224_1745502/` (v1 baseline reference) or `runs/detect/videos/demo_20260224_224656/`.

## 3. Core Algorithm Ownership

- For core perception algorithms—including SAHI/WBF tiling fusion, Kalman/EKF state estimation, two-stage IoU/Hungarian association, optical-flow CMC homography, and HOTA/MOTA metric computation—build the module interfaces, type contracts, and unit tests first, then pause for user review or implementation unless explicitly instructed to write the core algorithm.

## 4. Git Discipline (Solo Atomic Workflow on `main`)

- **No unapproved git writes:** Never run `git commit`, `git push`, `git reset --hard`, `git rebase`, or `git commit --amend` unless the user explicitly instructs you to.
- **Atomic commits:** Group changes by one logical concern using Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`). Never mix structural refactors with hyperparameter or metric changes.
- **Pre-commit handoff:** Before proposing any commit, run and show `git status --short` and `git diff --stat` alongside exact verification outputs for user review.
- **Ignore discipline:** Never commit raw/materialized datasets (`data/raw/`, `dataset/`), `.venv/`, caches, or unapproved binaries (`*.pt` except tracked canonical weights, `*.onnx`, `*.engine`, `*.mp4`).

## 5. Testing & Definition of Done

- Every new Python module or bug fix must include deterministic, CPU-only `pytest` unit tests using `tmp_path` fixtures (no raw dataset required).
- Keep fast unit tests deselected from `@pytest.mark.integration` so CI runs cleanly without GPUs or large datasets.
- Never report a task complete until you have run and observed passing post-edit outputs for:
  - `.venv\Scripts\ruff.exe check src scripts tests tools` (0 errors)
  - `.venv\Scripts\pytest.exe -v -m "not integration"` (0 failures)
  - `.venv\Scripts\pytest.exe -v -m integration` (when touching Ultralytics, `configs/`, or weights) and `ctest` (when touching `cpp/`).
- Document every non-obvious design trade-off in [DECISIONS.md](DECISIONS.md).
