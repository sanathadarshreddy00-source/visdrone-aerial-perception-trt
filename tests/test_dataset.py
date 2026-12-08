"""Validation tests for the materialized dataset and split manifests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from visdrone.data import extract_sequence_id, verify_split_integrity
from visdrone.utils import paths


def _load_split_manifest() -> dict:
    manifest_path = paths.SPLITS / "split_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Split manifest not generated yet; run scripts/01_prepare_data.py first.")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _require_materialized() -> dict:
    manifest = _load_split_manifest()
    if not (paths.DATASET / "images" / "train").is_dir():
        pytest.skip("Materialized dataset/ directory not present (expected in CI).")
    return manifest


def test_directory_structure_and_manifest_counts() -> None:
    manifest = _require_materialized()
    counts = manifest["counts"]
    assert counts["train"] > 0
    assert counts["val"] > 0
    assert counts["test_dev"] > 0

    for split_name, expected_count in counts.items():
        img_dir = paths.DATASET / "images" / split_name
        lbl_dir = paths.DATASET / "labels" / split_name
        assert img_dir.is_dir(), f"Missing {img_dir}"
        assert lbl_dir.is_dir(), f"Missing {lbl_dir}"

        imgs = list(img_dir.glob("*.jpg"))
        lbls = list(lbl_dir.glob("*.txt"))
        assert len(imgs) == expected_count
        assert len(lbls) == expected_count
        assert {p.stem for p in imgs} == {p.stem for p in lbls}


def test_zero_sequence_leakage_across_saved_manifests() -> None:
    manifest = _load_split_manifest()
    assert manifest["file_overlaps"] == 0
    assert manifest["test_dev_sequence_overlaps"] == 0

    split_files = {
        "train": (paths.SPLITS / "det_train.txt").read_text(encoding="utf-8").splitlines(),
        "val": (paths.SPLITS / "det_val.txt").read_text(encoding="utf-8").splitlines(),
        "test_dev": (paths.SPLITS / "det_test_dev.txt").read_text(encoding="utf-8").splitlines(),
    }
    split_files = {k: [line.strip() for line in v if line.strip()] for k, v in split_files.items()}

    train_seqs = {extract_sequence_id(Path(f).stem) for f in split_files["train"]}
    val_seqs = {extract_sequence_id(Path(f).stem) for f in split_files["val"]}
    test_seqs = {extract_sequence_id(Path(f).stem) for f in split_files["test_dev"]}
    assert (train_seqs | val_seqs).isdisjoint(test_seqs)

    if manifest["use_external_val"]:
        integrity = verify_split_integrity(
            split_files, allow_sequence_overlap_pairs={frozenset({"train", "val"})}
        )
        assert integrity["counts"] == manifest["counts"]
        assert integrity["sequence_overlap_details"] == manifest["sequence_overlap_details"]
    else:
        integrity = verify_split_integrity(split_files)
        assert manifest["sequence_overlaps"] == 0
        assert train_seqs.isdisjoint(val_seqs)
        assert integrity["counts"] == manifest["counts"]


def test_label_format_and_ignored_regions_schema() -> None:
    _require_materialized()
    for split_name in ("train", "val", "test_dev"):
        sample_labels = sorted((paths.DATASET / "labels" / split_name).glob("*.txt"))[:25]
        for label_path in sample_labels:
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.strip().split()
                assert len(parts) == 5
                cls_id = int(parts[0])
                coords = [float(v) for v in parts[1:]]
                assert 0 <= cls_id <= 9
                assert all(0.0 <= val <= 1.0 for val in coords)

        ignored_path = paths.IGNORED_REGIONS / f"{split_name}.json"
        assert ignored_path.is_file()
        ignored = json.loads(ignored_path.read_text(encoding="utf-8"))
        assert ignored["split"] == split_name
        assert isinstance(ignored["regions"], dict)


def test_visdrone_template_has_no_hardcoded_local_drive() -> None:
    cfg = yaml.safe_load(
        (paths.PROJECT_ROOT / "configs" / "visdrone.yaml").read_text(encoding="utf-8")
    )
    assert not Path(cfg["path"]).is_absolute()
    assert cfg["nc"] == 10
    assert len(cfg["names"]) == 10
