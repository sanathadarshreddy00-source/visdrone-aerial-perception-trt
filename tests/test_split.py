"""Unit tests for sequence-grouped splitting and leakage verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from visdrone.data import (
    VisDroneConverter,
    build_sequence_grouped_split,
    extract_sequence_id,
    match_image_annotation_pairs,
    materialize_yolo_dataset,
    verify_split_integrity,
)


def _make_synthetic_dataset(root: Path, seq_sizes: dict[str, int]) -> tuple[Path, Path]:
    img_dir = root / "images"
    ann_dir = root / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    for seq_id, count in seq_sizes.items():
        for idx in range(count):
            stem = f"{seq_id}_00000_d_{idx:07d}"
            Image.new("RGB", (64, 64), color="blue").save(img_dir / f"{stem}.jpg")
            (ann_dir / f"{stem}.txt").write_text("10,10,12,12,1,4,0,0\n", encoding="utf-8")
    return img_dir, ann_dir


def test_match_skips_non_image_and_unmatched(tmp_path: Path) -> None:
    img_dir, ann_dir = _make_synthetic_dataset(tmp_path, {"0000001": 3})
    (img_dir / "Untitled.ipynb").write_text("{}", encoding="utf-8")
    Image.new("RGB", (32, 32)).save(img_dir / "orphan.jpg")

    pairs, skipped = match_image_annotation_pairs(img_dir, ann_dir)
    assert len(pairs) == 3
    assert set(skipped) == {"Untitled.ipynb", "orphan.jpg"}


def test_sequence_grouped_split_zero_leakage_and_ratio(tmp_path: Path) -> None:
    seq_sizes = {
        f"{1000 + i:07d}": size for i, size in enumerate([40, 35, 25, 18, 12, 10, 8, 6, 4, 2])
    }
    img_dir, ann_dir = _make_synthetic_dataset(tmp_path, seq_sizes)
    pairs, _ = match_image_annotation_pairs(img_dir, ann_dir)

    train_a, val_a = build_sequence_grouped_split(pairs, val_ratio=0.15, seed=42)
    train_b, val_b = build_sequence_grouped_split(pairs, val_ratio=0.15, seed=42)

    assert [p[0].name for p in train_a] == [p[0].name for p in train_b]
    assert [p[0].name for p in val_a] == [p[0].name for p in val_b]

    train_seqs = {extract_sequence_id(p[0].stem) for p in train_a}
    val_seqs = {extract_sequence_id(p[0].stem) for p in val_a}
    assert train_seqs.isdisjoint(val_seqs)

    actual_ratio = len(val_a) / len(pairs)
    assert 0.10 <= actual_ratio <= 0.22


def test_verify_split_integrity_catches_leakage() -> None:
    with pytest.raises(ValueError, match="Sequence leakage"):
        verify_split_integrity(
            {
                "train": ["0000001_00000_d_0000001.jpg"],
                "val": ["0000001_00000_d_0000002.jpg"],
            }
        )

    with pytest.raises(ValueError, match="Image overlap"):
        verify_split_integrity(
            {
                "train": ["0000001_00000_d_0000001.jpg"],
                "val": ["0000001_00000_d_0000001.jpg"],
            }
        )


def test_verify_split_integrity_allows_audited_external_val_but_blocks_test_dev() -> None:
    allowed = {frozenset({"train", "val"})}
    summary = verify_split_integrity(
        {
            "train": ["0000001_00000_d_0000001.jpg"],
            "val": ["0000001_00000_d_0000002.jpg", "0000002_00000_d_0000001.jpg"],
            "test_dev": ["9999001_00000_d_0000001.jpg"],
        },
        allow_sequence_overlap_pairs=allowed,
    )
    assert summary["sequence_overlaps"] == 1
    assert summary["test_dev_sequence_overlaps"] == 0
    assert summary["sequence_overlap_details"]["train__val"]["sequence_count"] == 1
    assert summary["sequence_overlap_details"]["train__val"]["images_in_second_split"] == 1

    with pytest.raises(ValueError, match="Sequence leakage between train and test_dev"):
        verify_split_integrity(
            {
                "train": ["0000001_00000_d_0000001.jpg"],
                "val": ["0000002_00000_d_0000001.jpg"],
                "test_dev": ["0000001_00000_d_0000003.jpg"],
            },
            allow_sequence_overlap_pairs=allowed,
        )


def test_external_val_mode_keeps_100_percent_train(tmp_path: Path) -> None:
    img_dir, ann_dir = _make_synthetic_dataset(tmp_path, {"0000001": 4, "0000002": 6})
    pairs, _ = match_image_annotation_pairs(img_dir, ann_dir)
    train_pairs, val_pairs = build_sequence_grouped_split(pairs, val_ratio=0.0, seed=42)
    assert len(train_pairs) == 10
    assert val_pairs == []


def test_materialize_yolo_dataset_outputs_and_manifest(tmp_path: Path) -> None:
    img_dir, ann_dir = _make_synthetic_dataset(
        tmp_path / "raw",
        {"0000001": 4, "0000002": 4, "0000003": 2},
    )
    test_img_dir, test_ann_dir = _make_synthetic_dataset(
        tmp_path / "test_raw",
        {"9999001": 3},
    )
    pairs, _ = match_image_annotation_pairs(img_dir, ann_dir)
    test_pairs, _ = match_image_annotation_pairs(test_img_dir, test_ann_dir)
    train_pairs, val_pairs = build_sequence_grouped_split(pairs, val_ratio=0.2, seed=42)

    dataset_dir = tmp_path / "dataset"
    ignored_dir = dataset_dir / "ignored_regions"
    splits_dir = tmp_path / "splits"

    manifest = materialize_yolo_dataset(
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        test_pairs=test_pairs,
        dataset_dir=dataset_dir,
        ignored_regions_dir=ignored_dir,
        splits_dir=splits_dir,
        converter=VisDroneConverter(),
        link_mode="copy",
        seed=42,
        val_ratio=0.2,
        show_progress=False,
    )

    assert manifest["sequence_overlaps"] == 0
    assert manifest["file_overlaps"] == 0
    assert (splits_dir / "det_train.txt").is_file()
    assert (splits_dir / "det_val.txt").is_file()
    assert (splits_dir / "det_test_dev.txt").is_file()
    saved = json.loads((splits_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert saved["sha256"]["train"] == manifest["sha256"]["train"]
    assert (ignored_dir / "val.json").is_file()
