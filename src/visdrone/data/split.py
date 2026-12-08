"""Sequence-grouped dataset splitting, leakage verification, and YOLO materialization."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tqdm import tqdm

from visdrone.data.convert import VisDroneConverter

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def extract_sequence_id(stem: str) -> str:
    """Extract sequence prefix from a VisDrone image stem (e.g. ``0000006_00159_d_0000001``)."""
    return stem.split("_")[0]


def match_image_annotation_pairs(
    images_dir: Path,
    annotations_dir: Path,
) -> tuple[list[tuple[Path, Path]], list[str]]:
    """Pair image files in ``images_dir`` with ``.txt`` annotations in ``annotations_dir``."""
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not annotations_dir.exists():
        raise FileNotFoundError(f"Annotations directory not found: {annotations_dir}")

    matched: list[tuple[Path, Path]] = []
    skipped: list[str] = []

    for item in sorted(images_dir.iterdir(), key=lambda p: p.name):
        if not item.is_file():
            continue
        if item.suffix.lower() not in IMAGE_EXTENSIONS:
            skipped.append(item.name)
            continue
        ann_path = annotations_dir / f"{item.stem}.txt"
        if not ann_path.is_file():
            skipped.append(item.name)
            continue
        matched.append((item, ann_path))

    return matched, skipped


def build_sequence_grouped_split(
    pairs: Sequence[tuple[Path, Path]],
    val_ratio: float = 0.15,
    seed: int = 42,
    max_single_seq_val_fraction: float = 0.5,
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """Split image-annotation pairs into train/val with zero sequence-prefix overlap."""
    if not pairs:
        raise ValueError("Cannot split empty pair list.")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")

    if val_ratio == 0.0:
        return sorted(pairs, key=lambda p: p[0].name), []

    groups: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for img_path, ann_path in pairs:
        seq_id = extract_sequence_id(img_path.stem)
        groups[seq_id].append((img_path, ann_path))

    if len(groups) < 2:
        raise ValueError(
            "Need at least 2 distinct sequences to produce a leak-free train/val split."
        )

    rng = random.Random(seed)
    ordered_groups = []
    for seq_id in sorted(groups.keys()):
        ordered_groups.append((seq_id, groups[seq_id], rng.random()))

    ordered_groups.sort(key=lambda item: (-len(item[1]), item[2]))

    total_images = len(pairs)
    target_val = round(total_images * val_ratio)

    train_pairs: list[tuple[Path, Path]] = []
    val_pairs: list[tuple[Path, Path]] = []
    val_count = 0

    for _, group_pairs, _ in ordered_groups:
        group_size = len(group_pairs)
        if target_val >= 20 and group_size > max_single_seq_val_fraction * target_val:
            train_pairs.extend(group_pairs)
            continue

        if abs((val_count + group_size) - target_val) < abs(val_count - target_val):
            val_pairs.extend(group_pairs)
            val_count += group_size
        else:
            train_pairs.extend(group_pairs)

    if not val_pairs:
        _smallest_seq_id, smallest_group, _ = min(ordered_groups, key=lambda item: len(item[1]))
        smallest_set = {p[0].name for p in smallest_group}
        val_pairs = [p for p in train_pairs if p[0].name in smallest_set]
        train_pairs = [p for p in train_pairs if p[0].name not in smallest_set]

    train_pairs.sort(key=lambda p: p[0].name)
    val_pairs.sort(key=lambda p: p[0].name)
    return train_pairs, val_pairs


def _sha256_lines(names: Sequence[str]) -> str:
    payload = "\n".join(names).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_split_integrity(
    splits: dict[str, Sequence[str]],
    allow_sequence_overlap_pairs: set[frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Assert zero image overlap and enforce sequence-disjoint splits."""
    split_names = list(splits.keys())
    file_sets = {name: set(splits[name]) for name in split_names}
    seq_sets = {
        name: {extract_sequence_id(Path(fname).stem) for fname in splits[name]}
        for name in split_names
    }

    sequence_overlap_details: dict[str, dict[str, Any]] = {}
    total_seq_overlaps = 0
    test_dev_seq_overlaps = 0

    for i, name_a in enumerate(split_names):
        for name_b in split_names[i + 1 :]:
            file_overlap = file_sets[name_a] & file_sets[name_b]
            if file_overlap:
                sample = sorted(file_overlap)[:5]
                raise ValueError(
                    f"Image overlap between {name_a} and {name_b}: "
                    f"{len(file_overlap)} files (e.g. {sample})"
                )
            seq_overlap = sorted(seq_sets[name_a] & seq_sets[name_b])
            if seq_overlap:
                pair_key = frozenset({name_a, name_b})
                if (
                    allow_sequence_overlap_pairs is None
                    or pair_key not in allow_sequence_overlap_pairs
                ):
                    raise ValueError(
                        f"Sequence leakage between {name_a} and {name_b}: "
                        f"{len(seq_overlap)} sequences (e.g. {seq_overlap[:5]})"
                    )
                overlap_set = set(seq_overlap)
                images_in_second = sum(
                    1
                    for fname in splits[name_b]
                    if extract_sequence_id(Path(fname).stem) in overlap_set
                )
                sequence_overlap_details[f"{name_a}__{name_b}"] = {
                    "sequences": seq_overlap,
                    "sequence_count": len(seq_overlap),
                    "images_in_second_split": images_in_second,
                }
                total_seq_overlaps += len(seq_overlap)
                if "test_dev" in (name_a, name_b):
                    test_dev_seq_overlaps += len(seq_overlap)

    return {
        "counts": {name: len(splits[name]) for name in split_names},
        "unique_sequences": {name: len(seq_sets[name]) for name in split_names},
        "sha256": {name: _sha256_lines(sorted(splits[name])) for name in split_names},
        "sequence_overlaps": total_seq_overlaps,
        "test_dev_sequence_overlaps": test_dev_seq_overlaps,
        "sequence_overlap_details": sequence_overlap_details,
        "file_overlaps": 0,
    }


def _place_image(src: Path, dst: Path, link_mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if link_mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy_fallback"
    if link_mode == "copy":
        shutil.copy2(src, dst)
        return "copy"
    raise ValueError(f"Unsupported link_mode: {link_mode!r}. Expected 'hardlink' or 'copy'.")


def _clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def materialize_yolo_dataset(
    train_pairs: Sequence[tuple[Path, Path]],
    val_pairs: Sequence[tuple[Path, Path]],
    test_pairs: Sequence[tuple[Path, Path]],
    dataset_dir: Path,
    ignored_regions_dir: Path,
    splits_dir: Path,
    converter: VisDroneConverter,
    link_mode: str = "hardlink",
    seed: int = 42,
    val_ratio: float = 0.15,
    use_external_val: bool = False,
    skipped_files: dict[str, list[str]] | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Verify split integrity, materialize YOLO images/labels/ignored regions, and save metadata."""
    split_pairs = {
        "train": sorted(train_pairs, key=lambda p: p[0].name),
        "val": sorted(val_pairs, key=lambda p: p[0].name),
        "test_dev": sorted(test_pairs, key=lambda p: p[0].name),
    }

    split_filenames = {
        name: [img_path.name for img_path, _ in pairs] for name, pairs in split_pairs.items()
    }
    allowed_pairs = {frozenset({"train", "val"})} if use_external_val else None
    integrity = verify_split_integrity(split_filenames, allow_sequence_overlap_pairs=allowed_pairs)

    _clear_dir(dataset_dir / "images")
    _clear_dir(dataset_dir / "labels")
    _clear_dir(ignored_regions_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    conversion_stats: dict[str, dict[str, int]] = {}
    actual_link_modes: dict[str, int] = defaultdict(int)

    for split_name, pairs in split_pairs.items():
        img_out_dir = dataset_dir / "images" / split_name
        lbl_out_dir = dataset_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        agg = {
            "total": 0,
            "kept": 0,
            "filtered_ignored": 0,
            "filtered_class": 0,
            "filtered_size": 0,
        }
        ignored_map: dict[str, list[list[int]]] = {}

        iterator = tqdm(pairs, desc=f"Materializing {split_name}", disable=not show_progress)
        for img_path, ann_path in iterator:
            mode_used = _place_image(img_path, img_out_dir / img_path.name, link_mode)
            actual_link_modes[mode_used] += 1

            lbl_out = lbl_out_dir / f"{img_path.stem}.txt"
            stats = converter.convert_annotation_file(ann_path, img_path, lbl_out)
            for key in agg:
                agg[key] += int(stats[key])

            if stats["ignored_regions"]:
                ignored_map[img_path.stem] = stats["ignored_regions"]

        conversion_stats[split_name] = agg

        ignored_payload = {
            "split": split_name,
            "total_images": len(pairs),
            "images_with_ignored": len(ignored_map),
            "regions": ignored_map,
        }
        with open(ignored_regions_dir / f"{split_name}.json", "w", encoding="utf-8") as f:
            json.dump(ignored_payload, f, indent=2)

    manifest_files = {
        "train": splits_dir / "det_train.txt",
        "val": splits_dir / "det_val.txt",
        "test_dev": splits_dir / "det_test_dev.txt",
    }
    for split_name, out_file in manifest_files.items():
        with open(out_file, "w", encoding="utf-8") as f:
            lines = split_filenames[split_name]
            f.write("\n".join(lines) + ("\n" if lines else ""))

    train_val_total = len(split_pairs["train"]) + len(split_pairs["val"])
    actual_val_ratio = len(split_pairs["val"]) / train_val_total if train_val_total else 0.0

    manifest: dict[str, Any] = {
        "seed": seed,
        "val_ratio_target": val_ratio,
        "val_ratio_actual": round(actual_val_ratio, 6),
        "use_external_val": use_external_val,
        "link_mode_requested": link_mode,
        "link_modes_used": dict(actual_link_modes),
        "counts": integrity["counts"],
        "unique_sequences": integrity["unique_sequences"],
        "sequence_overlaps": integrity["sequence_overlaps"],
        "test_dev_sequence_overlaps": integrity["test_dev_sequence_overlaps"],
        "sequence_overlap_details": integrity["sequence_overlap_details"],
        "file_overlaps": integrity["file_overlaps"],
        "sha256": integrity["sha256"],
        "conversion_stats": conversion_stats,
        "skipped_files": skipped_files or {},
    }

    with open(splits_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest
