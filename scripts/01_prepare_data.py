"""Prepare leak-free YOLO dataset from VisDrone2019-DET-train and DET-test-dev."""

from __future__ import annotations

import argparse
import random

import yaml

from visdrone.data import (
    VisDroneConverter,
    build_sequence_grouped_split,
    match_image_annotation_pairs,
    materialize_yolo_dataset,
)
from visdrone.utils import paths
from visdrone.utils.logging import setup_logger
from visdrone.utils.reproducibility import set_seed
from visdrone.utils.visualization import visualize_annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert VisDrone annotations and build sequence-grouped leak-free splits."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train/baseline_640.yaml",
        help="Training/data config YAML path (relative to project root).",
    )
    parser.add_argument("--val-ratio", type=float, default=None, help="Override validation ratio.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--link-mode",
        choices=["hardlink", "copy"],
        default=None,
        help="How to place images into dataset/ (hardlink or copy).",
    )
    parser.add_argument(
        "--use-external-val",
        action="store_true",
        default=None,
        help="Use configured raw.det_val_* as val split and 100% of DET-train for train.",
    )
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=0,
        help="Generate N side-by-side VisDrone-vs-YOLO verification plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = paths.resolve_config_path(args.config)
    with open(cfg_path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    seed = int(args.seed if args.seed is not None else config.get("split", {}).get("seed", 42))
    val_ratio = float(
        args.val_ratio
        if args.val_ratio is not None
        else config.get("split", {}).get("val_ratio", 0.15)
    )
    link_mode = str(
        args.link_mode
        if args.link_mode is not None
        else config.get("split", {}).get("link_mode", "hardlink")
    )
    use_external_val = (
        bool(args.use_external_val)
        if args.use_external_val is not None
        else bool(config.get("data", {}).get("use_external_val", False))
    )

    set_seed(seed)
    logger = setup_logger("prepare_data")

    if paths.DET_TRAIN_IMAGES is None or paths.DET_TRAIN_ANNOTATIONS is None:
        raise RuntimeError(
            "det_train_images / det_train_annotations must be set in configs/paths.yaml"
        )
    if paths.DET_TEST_DEV_IMAGES is None or paths.DET_TEST_DEV_ANNOTATIONS is None:
        raise RuntimeError(
            "det_test_dev_images / det_test_dev_annotations must be set in configs/paths.yaml"
        )

    det_train_pairs, skipped_train = match_image_annotation_pairs(
        paths.DET_TRAIN_IMAGES, paths.DET_TRAIN_ANNOTATIONS
    )
    det_test_pairs, skipped_test = match_image_annotation_pairs(
        paths.DET_TEST_DEV_IMAGES, paths.DET_TEST_DEV_ANNOTATIONS
    )
    logger.info("Matched DET-train=%d (skipped=%s)", len(det_train_pairs), skipped_train)
    logger.info("Matched DET-test-dev=%d (skipped=%s)", len(det_test_pairs), skipped_test)

    skipped_ext: list[str] = []
    if use_external_val:
        if paths.DET_VAL_IMAGES is None or paths.DET_VAL_ANNOTATIONS is None:
            raise RuntimeError(
                "use_external_val=True requires det_val_images and "
                "det_val_annotations in configs/paths.yaml"
            )
        train_pairs = det_train_pairs
        val_pairs, skipped_ext = match_image_annotation_pairs(
            paths.DET_VAL_IMAGES, paths.DET_VAL_ANNOTATIONS
        )
    else:
        train_pairs, val_pairs = build_sequence_grouped_split(
            det_train_pairs, val_ratio=val_ratio, seed=seed
        )

    filt_cfg = config.get("data_filtering", {})
    converter = VisDroneConverter(
        filter_ignored=bool(filt_cfg.get("filter_ignored", True)),
        min_box_area=int(filt_cfg.get("min_box_area", 4)),
        min_dimension=int(filt_cfg.get("min_dimension", 2)),
    )

    manifest = materialize_yolo_dataset(
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        test_pairs=det_test_pairs,
        dataset_dir=paths.DATASET,
        ignored_regions_dir=paths.IGNORED_REGIONS,
        splits_dir=paths.SPLITS,
        converter=converter,
        link_mode=link_mode,
        seed=seed,
        val_ratio=val_ratio,
        use_external_val=use_external_val,
        skipped_files={
            "det_train": skipped_train,
            "det_val_external": skipped_ext,
            "det_test_dev": skipped_test,
        },
    )

    print(
        f"Prepared dataset: counts={manifest['counts']} | "
        f"unique_sequences={manifest['unique_sequences']} | "
        f"val_ratio_actual={manifest['val_ratio_actual']:.4f} | "
        f"sequence_overlaps={manifest['sequence_overlaps']} | "
        f"test_dev_overlaps={manifest['test_dev_sequence_overlaps']}"
    )

    if args.verify_samples > 0:
        paths.ensure_dirs(paths.VERIFICATION)
        sample_pool = list(train_pairs) + list(val_pairs)
        samples = random.sample(sample_pool, min(args.verify_samples, len(sample_pool)))
        for img_path, ann_path in samples:
            split_sub = (
                "train"
                if (paths.DATASET / "labels" / "train" / f"{img_path.stem}.txt").is_file()
                else "val"
            )
            yolo_lbl = paths.DATASET / "labels" / split_sub / f"{img_path.stem}.txt"
            out_png = paths.VERIFICATION / f"verify_{img_path.stem}.png"
            visualize_annotations(
                img_path=img_path,
                visdrone_ann_path=ann_path,
                yolo_ann_path=yolo_lbl,
                save_path=out_png,
                show=False,
            )


if __name__ == "__main__":
    main()
