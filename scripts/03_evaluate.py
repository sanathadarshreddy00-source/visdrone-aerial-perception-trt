"""Evaluate a trained YOLO detector on validation or held-out test_dev split."""

from __future__ import annotations

import argparse

from visdrone.data import VisDroneConverter
from visdrone.evaluation import evaluate_detector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO detector on VisDrone.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/eval/default.yaml",
        help="Evaluation config YAML path (relative to project root).",
    )
    parser.add_argument("--weights", type=str, default=None, help="Path to checkpoint (.pt).")
    parser.add_argument(
        "--split",
        choices=["val", "test_dev"],
        default=None,
        help="Dataset split to evaluate.",
    )
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference image size.")
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save sample prediction visualizations.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_detector(
        weights_path=args.weights,
        config_path=args.config,
        split=args.split,
        conf=args.conf,
        imgsz=args.imgsz,
        visualize=args.visualize,
    )
    print(f"mAP@0.5:      {metrics.box.map50:.4f} ({metrics.box.map50 * 100:.2f}%)")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f} ({metrics.box.map * 100:.2f}%)")
    print(f"Precision:    {metrics.box.mp:.4f}")
    print(f"Recall:       {metrics.box.mr:.4f}")
    for name, ap in zip(VisDroneConverter.CLASS_NAMES, metrics.box.ap50, strict=True):
        print(f"  {name:18s}: {ap:.4f} ({ap * 100:.2f}%)")


if __name__ == "__main__":
    main()
