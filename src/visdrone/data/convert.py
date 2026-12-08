"""Convert VisDrone annotations to YOLO format and extract ignored regions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from PIL import Image


class VisDroneConverter:
    """Convert VisDrone annotations to YOLO format.

    VisDrone format:
        ``<left>,<top>,<width>,<height>,<score>,<class_id>,<truncation>,<occlusion>``
    YOLO format:
        ``<class_id> <x_center> <y_center> <width> <height>`` (normalized to [0, 1])
    """

    CLASS_MAPPING: ClassVar[dict[int, int]] = {
        1: 0,  # pedestrian
        2: 1,  # people
        3: 2,  # bicycle
        4: 3,  # car
        5: 4,  # van
        6: 5,  # truck
        7: 6,  # tricycle
        8: 7,  # awning-tricycle
        9: 8,  # bus
        10: 9,  # motor
    }

    CLASS_NAMES: ClassVar[list[str]] = [
        "pedestrian",
        "people",
        "bicycle",
        "car",
        "van",
        "truck",
        "tricycle",
        "awning-tricycle",
        "bus",
        "motor",
    ]

    def __init__(
        self,
        filter_ignored: bool = True,
        min_box_area: int = 4,
        min_dimension: int = 2,
    ) -> None:
        self.filter_ignored = filter_ignored
        self.min_box_area = min_box_area
        self.min_dimension = min_dimension

    def parse_visdrone_line(self, line: str) -> dict[str, int] | None:
        """Parse one line of VisDrone annotation into an integer field dict."""
        parts = line.strip().split(",")
        if len(parts) != 8:
            return None

        try:
            left, top, width, height, score, class_id, truncation, occlusion = map(int, parts)
        except ValueError:
            return None

        return {
            "left": left,
            "top": top,
            "width": width,
            "height": height,
            "score": score,
            "class_id": class_id,
            "truncation": truncation,
            "occlusion": occlusion,
        }

    @staticmethod
    def is_ignored_region(obj: dict[str, int]) -> bool:
        """Return True if annotation represents a VisDrone ignored region."""
        return (
            (obj["class_id"] == 0 or obj["score"] == 0) and obj["width"] > 0 and obj["height"] > 0
        )

    def classify_object(self, obj: dict[str, int]) -> tuple[bool, str]:
        """Classify a parsed object as kept or filtered with a specific reason."""
        if self.filter_ignored and obj["score"] == 0:
            return False, "filtered_ignored"

        if obj["class_id"] == 0 or obj["class_id"] == 11:
            return False, "filtered_class"

        if obj["class_id"] not in self.CLASS_MAPPING:
            return False, "filtered_class"

        area = obj["width"] * obj["height"]
        if (
            area < self.min_box_area
            or obj["width"] < self.min_dimension
            or obj["height"] < self.min_dimension
        ):
            return False, "filtered_size"

        return True, "kept"

    def should_keep_object(self, obj: dict[str, int]) -> bool:
        """Apply filtering rules to determine if an object should be kept."""
        keep, _ = self.classify_object(obj)
        return keep

    def convert_to_yolo(
        self,
        obj: dict[str, int],
        img_width: int,
        img_height: int,
    ) -> tuple[int, float, float, float, float]:
        """Convert VisDrone bbox to normalized YOLO format."""
        x_center = (obj["left"] + obj["width"] / 2) / img_width
        y_center = (obj["top"] + obj["height"] / 2) / img_height
        norm_width = obj["width"] / img_width
        norm_height = obj["height"] / img_height

        yolo_class = self.CLASS_MAPPING[obj["class_id"]]

        x_center = float(np.clip(x_center, 0.0, 1.0))
        y_center = float(np.clip(y_center, 0.0, 1.0))
        norm_width = float(np.clip(norm_width, 0.0, 1.0))
        norm_height = float(np.clip(norm_height, 0.0, 1.0))

        return yolo_class, x_center, y_center, norm_width, norm_height

    def convert_annotation_file(
        self,
        ann_path: Path,
        img_path: Path,
        output_path: Path,
    ) -> dict[str, Any]:
        """Convert a single VisDrone annotation file to YOLO format and extract ignored boxes."""
        try:
            with Image.open(img_path) as img:
                img_width, img_height = img.size
        except Exception as e:
            raise ValueError(f"Could not read image {img_path}: {e}") from e

        with open(ann_path, encoding="utf-8") as f:
            lines = f.readlines()

        stats: dict[str, Any] = {
            "total": 0,
            "kept": 0,
            "filtered_ignored": 0,
            "filtered_class": 0,
            "filtered_size": 0,
            "ignored_regions": [],
        }

        yolo_annotations: list[tuple[int, float, float, float, float]] = []

        for line in lines:
            if not line.strip():
                continue

            stats["total"] += 1
            obj = self.parse_visdrone_line(line)
            if obj is None:
                continue

            if self.is_ignored_region(obj):
                stats["ignored_regions"].append(
                    [obj["left"], obj["top"], obj["width"], obj["height"]]
                )

            keep, reason = self.classify_object(obj)
            if not keep:
                stats[reason] += 1
                continue

            yolo_annotations.append(self.convert_to_yolo(obj, img_width, img_height))
            stats["kept"] += 1

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(
                f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n"
                for class_id, x, y, w, h in yolo_annotations
            )

        return stats
