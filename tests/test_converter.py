"""Unit tests for VisDroneConverter."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from visdrone.data.convert import VisDroneConverter


def test_parse_visdrone_line() -> None:
    converter = VisDroneConverter()
    parsed = converter.parse_visdrone_line("641,697,24,22,1,1,0,0")
    assert parsed is not None
    assert parsed["left"] == 641
    assert parsed["top"] == 697
    assert parsed["width"] == 24
    assert parsed["height"] == 22
    assert parsed["score"] == 1
    assert parsed["class_id"] == 1

    assert converter.parse_visdrone_line("641,697,24") is None
    assert converter.parse_visdrone_line("a,b,c,d,e,f,g,h") is None


def test_filtering_and_ignored_region_rules() -> None:
    converter = VisDroneConverter(filter_ignored=True, min_box_area=4, min_dimension=2)

    valid = {"left": 0, "top": 0, "score": 1, "class_id": 4, "width": 20, "height": 20}
    assert converter.should_keep_object(valid)
    assert converter.classify_object(valid) == (True, "kept")
    assert not converter.is_ignored_region(valid)

    ignored_score = {"left": 1, "top": 2, "score": 0, "class_id": 4, "width": 20, "height": 20}
    assert not converter.should_keep_object(ignored_score)
    assert converter.classify_object(ignored_score) == (False, "filtered_ignored")
    assert converter.is_ignored_region(ignored_score)

    ignored_cls0 = {"left": 5, "top": 5, "score": 1, "class_id": 0, "width": 20, "height": 20}
    assert not converter.should_keep_object(ignored_cls0)
    assert converter.classify_object(ignored_cls0) == (False, "filtered_class")
    assert converter.is_ignored_region(ignored_cls0)

    other_cls = {"left": 5, "top": 5, "score": 1, "class_id": 11, "width": 20, "height": 20}
    assert converter.classify_object(other_cls) == (False, "filtered_class")
    assert not converter.is_ignored_region(other_cls)

    tiny = {"left": 0, "top": 0, "score": 1, "class_id": 4, "width": 1, "height": 1}
    assert converter.classify_object(tiny) == (False, "filtered_size")


def test_coordinate_conversion_and_clamping() -> None:
    converter = VisDroneConverter()
    obj = {"left": 50, "top": 50, "width": 100, "height": 100, "class_id": 4}
    class_id, xc, yc, w, h = converter.convert_to_yolo(obj, 1000, 1000)

    assert class_id == 3
    assert abs(xc - 0.1) < 1e-6
    assert abs(yc - 0.1) < 1e-6
    assert abs(w - 0.1) < 1e-6
    assert abs(h - 0.1) < 1e-6

    out_of_bounds = {"left": 950, "top": 950, "width": 200, "height": 200, "class_id": 1}
    _, xc2, yc2, w2, h2 = converter.convert_to_yolo(out_of_bounds, 1000, 1000)
    assert 0.0 <= xc2 <= 1.0
    assert 0.0 <= yc2 <= 1.0
    assert 0.0 <= w2 <= 1.0
    assert 0.0 <= h2 <= 1.0


def test_class_mapping() -> None:
    converter = VisDroneConverter()
    expected = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9}
    assert expected == converter.CLASS_MAPPING
    assert len(converter.CLASS_NAMES) == 10


def test_full_conversion_and_ignored_capture(tmp_path: Path) -> None:
    converter = VisDroneConverter()
    img_path = tmp_path / "test_image.jpg"
    Image.new("RGB", (100, 100), color="red").save(img_path)

    ann_path = tmp_path / "test_image.txt"
    ann_path.write_text(
        "10,10,20,20,1,4,0,0\n40,40,12,14,0,4,0,0\n60,60,15,16,1,0,0,0\n70,70,10,10,1,11,0,0\n",
        encoding="utf-8",
    )

    out_path = tmp_path / "labels" / "test_image.txt"
    stats = converter.convert_annotation_file(ann_path, img_path, out_path)

    assert stats["total"] == 4
    assert stats["kept"] == 1
    assert stats["filtered_ignored"] == 1
    assert stats["filtered_class"] == 2
    assert stats["ignored_regions"] == [[40, 40, 12, 14], [60, 60, 15, 16]]

    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parts = lines[0].split()
    assert len(parts) == 5
    assert int(parts[0]) == 3


def test_empty_kept_objects_writes_empty_label_file(tmp_path: Path) -> None:
    converter = VisDroneConverter()
    img_path = tmp_path / "bg.jpg"
    Image.new("RGB", (64, 64), color="black").save(img_path)

    ann_path = tmp_path / "bg.txt"
    ann_path.write_text("0,0,10,10,0,0,0,0\n", encoding="utf-8")

    out_path = tmp_path / "bg_yolo.txt"
    stats = converter.convert_annotation_file(ann_path, img_path, out_path)

    assert stats["kept"] == 0
    assert stats["ignored_regions"] == [[0, 0, 10, 10]]
    assert out_path.is_file()
    assert out_path.read_text(encoding="utf-8") == ""
