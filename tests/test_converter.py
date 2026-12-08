"""
Test Suite 1: Converter Functionality

Tests the VisDroneConverter class to ensure correct annotation processing.

Usage:
    python tests/test_converter.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.convert import VisDroneConverter
import tempfile
from PIL import Image
import numpy as np


def test_parse_visdrone_line():
    """Test parsing of VisDrone annotation line."""
    print("\n[TEST 1] Parsing VisDrone annotation line...")
    
    converter = VisDroneConverter()
    
    # Valid line
    line = "641,697,24,22,1,1,0,0"
    result = converter.parse_visdrone_line(line)
    
    assert result is not None, "Failed to parse valid line"
    assert result['left'] == 641, "Incorrect left coordinate"
    assert result['top'] == 697, "Incorrect top coordinate"
    assert result['width'] == 24, "Incorrect width"
    assert result['height'] == 22, "Incorrect height"
    assert result['score'] == 1, "Incorrect score"
    assert result['class_id'] == 1, "Incorrect class_id"
    
    print("  ✓ Valid line parsed correctly")
    
    # Invalid line
    invalid_line = "641,697,24"
    result = converter.parse_visdrone_line(invalid_line)
    assert result is None, "Should return None for invalid line"
    
    print("  ✓ Invalid line rejected correctly")


def test_filtering_rules():
    """Test object filtering logic."""
    print("\n[TEST 2] Object filtering rules...")
    
    converter = VisDroneConverter(
        filter_ignored=True,
        min_box_area=4,
        min_dimension=2
    )
    
    # Test 1: Valid object (should keep)
    obj = {'score': 1, 'class_id': 4, 'width': 20, 'height': 20}
    assert converter.should_keep_object(obj), "Should keep valid object"
    print("  ✓ Valid object kept")
    
    # Test 2: Ignored region (score=0, should filter)
    obj = {'score': 0, 'class_id': 4, 'width': 20, 'height': 20}
    assert not converter.should_keep_object(obj), "Should filter ignored regions"
    print("  ✓ Ignored region filtered (score=0)")
    
    # Test 3: Invalid class (class_id=0, should filter)
    obj = {'score': 1, 'class_id': 0, 'width': 20, 'height': 20}
    assert not converter.should_keep_object(obj), "Should filter class_id=0"
    print("  ✓ Invalid class filtered (class=0)")
    
    # Test 4: Invalid class (class_id=11, should filter)
    obj = {'score': 1, 'class_id': 11, 'width': 20, 'height': 20}
    assert not converter.should_keep_object(obj), "Should filter class_id=11"
    print("  ✓ Invalid class filtered (class=11)")
    
    # Test 5: Too small (should filter)
    obj = {'score': 1, 'class_id': 4, 'width': 1, 'height': 1}
    assert not converter.should_keep_object(obj), "Should filter tiny objects"
    print("  ✓ Tiny object filtered (1x1 px)")


def test_coordinate_conversion():
    """Test VisDrone to YOLO coordinate conversion."""
    print("\n[TEST 3] Coordinate conversion...")
    
    converter = VisDroneConverter()
    
    # Test case: 100x100 box at (50, 50) in 1000x1000 image
    obj = {
        'left': 50,
        'top': 50,
        'width': 100,
        'height': 100,
        'class_id': 4  # car
    }
    img_width, img_height = 1000, 1000
    
    class_id, x_center, y_center, norm_width, norm_height = converter.convert_to_yolo(
        obj, img_width, img_height
    )
    
    # Expected: center at (100, 100), normalized to (0.1, 0.1)
    # box size 100x100, normalized to (0.1, 0.1)
    assert class_id == 3, f"Class mapping wrong: expected 3 (car), got {class_id}"
    assert abs(x_center - 0.1) < 0.001, f"x_center wrong: expected 0.1, got {x_center}"
    assert abs(y_center - 0.1) < 0.001, f"y_center wrong: expected 0.1, got {y_center}"
    assert abs(norm_width - 0.1) < 0.001, f"width wrong: expected 0.1, got {norm_width}"
    assert abs(norm_height - 0.1) < 0.001, f"height wrong: expected 0.1, got {norm_height}"
    
    print("  ✓ Class mapping correct (VisDrone 4 → YOLO 3)")
    print("  ✓ Coordinate conversion correct")
    print("  ✓ Normalization correct")


def test_class_mapping():
    """Test all class ID mappings."""
    print("\n[TEST 4] Class ID mapping (VisDrone → YOLO)...")
    
    converter = VisDroneConverter()
    
    expected_mapping = {
        1: 0,   # pedestrian
        2: 1,   # people
        3: 2,   # bicycle
        4: 3,   # car
        5: 4,   # van
        6: 5,   # truck
        7: 6,   # tricycle
        8: 7,   # awning-tricycle
        9: 8,   # bus
        10: 9   # motor
    }
    
    for visdrone_id, yolo_id in expected_mapping.items():
        assert converter.CLASS_MAPPING[visdrone_id] == yolo_id, \
            f"Mapping error: VisDrone {visdrone_id} should map to YOLO {yolo_id}"
    
    print("  ✓ All 10 classes mapped correctly")


def test_full_conversion():
    """Test full file conversion pipeline."""
    print("\n[TEST 5] Full annotation file conversion...")
    
    converter = VisDroneConverter()
    
    # Create temporary test files
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Create test image (100x100)
        img_path = tmpdir / "test_image.jpg"
        img = Image.new('RGB', (100, 100), color='red')
        img.save(img_path)
        
        # Create test annotation
        ann_path = tmpdir / "test_image.txt"
        with open(ann_path, 'w') as f:
            # Valid object
            f.write("10,10,20,20,1,4,0,0\n")
            # Ignored object (score=0)
            f.write("40,40,10,10,0,4,0,0\n")
            # Invalid class (class_id=0)
            f.write("60,60,10,10,1,0,0,0\n")
        
        # Convert
        out_path = tmpdir / "test_image_yolo.txt"
        stats = converter.convert_annotation_file(ann_path, img_path, out_path)
        
        # Verify stats
        assert stats['total'] == 3, f"Should have 3 total objects, got {stats['total']}"
        assert stats['kept'] == 1, f"Should keep 1 object, got {stats['kept']}"
        assert stats['filtered_ignored'] == 1, "Should filter 1 ignored object"
        assert stats['filtered_class'] == 1, "Should filter 1 invalid class"
        
        print(f"  ✓ Stats correct: {stats['total']} total, {stats['kept']} kept")
        
        # Verify output file
        with open(out_path, 'r') as f:
            lines = f.readlines()
        
        assert len(lines) == 1, f"Should have 1 line in output, got {len(lines)}"
        
        # Parse YOLO format
        parts = lines[0].strip().split()
        assert len(parts) == 5, "YOLO format should have 5 values"
        
        class_id = int(parts[0])
        assert class_id == 3, f"Class ID should be 3 (car), got {class_id}"
        
        print("  ✓ Output file format correct")
        print("  ✓ Full conversion pipeline working")


def run_all_tests():
    """Run all converter tests."""
    print("="*70)
    print("RUNNING CONVERTER TESTS")
    print("="*70)
    
    try:
        test_parse_visdrone_line()
        test_filtering_rules()
        test_coordinate_conversion()
        test_class_mapping()
        test_full_conversion()
        
        print("\n" + "="*70)
        print("✅ ALL TESTS PASSED!")
        print("="*70)
        return True
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        print("="*70)
        return False
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("="*70)
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
