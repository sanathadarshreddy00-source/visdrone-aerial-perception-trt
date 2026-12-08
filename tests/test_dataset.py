"""
Test Suite 2: Dataset Validation

Validates the prepared dataset structure and files.

Usage:
    python tests/test_dataset.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from collections import Counter


def test_directory_structure():
    """Test that dataset directory structure is correct."""
    print("\n[TEST 1] Directory structure...")
    
    dataset_dir = Path("dataset")
    
    required_dirs = [
        dataset_dir / "images" / "train",
        dataset_dir / "images" / "val",
        dataset_dir / "labels" / "train",
        dataset_dir / "labels" / "val"
    ]
    
    for dir_path in required_dirs:
        assert dir_path.exists(), f"Missing directory: {dir_path}"
        assert dir_path.is_dir(), f"Not a directory: {dir_path}"
    
    print("  ✓ All required directories exist")


def test_file_counts():
    """Test that train/val splits have correct file counts."""
    print("\n[TEST 2] File counts...")
    
    dataset_dir = Path("dataset")
    
    # Count files
    train_images = list((dataset_dir / "images" / "train").glob("*.jpg"))
    train_labels = list((dataset_dir / "labels" / "train").glob("*.txt"))
    val_images = list((dataset_dir / "images" / "val").glob("*.jpg"))
    val_labels = list((dataset_dir / "labels" / "val").glob("*.txt"))
    
    print(f"  Train: {len(train_images)} images, {len(train_labels)} labels")
    print(f"  Val:   {len(val_images)} images, {len(val_labels)} labels")
    
    # Check counts match
    assert len(train_images) == len(train_labels), \
        f"Train images ({len(train_images)}) != labels ({len(train_labels)})"
    assert len(val_images) == len(val_labels), \
        f"Val images ({len(val_images)}) != labels ({len(val_labels)})"
    
    # Check expected totals (1288 train, 322 val)
    assert len(train_images) == 1288, f"Expected 1288 train images, got {len(train_images)}"
    assert len(val_images) == 322, f"Expected 322 val images, got {len(val_images)}"
    
    print("  ✓ File counts correct (1288 train, 322 val)")


def test_image_label_pairing():
    """Test that every image has a corresponding label."""
    print("\n[TEST 3] Image-label pairing...")
    
    dataset_dir = Path("dataset")
    
    for split in ['train', 'val']:
        images = list((dataset_dir / "images" / split).glob("*.jpg"))
        labels = list((dataset_dir / "labels" / split).glob("*.txt"))
        
        # Create sets of stems (filenames without extension)
        image_stems = {img.stem for img in images}
        label_stems = {lbl.stem for lbl in labels}
        
        # Check all images have labels
        missing_labels = image_stems - label_stems
        assert len(missing_labels) == 0, \
            f"{split}: {len(missing_labels)} images missing labels: {list(missing_labels)[:5]}"
        
        # Check all labels have images
        missing_images = label_stems - image_stems
        assert len(missing_images) == 0, \
            f"{split}: {len(missing_images)} labels missing images: {list(missing_images)[:5]}"
    
    print("  ✓ All images have corresponding labels")
    print("  ✓ All labels have corresponding images")


def test_label_format():
    """Test that labels are in correct YOLO format."""
    print("\n[TEST 4] Label file format...")
    
    dataset_dir = Path("dataset")
    
    # Check a few random labels from train
    train_labels = list((dataset_dir / "labels" / "train").glob("*.txt"))
    sample_labels = train_labels[:10]
    
    errors = []
    
    for label_path in sample_labels:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            
            parts = line.strip().split()
            
            # Check format: class_id x_center y_center width height
            if len(parts) != 5:
                errors.append(f"{label_path.name}:{i+1} - Wrong number of values: {len(parts)}")
                continue
            
            try:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # Check class ID range (0-9 for 10 classes)
                if not (0 <= class_id <= 9):
                    errors.append(f"{label_path.name}:{i+1} - Invalid class_id: {class_id}")
                
                # Check normalized coordinates (0-1)
                if not (0 <= x_center <= 1):
                    errors.append(f"{label_path.name}:{i+1} - x_center out of range: {x_center}")
                if not (0 <= y_center <= 1):
                    errors.append(f"{label_path.name}:{i+1} - y_center out of range: {y_center}")
                if not (0 <= width <= 1):
                    errors.append(f"{label_path.name}:{i+1} - width out of range: {width}")
                if not (0 <= height <= 1):
                    errors.append(f"{label_path.name}:{i+1} - height out of range: {height}")
                
            except ValueError as e:
                errors.append(f"{label_path.name}:{i+1} - Parse error: {e}")
    
    if errors:
        print(f"  ❌ Found {len(errors)} format errors:")
        for error in errors[:5]:
            print(f"    - {error}")
        raise AssertionError(f"Label format errors found")
    
    print(f"  ✓ Checked {len(sample_labels)} labels, all valid YOLO format")


def test_split_files():
    """Test that split lists were saved correctly."""
    print("\n[TEST 5] Split list files...")
    
    split_dir = Path("splits")
    
    assert split_dir.exists(), "splits/ directory missing"
    
    train_list = split_dir / "train_images.txt"
    val_list = split_dir / "val_images.txt"
    
    assert train_list.exists(), "train_images.txt missing"
    assert val_list.exists(), "val_images.txt missing"
    
    # Read lists
    with open(train_list) as f:
        train_files = [line.strip() for line in f if line.strip()]
    
    with open(val_list) as f:
        val_files = [line.strip() for line in f if line.strip()]
    
    assert len(train_files) == 1288, f"train_images.txt should have 1288 files, got {len(train_files)}"
    assert len(val_files) == 322, f"val_images.txt should have 322 files, got {len(val_files)}"
    
    # Check no overlap
    train_set = set(train_files)
    val_set = set(val_files)
    overlap = train_set & val_set
    
    assert len(overlap) == 0, f"Train/val overlap: {len(overlap)} files in both sets"
    
    print("  ✓ Split lists saved correctly (1288 train, 322 val)")
    print("  ✓ No overlap between train and val")


def test_config_file():
    """Test that visdrone.yaml config is valid."""
    print("\n[TEST 6] Configuration file...")
    
    config_path = Path("configs/visdrone.yaml")
    
    assert config_path.exists(), "configs/visdrone.yaml missing"
    
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Check required keys
    required_keys = ['path', 'train', 'val', 'nc', 'names']
    for key in required_keys:
        assert key in config, f"Missing key in config: {key}"
    
    # Check number of classes
    assert config['nc'] == 10, f"nc should be 10, got {config['nc']}"
    
    # Check class names
    assert len(config['names']) == 10, f"Should have 10 class names, got {len(config['names'])}"
    
    # Check paths exist
    dataset_path = Path(config['path'])
    assert dataset_path.exists(), f"Dataset path doesn't exist: {dataset_path}"
    
    print("  ✓ Config file valid")
    print("  ✓ All required keys present")
    print("  ✓ 10 classes defined")


def run_all_tests():
    """Run all dataset validation tests."""
    print("="*70)
    print("RUNNING DATASET VALIDATION TESTS")
    print("="*70)
    
    try:
        test_directory_structure()
        test_file_counts()
        test_image_label_pairing()
        test_label_format()
        test_split_files()
        test_config_file()
        
        print("\n" + "="*70)
        print("✅ ALL TESTS PASSED!")
        print("="*70)
        print("\nDataset is ready for training!")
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
