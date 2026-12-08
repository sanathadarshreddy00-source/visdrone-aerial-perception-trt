"""
Master Test Runner

Runs all test suites to validate the complete pipeline before training.

Usage:
    python tests/run_all_tests.py
"""
import sys
from pathlib import Path
import subprocess


def run_test_suite(script_name, description):
    """Run a test suite script."""
    print("\n" + "="*70)
    print(f"Running: {description}")
    print("="*70)
    
    script_path = Path(__file__).parent / script_name
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            capture_output=False
        )
        return True
    except subprocess.CalledProcessError:
        print(f"\n❌ {description} failed!")
        return False


def main():
    """Run all test suites."""
    print("="*70)
    print("VISDRONE PIPELINE - COMPLETE TEST SUITE")
    print("="*70)
    print("Running all tests to validate pipeline before training...\n")
    
    results = []
    
    # Test Suite 1: Converter tests
    results.append(run_test_suite(
        "test_converter.py",
        "Test Suite 1: Converter Functionality"
    ))
    
    # Test Suite 2: Dataset validation
    results.append(run_test_suite(
        "test_dataset.py",
        "Test Suite 2: Dataset Validation"
    ))
    
    # Test Suite 3: YOLOv8 integration
    results.append(run_test_suite(
        "test_yolo_integration.py",
        "Test Suite 3: YOLOv8 Integration"
    ))
    
    # Summary
    print("\n" + "="*70)
    print("FINAL TEST SUMMARY")
    print("="*70)
    
    suite_names = [
        "Converter Functionality",
        "Dataset Validation",
        "YOLOv8 Integration"
    ]
    
    for name, passed in zip(suite_names, results):
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {name}")
    
    all_passed = all(results)
    
    print("\n" + "="*70)
    if all_passed:
        print("🎉 ALL TEST SUITES PASSED!")
        print("="*70)
        print("\n✅ Your pipeline is ready for training!")
        print("\nNext step:")
        print("  python scripts/04_train.py")
        print("\nOr for quick validation (5 epochs):")
        print("  python scripts/04_train.py --epochs 5")
    else:
        print("❌ SOME TESTS FAILED")
        print("="*70)
        print("\nPlease fix the issues above before proceeding to training.")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
