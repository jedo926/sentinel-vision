#!/usr/bin/env python3
"""
Test script to verify the CCTV detection system works
"""
import os
import sys
import time

# Test imports
def test_imports():
    print("Testing imports...")
    try:
        import cv2
        print("✓ OpenCV imported successfully")

        from ultralytics import YOLO
        print("✓ Ultralytics imported successfully")

        import numpy as np
        print("✓ NumPy imported successfully")

        from supabase import create_client
        print("✓ Supabase imported successfully")

        from config import Config
        print("✓ Config imported successfully")

        from detector import BehaviorDetector
        print("✓ Detector imported successfully")

        from stream import VideoStream
        print("✓ Stream imported successfully")

        from notifier import EventNotifier
        print("✓ Notifier imported successfully")

        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_opencv_cascades():
    print("\nTesting OpenCV Haar Cascades...")
    import cv2

    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        if not face_cascade.empty():
            print("✓ Face cascade loaded successfully")
        else:
            print("✗ Face cascade is empty")

        eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        if not eye_cascade.empty():
            print("✓ Eye cascade loaded successfully")
        else:
            print("✗ Eye cascade is empty")

        return True
    except Exception as e:
        print(f"✗ Cascade loading failed: {e}")
        return False


def test_yolo():
    print("\nTesting YOLO model...")
    try:
        from ultralytics import YOLO

        # This will download the model on first run
        model = YOLO('yolov8n.pt')
        print("✓ YOLO model loaded successfully")

        # Test with a dummy image
        import numpy as np
        dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
        results = model(dummy_image, verbose=False)
        print("✓ YOLO inference test successful")

        return True
    except Exception as e:
        print(f"✗ YOLO test failed: {e}")
        return False


def test_behavior_detector():
    print("\nTesting behavior detector...")
    try:
        from detector import BehaviorDetector
        import numpy as np

        detector = BehaviorDetector()

        # Test with dummy frame
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = detector.detect(dummy_frame)

        print(f"✓ Detection results: {results}")
        return True
    except Exception as e:
        print(f"✗ Behavior detector test failed: {e}")
        return False


def test_config():
    print("\nTesting configuration...")
    try:
        from config import Config

        print(f"Buffer seconds: {Config.BUFFER_SECONDS}")
        print(f"Sleep threshold: {Config.SLEEP_THRESHOLD_SECONDS}")
        print(f"Host: {Config.HOST}")
        print(f"Port: {Config.PORT}")
        print(f"Clips dir: {Config.CLIPS_DIR}")

        print("✓ Configuration loaded successfully")
        return True
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False


def main():
    print("=" * 50)
    print("CCTV Detection System Test")
    print("=" * 50)

    tests = [
        test_imports,
        test_config,
        test_opencv_cascades,
        test_yolo,
        test_behavior_detector
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1
        print()

    print("=" * 50)
    print(f"Tests passed: {passed}/{total}")

    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print()
        print("Next steps:")
        print("1. Set up your Supabase database (run setup_supabase.sql)")
        print("2. Configure environment variables in .env file")
        print("3. Run: python3 main.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)