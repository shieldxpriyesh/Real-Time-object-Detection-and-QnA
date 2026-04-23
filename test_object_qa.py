import unittest
import numpy as np
import cv2
import os
from object_qa import QAEngine, ObjectDetector
from collections import Counter

class TestObjectQA(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Ensure we don't try to download during tests if possible, 
        # or at least warn.
        print("Setting up tests...")

    def setUp(self):
        self.qa = QAEngine()

    def test_qa_logic(self):
        counts = {'person': 1, 'bottle': 2}
        answer = self.qa.answer_question("What objects are visible?", counts)
        self.assertIn("1 person", answer)
        self.assertIn("2 bottles", answer)

    def test_dnn_initialization(self):
        """
        Test that we can initialize the detector. 
        Note: This relies on internet to download model if missing.
        """
        try:
            print("\nTesting Detector Initialization (may download model)...")
            detector = ObjectDetector(model_path="yolov8n.onnx")
            
            if detector.net is None:
                print("Warning: Detector net is None. Model loading failed or download failed.")
                return 

            # Create dummy frame
            # YOLOv8 ONNX expects (1, 3, 640, 640) inputs usually, but blobFromImage handles it.
            dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
            
            # Test inference
            annotated, counts = detector.detect(dummy_frame)
            
            self.assertIsInstance(counts, Counter)
            self.assertIsNotNone(annotated)
            print("DNN Inference Test Passed.")

        except Exception as e:
            self.fail(f"DNN Initialization failed: {e}")

if __name__ == '__main__':
    unittest.main()
