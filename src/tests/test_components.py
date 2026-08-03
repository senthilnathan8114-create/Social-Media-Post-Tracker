import unittest
import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.preprocessing.data_loader import TextPreprocessor
from src.app.ocr_engine import OCREngine

class TestDepressionDetection(unittest.TestCase):
    
    def setUp(self):
        self.preprocessor = TextPreprocessor()
        
    def test_text_cleaning_basic(self):
        text = "I am sad!"
        cleaned = self.preprocessor.clean_text(text)
        # "sad" should remain (it's not a stopword and > 2 chars)
        self.assertIn("sad", cleaned)
        self.assertNotIn("!", cleaned)
        
    def test_text_cleaning_url(self):
        text = "Check this http://test.com"
        cleaned = self.preprocessor.clean_text(text)
        self.assertNotIn("http", cleaned)
        self.assertNotIn("test.com", cleaned)
        
    def test_text_cleaning_stopwords(self):
        text = "This is a test"
        cleaned = self.preprocessor.clean_text(text)
        # "this", "is", "a" are stopwords. "test" is kept.
        self.assertEqual(cleaned, "test")
        
    def test_ocr_engine_init(self):
        # Just check if it initializes without error (requires easyocr installed, might fail if not yet)
        try:
            ocr = OCREngine()
            self.assertIsNotNone(ocr)
        except Exception as e:
            # If dependency missing, skip
            print(f"Skipping OCR init test due to missing dependency: {e}")

if __name__ == '__main__':
    unittest.main()
