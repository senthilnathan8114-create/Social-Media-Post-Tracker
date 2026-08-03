import easyocr
import numpy as np
import cv2
import ssl

# PATCH: Disable SSL verification for EasyOCR model download
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

class OCREngine:
    def __init__(self, languages=['en']):
        print("Initializing OCR Engine...")
        # gpu=False to avoid CUDA issues on standard environment unless specified
        self.reader = easyocr.Reader(languages, gpu=False) 
        print("OCR Engine Initialized.")

    def extract_text(self, image):
        """
        Extracts text from the given image (numpy array or file path).
        Returns a list of strings.
        """
        try:
            # detail=1 returns (bbox, text, prob)
            results = self.reader.readtext(image, detail=1)
            
            # Filter by confidence (e.g., > 0.4) to remove noise
            # and ignore very short text (< 3 chars) unless likely a word
            cleaned_text = []
            for (bbox, text, prob) in results:
                if prob > 0.4 and len(text.strip()) > 2:
                    cleaned_text.append(text)
            
            return " ".join(cleaned_text)
        except Exception as e:
            print(f"OCR Error: {e}")
            return ""

if __name__ == "__main__":
    # Test
    # Create a dummy image with text
    img = np.zeros((100, 400, 3), dtype=np.uint8)
    cv2.putText(img, 'Hello World', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    ocr = OCREngine()
    text = ocr.extract_text(img)
    print(f"Extracted: {text}")
