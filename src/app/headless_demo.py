import os
import sys
import cv2
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.app.ocr_engine import OCREngine
from src.preprocessing.data_loader import TextPreprocessor
import joblib
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os

# Suppress TF logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

class HeadlessDepressionDetector:
    def __init__(self):
        self.models_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
        self.text_preprocessor = TextPreprocessor()
        self.ocr = OCREngine()
        self.load_models()
        
    def load_models(self):
        print("Loading models...")
        try:
            dl_model_path = os.path.join(self.models_dir, "dl_model.keras")
            if os.path.exists(dl_model_path):
                self.model_type = 'dl'
                self.model = load_model(dl_model_path)
                with open(os.path.join(self.models_dir, "tokenizer.pickle"), 'rb') as handle:
                    self.tokenizer = pickle.load(handle)
                print("Loaded DL Model.")
            else:
                ml_model_path = os.path.join(self.models_dir, "best_ml_model.pkl")
                if os.path.exists(ml_model_path):
                    self.model_type = 'ml'
                    self.model = joblib.load(ml_model_path)
                    self.vectorizer = joblib.load(os.path.join(self.models_dir, "tfidf_vectorizer.pkl"))
                    print("Loaded ML Model.")
                else:
                    print("No models found!")
                    self.model = None
        except Exception as e:
            print(f"Error loading models: {e}")
            self.model = None

    def predict(self, text):
        if not self.model or not text.strip():
            return 0, 0.0
            
        clean_text = self.text_preprocessor.clean_text(text)
        
        if self.model_type == 'dl':
            seq = self.tokenizer.texts_to_sequences([clean_text])
            padded = pad_sequences(seq, maxlen=50, padding='post', truncating='post')
            prediction = self.model.predict(padded)[0][0]
            label = 1 if prediction > 0.5 else 0
            confidence = prediction if label == 1 else 1 - prediction
        else:
            vec = self.vectorizer.transform([clean_text])
            prediction = self.model.predict(vec)[0]
            proba = self.model.predict_proba(vec)[0]
            label = prediction
            confidence = proba[1] if label == 1 else proba[0]
            
        return label, confidence

    def analyze_image(self, image_path):
        print(f"Analyzing image: {image_path}")
        if not os.path.exists(image_path):
            print("Image file not found.")
            return

        img = cv2.imread(image_path)
        if img is None:
            print("Failed to load image.")
            return
            
        text = self.ocr.extract_text(img)
        print(f"Extracted Text: '{text}'")
        
        if not text.strip():
            print("No text detected.")
            return
            
        label, conf = self.predict(text)
        result_text = "DEPRESSIVE" if label == 1 else "NON-DEPRESSIVE"
        print(f"Prediction: {result_text} (Confidence: {conf:.2f})")

if __name__ == "__main__":
    detector = HeadlessDepressionDetector()
    
    # Create a dummy image for testing if none provided
    test_img_path = "test_image.png"
    if not os.path.exists(test_img_path):
        print("Creating dummy test image...")
        img = 255 * np.ones((200, 600, 3), dtype=np.uint8)
        cv2.putText(img, 'I feel so empty and sad.', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        cv2.imwrite(test_img_path, img)
    
    detector.analyze_image(test_img_path)
