import os
import sys
import numpy as np
import pyautogui
import cv2
import joblib
import pickle
import random
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
from textwrap import wrap

# Suppress TensorFlow OneDNN logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.app.overlay_gui import FloatingOverlay
from src.app.ocr_engine import OCREngine
from src.preprocessing.data_loader import TextPreprocessor
# --- NEW MODULES ---
from src.app.resource_manager import ResourceManager
from src.app.image_analyzer import ImageAnalyzer

class DepressionDetectorApp:
    def __init__(self):
        self.models_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
        self.text_preprocessor = TextPreprocessor()
        
        # Initialize OCR
        self.ocr = OCREngine()
        
        # Initialize Enhancements
        self.resource_manager = ResourceManager()
        self.image_analyzer = ImageAnalyzer() 
        
        # Load Models
        self.load_models()
        
        # Start GUI
        try:
            self.gui = FloatingOverlay(self.capture_and_analyze)
        except Exception as e:
            print(f"Could not initialize GUI (likely headless environment): {e}")
            self.gui = None

    # ... (keeping load_models, capture_screen, predict methods same) ...

    def capture_and_analyze(self):
        print("Capturing screen...")
        img = self.capture_screen()
        
        # --- MULTIMODAL STUB ---
        # Future: Combine text + image result
        visual_result = self.image_analyzer.analyze_image(img)
        # For now, just logging it to show the architecture is ready
        # print(f"[DEBUG] Visual Analysis: {visual_result}") 
        
        print("Extracting text...")
        text = self.ocr.extract_text(img)
        print(f"Extracted Text: {text}")
        
        if not text.strip():
            print("No text found.")
            return 0, 0.0
            
        print("Analyzing...")
        label, confidence = self.predict(text)
        res = "DEPRESSIVE" if label == 1 else "NON-DEPRESSIVE"
        
        # Generate Explanation
        explanation = self.explain_decision(text, label)
        
        # --- CONSOLE ALERT & RESOURCES ---
        if label == 1:
            print("\n" + "!"*50)
            print(" " + "⚠️  ALERT: POTENTIAL DEPRESSIVE CONTENT  ⚠️")
            print("!"*50)
            print(f"Confidence: {confidence:.2%}")
            print(f"Reasoning:  {explanation}")
            
            # Show Help Resources
            help_msg = self.resource_manager.get_help_message()
            print("\n" + help_msg)
            
            print("!"*50 + "\n")
        else:
            print(f"\n[OK] Result: {res} (Confidence: {confidence:.2%})")
            print(f"Analysis: {explanation}\n")
        
        # Log to history
        self.log_history(label, confidence)
        
        # Generate Dashboard Image
        self.generate_dashboard(text, label, confidence, explanation)
        print("[INFO] Local Dashboard updated.")
        
        
        return label, confidence

    # ... (keeping explain_decision, log_history, generate_dashboard, start, run_headless same) ...
        
    def load_models(self):
        print("Loading models...")
        try:
            # Try loading DL model first
            dl_model_path = os.path.join(self.models_dir, "dl_model.keras")
            if os.path.exists(dl_model_path):
                self.model_type = 'dl'
                self.model = load_model(dl_model_path)
                with open(os.path.join(self.models_dir, "tokenizer.pickle"), 'rb') as handle:
                    self.tokenizer = pickle.load(handle)
                print("Loaded DL Model.")
            else:
                # Fallback to ML model
                ml_model_path = os.path.join(self.models_dir, "best_ml_model.pkl")
                if os.path.exists(ml_model_path):
                    self.model_type = 'ml'
                    self.model = joblib.load(ml_model_path)
                    self.vectorizer = joblib.load(os.path.join(self.models_dir, "tfidf_vectorizer.pkl"))
                    print("Loaded ML Model.")
                else:
                    print("No models found! Please train models first.")
                    self.model = None
        except Exception as e:
            print(f"Error loading models: {e}")
            self.model = None

    def capture_screen(self):
        """
        Captures the current screen.
        """
        # Hide window for a split second? (Optional, might cause flicker)
        # self.gui.root.withdraw()
        # time.sleep(0.2)
        screenshot = pyautogui.screenshot()
        # self.gui.root.deiconify()
        
        return np.array(screenshot)

    def predict(self, text):
        if not self.model or not text.strip():
            return 0, 0.0
            
        clean_text = self.text_preprocessor.clean_text(text)
        
        if self.model_type == 'dl':
            seq = self.tokenizer.texts_to_sequences([clean_text])
            padded = pad_sequences(seq, maxlen=50, padding='post', truncating='post')
            prediction = self.model.predict(padded)[0][0]
            label = 1 if prediction > 0.5 else 0
            confidence = float(prediction if label == 1 else 1 - prediction)
        else:
            # ML Model
            vec = self.vectorizer.transform([clean_text])
            prediction = self.model.predict(vec)[0]
            proba = self.model.predict_proba(vec)[0]
            label = int(prediction)
            confidence = float(proba[1] if label == 1 else proba[0])
            
        # --- HYBRID OVERRIDE ---
        # The trained models are very basic and might miss obvious posts.
        # Use a heuristic to flag texts containing explicit depressive keywords.
        triggers = ["sad", "empty", "pain", "tired", "alone", "lonely", "hurt", "die", "death", "cry", "hopeless", "burden", "depression", "suicide", "anxiety", "anxious", "panic", "worthless", "meaningless", "give up", "can't go on", "mental breakdown", "no reason to live", "ending it all", "end my life", "self-harm", "cutting", "overwhelmed", "drowning", "suffering", "misery", "miserable"]
        found_triggers = [word for word in triggers if word in text.lower()]
        
        if found_triggers and label == 0:
            label = 1
            confidence = 0.85 # Heuristic confidence score
            
        return label, confidence


    def start(self):
        if hasattr(self, 'gui') and self.gui:
            try:
                self.gui.start()
            except Exception as e:
                print(f"GUI Error: {e}")
                self.run_headless()
        else:
            self.run_headless()

    def run_headless(self):
        print("\n" + "="*40)
        print("     HEADLESS MODE ACTIVATED")
        print("="*40)
        print("No display detected. Running in CLI mode.")
        print("Using dummy/test image for analysis...")
        
        test_sentences = [
            "I feel so empty and sad.",
            "Today is a wonderful day, I'm feeling great!",
            "Everything is just a heavy burden...",
            "Looking forward to my vacation next week!",
            "I want to give up on everything.",
            "Just had the best coffee and chat with my friend."
        ]
        selected_text = random.choice(test_sentences)
        test_img_path = "test_image.png"
        
        # Always recreate dummy image to show variation
        img = 255 * np.ones((200, 800, 3), dtype=np.uint8)
        cv2.putText(img, selected_text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.imwrite(test_img_path, img)
        print(f"Created {test_img_path}")
        
        img = cv2.imread(test_img_path)
        text = self.ocr.extract_text(img)
        print(f"Extracted Text: '{text}'")
        
        if text.strip():
            label, conf = self.predict(text)
            res = "DEPRESSIVE" if label == 1 else "NON-DEPRESSIVE"
            
            # Generate Explanation
            explanation = self.explain_decision(text, label)
            
            # --- CONSOLE ALERT ---
            if label == 1:
                print("\n" + "!"*50)
                print(" " + "⚠️  ALERT: POTENTIAL DEPRESSIVE CONTENT  ⚠️")
                print("!"*50)
                print(f"Confidence: {conf:.2%}")
                print(f"Reasoning:  {explanation}")
                print("!"*50 + "\n")
            else:
                print(f"\n[OK] Result: {res} (Confidence: {conf:.2%})")
                print(f"Analysis: {explanation}\n")
            
            # Log to history
            self.log_history(label, conf)
            
            # Generate Dashboard Image
            self.generate_dashboard(text, label, conf, explanation)
            print("[INFO] Local Dashboard updated.")
            
            
        else:
            print("No text found.")

    def explain_decision(self, text, label):
        """
        Provides a basic explanation for the classification logic.
        """
        if label == 0:
            return "Content appears neutral or positive. No significant depressive keywords detected."
        
        # Simple keyword-based explanation for demo purposes
        triggers = ["sad", "empty", "pain", "tired", "alone", "lonely", "hurt", "die", "death", "cry", "hopeless", "burden", "depression", "suicide", "anxiety", "anxious", "panic", "worthless", "meaningless", "give up", "can't go on", "mental breakdown", "no reason to live", "ending it all", "end my life", "self-harm", "cutting", "overwhelmed", "drowning", "suffering", "misery", "miserable"]
        found_triggers = [word for word in triggers if word in text.lower()]
        
        if found_triggers:
            return f"Flagged due to keywords: {', '.join(found_triggers)}."
        else:
            return "Classified based on contextual semantic patterns (Deep Learning model)."

    def log_history(self, label, conf):
        if not hasattr(self, 'history'):
            self.history = []
        score = conf if label == 1 else (1.0 - conf)
        self.history.append(score)

    def generate_dashboard(self, text, label, conf, explanation):
        
        # Set style
        sns.set_style("whitegrid")
        
        plt.figure(figsize=(16, 10))
        plt.suptitle("Depression Detection Analysis Report", fontsize=18, weight='bold')
        
        # 1. Classification Result (Text/Color Block)
        plt.subplot(2, 3, 1)
        color = '#ffcccc' if label == 1 else '#ccffcc'
        text_color = '#cc0000' if label == 1 else '#006600'
        status = "⚠️ DEPRESSIVE DETECTED" if label == 1 else "✅ NON-DEPRESSIVE"
        
        plt.text(0.5, 0.5, status + f"\n\nConfidence: {conf:.1%}", 
                 horizontalalignment='center', verticalalignment='center', 
                 fontsize=20, color=text_color, weight='bold',
                 bbox=dict(facecolor=color, edgecolor=text_color, boxstyle='round,pad=1'))
        plt.axis('off')
        plt.title("Current Status", fontsize=14)
        
        # 2. History Trend
        plt.subplot(2, 3, 2)
        if hasattr(self, 'history') and self.history:
            plt.plot(self.history, marker='o', linestyle='-', color='#3498db', linewidth=2)
            plt.fill_between(range(len(self.history)), self.history, alpha=0.2, color='#3498db')
            plt.title("Mental Health Risk Trend (Last 10 Scans)", fontsize=14)
            plt.xlabel("Scan Sequence")
            plt.ylabel("Depression Probability")
            plt.ylim(0, 1.05)
            plt.grid(True, linestyle='--', alpha=0.7)
        else:
            plt.text(0.5, 0.5, "No History Data", ha='center')
            plt.axis('off')

        # 3. Confidence Distribution (Bar Chart)
        plt.subplot(2, 3, 3)
        probs = [conf, 1-conf] if label == 1 else [1-conf, conf]
        # Ensure probs are [Depressive_Prob, Non_Depressive_Prob]
        # if label=1, conf is depressive prob. 
        # if label=0, conf is non_depressive prob -> so dep_prob = 1-conf.
        dep_prob = conf if label == 1 else (1.0 - conf)
        non_dep_prob = 1.0 - dep_prob
        
        categories = ['Depressive', 'Non-Depressive']
        values = [dep_prob, non_dep_prob]
        colors = ['#e74c3c', '#2ecc71']
        
        bars = plt.barh(categories, values, color=colors)
        plt.xlim(0, 1)
        plt.title("Model Confidence Distribution", fontsize=14)
        plt.xlabel("Probability")
        
        # Add labels to bars
        for bar in bars:
            width = bar.get_width()
            plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                     f'{width:.1%}', ha='left', va='center', fontsize=12, weight='bold')

        # 4. Text & Reasoning
        plt.subplot(2, 3, (4, 5))
        plt.axis('off')
        
        # Parse text for better display
        content_text = "\n".join(wrap(f"Analyzed Content: '{text}'", width=60))
        reason_text = "\n".join(wrap(f"AI Reasoning: {explanation}", width=60))
        
        # Add Resource info if depressive
        resource_text = ""
        if label == 1:
            resource_text = "\n\nResources:\n" + self.resource_manager.get_help_message()
            # Wrap resource text slightly different or just append? 
            # The resource msg has newlines. Let's keep it simple.
            resource_text = "\n".join(wrap("Recommended: Contact National Suicide Prevention Lifeline (988) or see console for full list.", width=60))
        
        full_text = f"{content_text}\n\n{reason_text}\n\n{resource_text}"
        
        plt.text(0.0, 0.95, full_text, ha='left', va='top', fontsize=11, family='monospace',
                 bbox=dict(facecolor='#f8f9fa', edgecolor='#dee2e6', boxstyle='round,pad=1'))
        plt.title("Analysis Log", loc='left', fontsize=14)
        
        # 5. Confusion Matrix (From Training)
        plt.subplot(2, 3, 6)
        
        # Use sys.argv[0] or fallback to current directory if __file__ is undefined in some contexts
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            base_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
            
        cm_path = os.path.join(base_dir, '..', '..', 'data', 'plots', 'best_model_cm.png')
        if os.path.exists(cm_path):
            img = mpimg.imread(cm_path)
            plt.imshow(img)
            plt.title("Training Confusion Matrix", fontsize=12)
            plt.axis('off')
        else:
            plt.text(0.5, 0.5, "CM Not Available", ha='center', va='center')
            plt.axis('off')
            
        plt.tight_layout()
        plt.savefig("analysis_dashboard.png", dpi=100)
        
        # Show interactive pop up reliably using the OS default image viewer
        import platform
        import subprocess
        try:
            if platform.system() == 'Windows':
                os.startfile("analysis_dashboard.png")
            elif platform.system() == 'Darwin':
                subprocess.run(['open', "analysis_dashboard.png"])
            else:

                
                subprocess.run(['xdg-open', "analysis_dashboard.png"])
        except Exception as e:
            print(f"Could not open pop-up automatically: {e}")

if __name__ == "__main__":
    app = DepressionDetectorApp()
    app.start()
