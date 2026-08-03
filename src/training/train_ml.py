import pandas as pd
import numpy as np
import os
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.preprocessing.data_loader import load_and_preprocess_data

import argparse

def train_ml_models(dataset="depression_dataset.csv"):
    """
    Trains and evaluates ML models.
    """
    data_path = os.path.join("data", dataset)
    if not os.path.exists(data_path):
        print("Dataset not found. Please run generate_data.py first.")
        return

    print("Loading and preprocessing data...")
    df = load_and_preprocess_data(data_path)
    
    X = df['clean_text']
    y = df['label']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # TF-IDF Vectorization
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Save vectorizer
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(models_dir, "tfidf_vectorizer.pkl"))
    
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(kernel='linear', probability=True)
    }
    
    best_model = None
    best_accuracy = 0
    best_model_name = ""
    
    results = {}
    
    print("\nTraining Models...")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            "accuracy": acc,
            "report": report,
            "confusion_matrix": cm
        }
        
        print(f"{name} Accuracy: {acc:.4f}")
        
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_model_name = name
            
    # Save best model
    if best_model:
        print(f"\nBest Model: {best_model_name} with accuracy {best_accuracy:.4f}")
        joblib.dump(best_model, os.path.join(models_dir, "best_ml_model.pkl"))
        print(f"Saved best model to models/best_ml_model.pkl")
        
    # Visualize Confusion Matrix of Best Model
    best_cm = results[best_model_name]["confusion_matrix"]
    plt.figure(figsize=(6, 5))
    sns.heatmap(best_cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix: {best_model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plot_path = os.path.join("data", "plots", "best_model_cm.png")
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path)
    print(f"Saved confusion matrix plot to {plot_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="depression_dataset.csv")
    args = parser.parse_args()
    print(f"Training ML models on dataset: {args.dataset}")
    train_ml_models(args.dataset)
