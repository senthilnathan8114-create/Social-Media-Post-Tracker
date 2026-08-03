import pandas as pd
import numpy as np
import pickle
import os
import sys

# Suppress TensorFlow OneDNN logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.preprocessing.data_loader import load_and_preprocess_data

import argparse

def train_dl_model(dataset="depression_dataset.csv"):
    """
    Trains an LSTM model for depression detection.
    """
    data_path = os.path.join("data", dataset)
    if not os.path.exists(data_path):
        print("Dataset not found. Please run generate_data.py first.")
        return

    print("Loading and preprocessing data...")
    df = load_and_preprocess_data(data_path)
    
    X = df['clean_text']
    y = df['label']
    
    # Tokenization
    vocab_size = 5000
    embedding_dim = 100
    max_length = 50
    trunc_type = 'post'
    padding_type = 'post'
    oov_tok = "<OOV>"
    
    print("Tokenizing text...")
    tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
    tokenizer.fit_on_texts(X)
    word_index = tokenizer.word_index
    
    # Save tokenizer
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    with open(os.path.join(models_dir, "tokenizer.pickle"), 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
    X_sequences = tokenizer.texts_to_sequences(X)
    X_padded = pad_sequences(X_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_padded, y, test_size=0.2, random_state=42)
    X_train = np.array(X_train)
    X_test = np.array(X_test)
    y_train = np.array(y_train)
    y_test = np.array(y_test)
    
    # Build Model
    print("Building LSTM Model...")
    model = Sequential([
        Embedding(vocab_size, embedding_dim, input_length=max_length),
        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.5),
        Bidirectional(LSTM(32)),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    
    # Train Model
    epochs = 10 # Keep it small for demo
    batch_size = 32
    
    print(f"Training for {epochs} epochs...")
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_data=(X_test, y_test), verbose=1)
    
    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # Save Model
    model.save(os.path.join(models_dir, "dl_model.keras"))
    print("Saved DL model to models/dl_model.keras")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="depression_dataset.csv")
    args = parser.parse_args()
    print(f"Training DL model on dataset: {args.dataset}")
    train_dl_model(args.dataset)
