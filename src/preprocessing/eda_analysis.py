import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Add src to path to import data_loader
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.preprocessing.data_loader import load_and_preprocess_data

def perform_eda(filepath):
    """
    Performs EDA on the dataset and saves plots.
    """
    print(f"Loading data from {filepath}...")
    df = load_and_preprocess_data(filepath)
    
    if df is None:
        return

    output_dir = "data/plots"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Class Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='label', data=df)
    plt.title('Class Distribution (0: Non-Depressive, 1: Depressive)')
    plt.savefig(os.path.join(output_dir, "class_distribution.png"))
    plt.close()
    print("Saved class_distribution.png")
    
    # 2. Text Length Distribution
    df['text_length'] = df['text'].apply(len)
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='text_length', hue='label', kde=True, bins=30)
    plt.title('Text Length Distribution by Class')
    plt.savefig(os.path.join(output_dir, "text_length_distribution.png"))
    plt.close()
    print("Saved text_length_distribution.png")
    
    # 3. Word Count Distribution
    df['word_count'] = df['text'].apply(lambda x: len(x.split()))
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='label', y='word_count', data=df)
    plt.title('Word Count Distribution by Class')
    plt.savefig(os.path.join(output_dir, "word_count_distribution.png"))
    plt.close()
    print("Saved word_count_distribution.png")
    
    # Summary Statistics
    print("\nDataset Statistics:")
    print(df.describe())
    print("\nClass Counts:")
    print(df['label'].value_counts())

if __name__ == "__main__":
    dataset_path = os.path.join("data", "depression_dataset.csv")
    perform_eda(dataset_path)
