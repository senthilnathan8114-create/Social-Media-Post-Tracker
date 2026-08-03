import pandas as pd
import numpy as np
import random
import os

def generate_synthetic_data(num_samples=500):
    """
    Generates a synthetic dataset for depression detection.
    
    Columns:
    - text: The social media post content
    - label: 1 (Depressive) or 0 (Non-Depressive)
    """
    
    # Sample templates for depressive methodology
    depressive_templates = [
        "I feel so empty inside, nothing matters anymore.",
        "Why is it so hard to just wake up?",
        "I just want the pain to stop.",
        "Everything is gray, I can't find joy in anything.",
        "I feel like a burden to everyone around me.",
        "Sleep is the only escape I have.",
        "I'm so tired of pretending to be okay.",
        "No one cares if I'm here or not.",
        "It hurts so much, deep inside.",
        "I wish I could just disappear."
    ]
    
    # Sample templates for non-depressive methodology
    non_depressive_templates = [
        "Had a great day at the park!",
        "Loving this new movie, totally recommend it.",
        "Can't wait for the weekend! Party time!",
        "Just finished a 5k run, feeling energized.",
        "Look at this delicious food I made.",
        "Spending time with family is the best.",
        "So excited for my vacation next week!",
        "Life is beautiful, enjoy every moment.",
        "Work was tough but I got through it.",
        "Coffee and a good book, perfect afternoon."
    ]
    
    data = []
    
    for _ in range(num_samples):
        label = random.choice([0, 1])
        if label == 1:
            base_text = random.choice(depressive_templates)
            # Add some variation
            if random.random() > 0.7:
                base_text += " " + random.choice(["#sad", "#depression", "#lonely", "...", ""])
        else:
            base_text = random.choice(non_depressive_templates)
            # Add some variation
            if random.random() > 0.7:
                base_text += " " + random.choice(["#happy", "#life", "#fun", "!", ""])
        
        data.append({"text": base_text, "label": label})
        
    df = pd.DataFrame(data)
    
    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "depression_dataset.csv")
    
    df.to_csv(output_path, index=False)
    print(f"Synthetic dataset generated at: {output_path}")
    print(f"Total samples: {len(df)}")
    print(df["label"].value_counts())

if __name__ == "__main__":
    generate_synthetic_data()
