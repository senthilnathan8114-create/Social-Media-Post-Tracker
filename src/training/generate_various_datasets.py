import os
import pandas as pd
import random

def generate_datasets():
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    # 1. Base default dataset with more diverse keywords
    base_data = {
        "text": [
            # Depressive Samples
            "I feel extremely hopeless and nothing matters.",
            "I am so empty and tired of this pain.",
            "I feel so lonely and isolated.",
            "I've been crying non-stop, want to disappear.",
            "I am having a mental breakdown.",
            "There is no reason to live anymore.",
            "I am constantly overwhelmed by my thoughts.",
            "My anxiety is through the roof today.",
            "I feel so worthless and meaningless.",
            "I just want to give up on everything.",
            "I can't go on like this, it's too much.",
            "Thinking about ending it all.",
            "I feel like drowning in my own misery.",
            "Every day is a struggle to wake up.",
            "I am so miserable, I hate myself.",
            "Thinking about self-harm and cutting.",
            "I am suffering in silence.",
            "This panic attack is unbearable.",
            "My life is just a series of failures.",
            "I am trapped in a dark hole with no way out.",
            
            # Non-Depressive Samples
            "Therapy is helping me a bit.",
            "Today was a fantastic day!",
            "I got a promotion and feel great.",
            "Just normal life stuff happens.",
            "I love spending time with my family.",
            "Life is beautiful and full of hope.",
            "I enjoyed my coffee this morning.",
            "Looking forward to the weekend trip.",
            "Had a great workout session.",
            "I am so excited for the upcoming concert.",
            "It's just a normal Tuesday, feeling fine.",
            "Cooked a delicious meal for myself.",
            "Read an amazing book today.",
            "I feel energetic and productive.",
            "Caught up with some old friends, it was nice.",
            "I am grateful for all the support.",
            "Learning a new skill is so rewarding.",
            "Feeling calm and peaceful right now.",
            "The weather is lovely outside.",
            "I am proud of my recent achievements."
        ],
        "label": [1]*20 + [0]*20 # 1=Depressive, 0=Non-Depressive
    }
    
    # Generate variations
    datasets = {
        "reddit_dataset.csv": {
            "text": [text + " " + random.choice(["TLDR", "Anyone else?", "Idk anymore."]) for text in base_data["text"]],
            "label": list(base_data["label"])
        },
        "twitter_dataset.csv": {
            "text": [text[:50] + " #mentalhealth #" + random.choice(["sad", "life"]) for text in base_data["text"]],
            "label": list(base_data["label"])
        },
        "clinical_dataset.csv": {
            "text": ["Patient reports: " + text for text in base_data["text"]],
            "label": list(base_data["label"])
        }
    }
    
    for filename, data in datasets.items():
        # Duplicate to have enough rows for train test split
        for _ in range(50):
            data["text"].extend(data["text"][:10])
            data["label"].extend(data["label"][:10])
            
        df = pd.DataFrame(data)
        out_path = os.path.join(data_dir, filename)
        df.to_csv(out_path, index=False)
        print(f"Generated {out_path} with {len(df)} samples.")
        
    # Also save the base one mapping to 'depression_dataset.csv' for existing systems
    df_base = pd.DataFrame(base_data)
    for _ in range(50):
        df_base = pd.concat([df_base, pd.DataFrame(base_data)], ignore_index=True)
    out_path = os.path.join(data_dir, "depression_dataset.csv")
    df_base.to_csv(out_path, index=False)
    print(f"Generated {out_path} with {len(df_base)} samples.")

if __name__ == "__main__":
    generate_datasets()
