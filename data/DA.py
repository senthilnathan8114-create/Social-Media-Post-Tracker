import random
import csv

# word pools
positive_subjects = [
    "I", "We", "Today I", "This morning I", "My friend and I",
    "Our family", "Everyone", "The team", "My brother", "My sister"
]

positive_actions = [
    "enjoyed", "loved", "celebrated", "experienced",
    "had", "completed", "started", "watched", "explored"
]

positive_objects = [
    "a wonderful day",
    "a peaceful walk",
    "a beautiful sunset",
    "a fun movie night",
    "a relaxing evening",
    "a delicious meal",
    "a great workout",
    "an exciting trip",
    "time with family",
    "a joyful moment"
]

negative_subjects = [
    "I", "Lately I", "These days I", "Sometimes I",
    "Every morning I", "At night I", "Often I"
]

negative_feelings = [
    "feel empty",
    "feel lost",
    "feel hopeless",
    "feel invisible",
    "feel exhausted",
    "feel numb",
    "feel like giving up",
    "feel disconnected",
    "feel broken"
]

negative_extensions = [
    "and nothing seems to help",
    "even when people are around",
    "no matter what I try",
    "and it keeps getting worse",
    "like nobody understands",
    "and I can't explain why",
    "and it scares me",
    "and it never goes away"
]

dataset = set()

while len(dataset) < 100000:
    
    # generate positive
    if random.random() > 0.5:
        sentence = f"{random.choice(positive_subjects)} {random.choice(positive_actions)} {random.choice(positive_objects)}."
        label = 0
    else:
        sentence = f"{random.choice(negative_subjects)} {random.choice(negative_feelings)} {random.choice(negative_extensions)}."
        label = 1

    dataset.add((sentence, label))

# save dataset
with open("depression_dataset_100k.csv", "w", newline='', encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["text", "label"])
    
    for row in dataset:
        writer.writerow(row)

print("Dataset created with", len(dataset), "unique rows")
