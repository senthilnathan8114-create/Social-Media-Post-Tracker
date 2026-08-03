import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download necessary NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """
        Cleans and preprocesses the input text.
        """
        if not isinstance(text, str):
            return ""
            
        # 1. Lowercase
        text = text.lower()
        
        # 2. Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # 3. Remove Emojis and Special Characters (keep only alphanumeric and spaces)
        # Note: Depending on the model, emojis might be useful, but for basic models we remove them.
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # 4. Tokenization
        tokens = word_tokenize(text)
        
        # 5. Remove Stopwords and Lemmatize
        cleaned_tokens = [
            self.lemmatizer.lemmatize(token) 
            for token in tokens 
            if token not in self.stop_words and len(token) > 2
        ]
        
        return " ".join(cleaned_tokens)

def load_and_preprocess_data(filepath):
    """
    Loads data from CSV and applies preprocessing.
    """
    try:
        df = pd.read_csv(filepath)
        preprocessor = TextPreprocessor()
        
        print("Preprocessing text...")
        df['clean_text'] = df['text'].apply(preprocessor.clean_text)
        
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

if __name__ == "__main__":
    # Test methodology
    sample_text = "I am feeling so sad today! Check this out https://example.com #depression"
    tp = TextPreprocessor()
    print(f"Original: {sample_text}")
    print(f"Cleaned: {tp.clean_text(sample_text)}")
