"""
SMS Spam Detection System - Text Preprocessing Module
This module handles NLTK resources setup and provides a reusable text cleaning function.
"""

import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Safe download function for NLTK resources
def setup_nltk_resources():
    """Downloads necessary NLTK corpora if not already present."""
    resources = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords"
    }
    for resource_name, resource_path in resources.items():
        try:
            # Check if resource exists
            nltk.data.find(resource_path)
        except LookupError:
            # Download if not found
            nltk.download(resource_name, quiet=True)

# Run NLTK setup
setup_nltk_resources()

# Initialize Stemmer and retrieve English stopwords
stemmer = PorterStemmer()
try:
    stop_words = set(stopwords.words("english"))
except Exception:
    # Fallback if download fails or is not accessible
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    """
    Cleans and preprocesses the input text for ML models.
    
    Processing Steps:
    1. Convert text to lowercase.
    2. Tokenize into words.
    3. Filter out non-alphanumeric characters (removing punctuation).
    4. Remove English stopwords.
    5. Apply Porter Stemming.
    6. Rejoin words into a single cleaned string.
    
    Args:
        text (str): The raw text message.
        
    Returns:
        str: The preprocessed text, or empty string if input is invalid/empty.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Tokenize
    try:
        words = nltk.word_tokenize(text)
    except Exception:
        # Fallback split if tokenizer fails
        words = text.split()
        
    # 3, 4, 5. Filter alphanumeric, remove stopwords, and apply stemming
    cleaned_words = []
    for word in words:
        # Keep only alphanumeric tokens
        if word.isalnum():
            # Remove punctuation and stopwords
            if word not in stop_words and word not in string.punctuation:
                # Stem the word
                cleaned_words.append(stemmer.stem(word))
                
    # 6. Rejoin words
    return " ".join(cleaned_words)

if __name__ == "__main__":
    # Test Preprocessing
    sample_text = "Congratulations! You've won a $1,000 Walmart Gift Card! Click here to claim: http://bit.ly/claim"
    print("Original:", sample_text)
    print("Preprocessed:", preprocess_text(sample_text))
