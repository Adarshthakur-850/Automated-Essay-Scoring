import re
import nltk
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize


# Download necessary NLTK data
import os

try:
    nltk.data.find('tokenizers/punkt')
    print("NLTK 'punkt' found.")
except LookupError:
    print("NLTK 'punkt' not found. Downloading...")
    try:
        nltk.download('punkt')
    except Exception as e:
        print(f"Failed to download 'punkt': {e}")

try:
    nltk.data.find('corpora/stopwords')
    print("NLTK 'stopwords' found.")
except LookupError:
    print("NLTK 'stopwords' not found. Downloading...")
    try:
        nltk.download('stopwords')
    except Exception as e:
        print(f"Failed to download 'stopwords': {e}")

class TextPreprocessor:
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
             print("Stopwords not found, using empty set.")
             self.stop_words = set()
             
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading 'en_core_web_sm' model...")
            from spacy.cli import download
            download("en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")

    def clean_text(self, text):
        """
        Basic text cleaning: lowercase, remove special characters.
        """
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        return text

    def tokenize(self, text):
        """
        Tokenize text into words.
        """
        return word_tokenize(text)
    
    def tokenize_sentences(self, text):
        """
        Tokenize text into sentences.
        """
        return sent_tokenize(text)

    def remove_stopwords(self, tokens):
        """
        Remove stopwords from a list of tokens.
        """
        return [word for word in tokens if word not in self.stop_words]

    def lemmatize(self, text):
        """
        Lemmatize text using spaCy.
        """
        doc = self.nlp(text)
        return " ".join([token.lemma_ for token in doc])

    def preprocess(self, text):
        """
        Full preprocessing pipeline.
        """
        cleaned = self.clean_text(text)
        lemmatized = self.lemmatize(cleaned)
        return lemmatized
