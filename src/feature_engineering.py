import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from textblob import TextBlob
from src.preprocessing import TextPreprocessor

class FeatureEngineer:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.tfidf_vectorizer = TfidfVectorizer(max_features=2000, stop_words='english')

    def extract_readability_features(self, text):
        """
        Extracts readability features: word count, sentence count, avg word length, etc.
        """
        words = self.preprocessor.tokenize(text)
        sentences = self.preprocessor.tokenize_sentences(text)
        
        word_count = len(words)
        sentence_count = len(sentences)
        avg_sentence_len = word_count / sentence_count if sentence_count > 0 else 0
        avg_word_len = np.mean([len(w) for w in words]) if word_count > 0 else 0
        
        return {
            'word_count': word_count,
            'sentence_count': sentence_count,
            'avg_sentence_len': avg_sentence_len,
            'avg_word_len': avg_word_len
        }

    def extract_linguistic_features(self, text):
        """
        Extracts linguistic features using TextBlob (sentiment, spelling).
        """
        blob = TextBlob(text)
        return {
            'polarity': blob.sentiment.polarity,
            'subjectivity': blob.sentiment.subjectivity,
            # 'spelling_errors': len(blob.correct()) - len(blob) # Computationally expensive, often skipped in mvp
        }

    def fit_tfidf(self, texts):
        """
        Fit TF-IDF vectorizer on a corpus of text.
        """
        self.tfidf_vectorizer.fit(texts)

    def transform_tfidf(self, texts):
        """
        Transform texts to TF-IDF features.
        """
        return self.tfidf_vectorizer.transform(texts)

    def create_feature_set(self, df):
        """
        Create the full feature set for a dataframe containing 'essay' column.
        """
        # Readability & Linguistic features
        features_list = []
        for text in df['essay']:
            readability = self.extract_readability_features(text)
            linguistic = self.extract_linguistic_features(text)
            features_list.append({**readability, **linguistic})
        
        handcrafted_features = pd.DataFrame(features_list)
        
        # TF-IDF features
        # Note: In a real pipeline, we'd want to ensure we fit only on train
        # Here we assume fit_tfidf has been called or we call it if needed.
        # For simplicity in this structure, we handle fitting in the main pipeline.
        
        return handcrafted_features
