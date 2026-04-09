import joblib
import pandas as pd
import os
import sys
from src import config
from src.preprocessing import TextPreprocessor
from src.feature_engineering import FeatureEngineer

class InferenceEngine:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.preprocessor = TextPreprocessor()
        self.fe = FeatureEngineer()
        self.load_artifacts()

    def load_artifacts(self):
        """
        Load trained model and vectorizer.
        """
        if not os.path.exists(config.MODEL_PATH) or not os.path.exists(config.VECTORIZER_PATH):
            raise FileNotFoundError("Model or Vectorizer not found. Please run train_pipeline.py first.")
        
        self.model = joblib.load(config.MODEL_PATH)
        self.vectorizer = joblib.load(config.VECTORIZER_PATH)
        self.fe.tfidf_vectorizer = self.vectorizer

    def predict_score(self, essay_text):
        """
        Predict score for a single essay.
        """
        # 1. Feature Extraction
        readability = self.fe.extract_readability_features(essay_text)
        linguistic = self.fe.extract_linguistic_features(essay_text)
        handcrafted_features = {**readability, **linguistic}
        
        features_df = pd.DataFrame([handcrafted_features])
        
        # 2. TF-IDF
        preprocessed_text = self.preprocessor.preprocess(essay_text)
        tfidf_matrix = self.fe.transform_tfidf([preprocessed_text])
        tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=self.vectorizer.get_feature_names_out())
        
        # 3. Combine
        X = pd.concat([features_df, tfidf_df], axis=1)
        
        # 4. Predict
        score = self.model.predict(X)[0]
        return score

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Essay Scoring Inference")
    parser.add_argument("--text", type=str, help="Essay text to score", default=None)
    args = parser.parse_args()

    try:
        engine = InferenceEngine()
        print("Model loaded successfully.")
        
        if args.text:
            score = engine.predict_score(args.text)
            print(f"Predicted Essay Score: {score:.2f}")
        else:
            print("\nEnter an essay to score (Ctrl+C to exit):")
            while True:
                try:
                    essay = input("\nEssay Text: ")
                    if not essay.strip():
                        continue
                    
                    score = engine.predict_score(essay)
                    print(f"Predicted Score: {score:.2f}")
                except EOFError:
                    break
            
    except FileNotFoundError as e:
        print(e)
    except KeyboardInterrupt:
        print("\nExiting...")
