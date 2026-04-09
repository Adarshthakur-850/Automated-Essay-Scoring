import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import BaseEstimator, RegressorMixin
import joblib

class EssayScorer(BaseEstimator, RegressorMixin):
    def __init__(self, model_type='rf', random_state=42):
        self.model_type = model_type
        self.random_state = random_state
        self.model = self._build_model()

    def _build_model(self):
        if self.model_type == 'linear':
            return LinearRegression()
        elif self.model_type == 'rf':
            return RandomForestRegressor(n_estimators=100, random_state=self.random_state)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def save_model(self, filepath):
        joblib.dump(self.model, filepath)

    def load_model(self, filepath):
        self.model = joblib.load(filepath)
