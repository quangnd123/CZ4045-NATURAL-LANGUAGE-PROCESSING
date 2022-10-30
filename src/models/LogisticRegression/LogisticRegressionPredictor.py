from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd
import numpy as np
import joblib
import pickle
from typing import List

from src.models import Predictor


class LogisticRegressionPredictor(Predictor):

    def __init__(self):
        self.min_df = 10
        self.model_path = "models/LogisticRegression/model"
        self.vectorizer_path = "models/LogisticRegression/vectorizer.pickle"

    def load_model(self):
        self.model = joblib.load(self.model_path)
        self.vectorizer = pickle.load(open(self.vectorizer_path, "rb"))
    
    def predict(self, text: List[str]):
        X = self.vectorizer.transform(text)
        predictions = self.model.predict_proba(X)
        return [{"Negative":predictions[0][0], "Neutral":predictions[0][1], "Positive":predictions[0][2]}]