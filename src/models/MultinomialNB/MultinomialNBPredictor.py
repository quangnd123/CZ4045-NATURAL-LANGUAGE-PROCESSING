import joblib
from typing import List

from src.models import Predictor


class MultinomialPredictor(Predictor):

    def __init__(self):
        self.model_path = "models/MultinomialNB/model"

    def load_model(self):
        self.model = joblib.load(self.model_path)
    
    def predict(self, text: List[str]):
        predictions = self.model.predict_proba(text)
        return [{"Negative":p[0], "Neutral":p[1], "Positive":p[2]} for p in predictions]