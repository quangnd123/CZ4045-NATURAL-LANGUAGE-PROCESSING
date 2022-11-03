from keras_preprocessing.sequence import pad_sequences
from tensorflow import keras
import pandas as pd
import numpy as np
import pickle
from typing import List

from src.models import Predictor


class CNNPredictor(Predictor):

    def __init__(self):
        self.max_sequence_len = 1000
        self.model_path = "models/CNN/model"
        self.tokenizer_path = "models/CNN/tokenizer.pickle"

    def load_model(self):
        self.tokenizer = pickle.load(open(self.tokenizer_path, 'rb'))
        self.model = keras.models.load_model(self.model_path)
    
    def predict(self, text: List[str]):
        tokenizer = self.tokenizer
        model = self.model

        X_test = tokenizer.texts_to_sequences([text])
        X_test = pad_sequences(X_test, maxlen=self.max_sequence_len)

        prediction = model.predict(X_test)

        return [{"Negative":p[0], "Neutral":p[1], "Positive":p[2]} for p in prediction]