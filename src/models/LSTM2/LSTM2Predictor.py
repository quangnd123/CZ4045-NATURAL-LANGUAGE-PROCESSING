from typing import List
import numpy as np 
import pandas as pd
from tensorflow import keras
from keras_preprocessing.sequence import pad_sequences
import pickle

from src.models import Predictor


class LSTM2Predictor(Predictor):

    def __init__(self):
        self.MAX_SEQUENCE_LENGTH = 1000
        self.model_path = "models/LSTM2/model"
        self.tokenizer_path = "models/LSTM2/tokenizer.pickle"
    
    def predict(self, text: List[str]):
        tokenizer = self.tokenizer
        model = self.model

        X_test = tokenizer.texts_to_sequences([text])
        X_test = pad_sequences(X_test, maxlen=self.MAX_SEQUENCE_LENGTH)

        pred = model.predict(X_test)

        prediction = {"Negative":pred[0][0], "Neutral":pred[0][1], "Positive":pred[0][2]}

        return prediction
    
    def load_model(self):
        self.tokenizer = pickle.load(open(self.tokenizer_path, 'rb'))
        self.model = keras.models.load_model(self.model_path)