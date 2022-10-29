from typing import List

import numpy as np
import tensorflow_addons as tfa
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import TextVectorization, Input, Embedding, Bidirectional, LSTM, Dense, Softmax, Dropout, Layer
from tensorflow.keras.models import Model
import keras.backend as K
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import tensorflow as tf
from sklearn.utils import class_weight
from numpy.random import seed
from tensorflow.keras.utils import set_random_seed


from src.models import Predictor

class BiLSTMPredictor(Predictor):

    def __init__(self):
        super().__init__()
        self.vectorize_layer = None
        self.model_path = "models/BiLSTM/model"
        self.vectorizer_path = "models/BiLSTM/vectorize_layer_model"

    def load_model(self):
        vectorize_layer_model = tf.keras.models.load_model(self.vectorizer_path)
        self.vectorize_layer = vectorize_layer_model.layers[0]

        self.model = tf.keras.models.load_model(self.model_path)

    def predict(self, texts: List[str]):
        X_test = self.vectorize_layer(texts)
        prediction = self.model.predict(X_test)
        return [{"Negative":p[0], "Neutral":p[1], "Positive":p[2]} for p in prediction]


#How to run
# predictor = BiLSTMPredictor()
# predictor.load_model()
# print(predictor.predict(["Hello this is good", "This video is boring and bad"]))
