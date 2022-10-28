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

from src.models.Trainer import Trainer

class BiLSTMTrainer(Trainer):
    def __init__(self):
        self.vectorizer = None
        self.model = None
        self.max_tokens = 10000
        self.max_length = 256
        self.n_classes = 3
        self.model_path = "models/BiLSTM/model"
        self.vectorizer_path = "models/BiLSTM/vectorize_layer_model"

    def train(self, train_data, valid_data):
        data_train, y_train = train_data["Comment"], tf.keras.utils.to_categorical(train_data["Sentiment"].astype(int), num_classes = 3)
        data_valid, y_valid = valid_data["Comment"], tf.keras.utils.to_categorical(valid_data["Sentiment"].astype(int), num_classes = 3)

        class_weights = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(train_data["Sentiment"]), y=train_data["Sentiment"])
        class_weights = dict(zip(np.unique(train_data["Sentiment"]), class_weights))

        vectorize_layer = TextVectorization(
         max_tokens=self.max_tokens,
         output_mode='int',
         output_sequence_length=self.max_length)

        vectorize_layer.adapt(data_train)
        X_train = vectorize_layer(data_train)
        X_valid = vectorize_layer(data_valid)

        vectorize_layer_model = tf.keras.models.Sequential()
        vectorize_layer_model.add(tf.keras.Input(shape=(1,), dtype=tf.string))
        vectorize_layer_model.add(vectorize_layer)

        vectorize_layer_model.save(self.vectorizer_path, save_format="tf")

        model = self.model_with_1_layer()

        model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=["categorical_accuracy", tfa.metrics.F1Score(3,"macro")])
        history = model.fit(X_train, y_train, validation_data=(X_valid,y_valid), class_weight=class_weights, epochs=20, batch_size=100, callbacks=[earlyStopping, mcp_save, reduce_lr_loss])

        model.save(self.model_path)
        return history

    def evaluate(self, test_data) -> dict:
        data_test, y_test = test_data["Comment"], tf.keras.utils.to_categorical(test_data["Sentiment"].astype(int), num_classes=self.num_classes )

        vectorize_layer_model = tf.keras.models.load_model(self.vectorizer_path)
        vectorize_layer = vectorize_layer_model.layers[0]

        X_test = vectorize_layer(data_test)

        model = tf.keras.models.load_model(self.model_path)
        model.evaluate(X_test, y_test)


    def model_with_1_layer(self):
      seed(636)
      set_random_seed(544)
      input = Input(shape=(self.max_length,))
      x = Embedding(input_dim=self.max_tokens, output_dim=32, input_length=self.max_length)(input)
      x = Bidirectional(LSTM(10))(x)
      x = Dense(self.n_classes, activation="softmax")(x)
      model = Model(input, x)
      return model
