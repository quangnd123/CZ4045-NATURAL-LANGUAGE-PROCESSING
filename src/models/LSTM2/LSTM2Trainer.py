import numpy as np 
import pandas as pd
from tensorflow import keras
from keras.preprocessing.text import Tokenizer
from keras_preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import Dense, Embedding, LSTM, Bidirectional
from keras.callbacks import EarlyStopping
from keras.layers import Dropout
import pickle

from src.models.Trainer import Trainer

class LSTM2Trainer(Trainer):
    def __init__(self):
        self.MAX_NB_WORDS = 50000
        self.MAX_SEQUENCE_LENGTH = 1000
        self.EMBEDDING_DIM = 100
        self.activation = "relu"
        self.epochs = 10
        self.batch_size = 100
        self.model_path = "models/LSTM2/model"
        self.tokenizer_path = "models/LSTM2/tokenizer.pickle"
        



    def train(self, train_data, valid_data):
        tokenizer = Tokenizer(num_words=self.MAX_NB_WORDS, filters='!"#$%&()*+,-./:;<=>?@[\]^_`{|}~', lower=True)
        tokenizer.fit_on_texts(train_data['Comment'].values)
    
        X_train = tokenizer.texts_to_sequences(train_data['Comment'].values)
        X_train = pad_sequences(X_train, maxlen=self.MAX_SEQUENCE_LENGTH)

        X_test = tokenizer.texts_to_sequences(valid_data['Comment'].values)
        X_test = pad_sequences(X_test, maxlen=self.MAX_SEQUENCE_LENGTH)
    
        y_train = np.array(train_data["Sentiment"])
        y_test = np.array(valid_data["Sentiment"])

        model = Sequential()
        model.add(Embedding(self.MAX_NB_WORDS, self.EMBEDDING_DIM, input_length=X_train.shape[1]))
        model.add(Dropout(0.5))
        model.add(Bidirectional(LSTM(100, dropout=0.5, recurrent_dropout=0)))
        model.add(Dense(10, activation=self.activation))
        model.add(Dense(3, activation='softmax'))
        model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

        history = model.fit(X_train, y_train, epochs=self.epochs, batch_size=self.batch_size,
                            validation_data=(X_test,y_test),
                            callbacks=[EarlyStopping(monitor='val_loss', patience=3, min_delta=0.0001)])
        
        pickle.dump(tokenizer, open(self.tokenizer_path, "wb"))
        model.save(self.model_path)

        return history



    def evaluate(self, test_data) -> dict:
        tokenizer = pickle.load(open(self.tokenizer_path, 'rb'))

        X_test = tokenizer.texts_to_sequences(test_data['Comment'].values)
        X_test = pad_sequences(X_test, maxlen=self.MAX_SEQUENCE_LENGTH)

        y_test = np.array(test_data["Sentiment"])

        model = keras.models.load_model(self.model_path)

        model.evaluate(X_test, y_test)