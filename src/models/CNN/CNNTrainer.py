from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Input,Conv1D,MaxPooling1D,Dense,GlobalMaxPooling1D,Embedding,Dropout,Flatten
from tensorflow.keras.models import Model, Sequential
from sklearn.metrics import confusion_matrix,classification_report,accuracy_score,recall_score,precision_score,f1_score
from keras.callbacks import EarlyStopping
from tensorflow import keras
import tensorflow as tf
import pandas as pd
import numpy as np
import pickle

from src.models.Trainer import Trainer

class CNNTrainer(Trainer):
    def __init__(self):
        self.epochs = 10
        self.batch_size = 100
        self.max_words = 10000
        self.max_sequence_len = 1000
        self.model_path = "models/CNN/model"
        self.tokenizer_path = "models/CNN/tokenizer.pickle"
        
    def train(self, train_data, valid_data):

        y_train = train_data['Sentiment']
        y_test = valid_data['Sentiment']
        X_train = train_data['Comment']
        X_test = valid_data['Comment']

        tokenizer = Tokenizer(self.max_words)
        tokenizer.fit_on_texts(X_train)
        sequence_train = tokenizer.texts_to_sequences(X_train)
        data_train = pad_sequences(sequence_train, maxlen=self.max_sequence_len)
        sequence_test = tokenizer.texts_to_sequences(X_test)
        data_test = pad_sequences(sequence_test, maxlen=self.max_sequence_len)

        W2V = tokenizer.word_index
        V = len(W2V)
        
        input = Input(shape=(self.max_sequence_len,))
        x = Embedding(input_dim=V+1, output_dim=32, input_length=self.max_sequence_len)(input)
        x = Conv1D(filters=32, kernel_size=3, padding='same', activation='relu')(x)
        x = MaxPooling1D(pool_size=2)(x)
        x = Dropout(0.5)(x)
        x = Dense(30, activation='relu')(x)
        x = Conv1D(filters=64, kernel_size=3, padding='same', activation='relu')(x)
        x = GlobalMaxPooling1D()(x)
        x = Dropout(0.5)(x)
        #x = Dense(30, activation='relu')(x)
        output = Dense(5, activation='softmax')(x)
        model = Model(input, output)

        model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=["sparse_categorical_accuracy"])
        cnn = model.fit(data_train, y_train, validation_data=(data_test,y_test), epochs=self.epochs, batch_size=self.batch_size, callbacks=[EarlyStopping(monitor='val_loss', patience=3, min_delta=0.0001)])

        pickle.dump(tokenizer, open(self.tokenizer_path, "wb"))
        model.save(self.model_path)

        return cnn

    def evaluate(self, test_data) -> dict:

        X_test = test_data['Comment']
        y_test = test_data["Sentiment"]

        tokenizer = pickle.load(open(self.tokenizer_path, 'rb'))

        data_test = tokenizer.texts_to_sequences(X_test)
        data_test = pad_sequences(X_test, maxlen=self.max_sequence_len)

        model = keras.models.load_model(self.model_path)

        model.evaluate(data_test, y_test)