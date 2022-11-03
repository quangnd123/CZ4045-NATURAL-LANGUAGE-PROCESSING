import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib
import pickle

from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,recall_score,precision_score,f1_score
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV

from src.models.Trainer import Trainer

class MultinomialNBTrainer(Trainer):
    def __init__(self):
        self.model_path = "models/MultinomialNB/model"
        self.score = 'f1_macro'
        
    def train(self, train_data):

        y_train = train_data['Sentiment']
        X_train = train_data['Comment']

        text_clf = Pipeline([('vect', CountVectorizer()),
                     ('tfidf', TfidfTransformer()),
                     ('clf', MultinomialNB())])

        tuned_parameters = {
            'vect__ngram_range': [(1, 1), (1, 2), (2, 2)],
            'tfidf__use_idf': (True, False),
            'tfidf__norm': ('l1', 'l2'),
            'clf__alpha': [1, 1e-1, 1e-2]
        }

        clf = GridSearchCV(text_clf, tuned_parameters, cv=10, scoring=self.score)

        clf.fit(X_train, y_train)

        joblib.dump(clf, self.model_path)



    def evaluate(self, test_data) -> dict:
        clf = joblib.load(self.model_path)
        
        y_test = test_data['Sentiment']
        X_test = test_data['Comment']

        nb_predict = clf.predict(X_test)
        nb_accuracy = accuracy_score(y_test,nb_predict)
        nb_f1_score = f1_score(y_test,nb_predict,pos_label='Recommended', average='weighted')

        metrics = {"Validation accuracy": nb_accuracy,
                    "F1 score": nb_f1_score}

        return metrics