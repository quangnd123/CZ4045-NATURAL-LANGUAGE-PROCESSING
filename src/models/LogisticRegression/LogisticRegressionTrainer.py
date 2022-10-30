from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
import pandas as pd
import numpy as np
import joblib
import pickle

from src.models.Trainer import Trainer

class LogisticRegressionTrainer(Trainer):
    def __init__(self):
        self.min_df = 10
        self.penalty = 'l2'
        self.solver = 'sag'
        self.C = 1.0
        self.model_path = "models/LogisticRegression/model"
        self.vectorizer_path = "models/LogisticRegression/vectorizer.pickle"
        
    def train(self, train_data):
        clf = LogisticRegression(multi_class='multinomial', penalty='l2', solver=self.solver, C=self.solver)

        vectorizer = TfidfVectorizer(min_df = self.min_df)

        X_train_bow = vectorizer.fit_transform(train_data['Comment'])
        y_train = np.array(train_data['Sentiment'])

        clf.fit(X_train_bow, y_train)

        joblib.dump(clf, self.model_path)

        pickle.dump(vectorizer, open(self.vectorizer_path, "wb"))



    def evaluate(self, test_data) -> dict:
        clf = joblib.load(self.model_path)
        vectorizer = pickle.load(open(self.vectorizer_path, "rb"))

        X_test_bow = vectorizer.fit_transform(test_data['Comment'])
        y_test = np.array(test_data['Sentiment'])

        metricsDict = {"Validation accuracy": clf.score(X_test_bow, y_test),
                        "F1 score": f1_score(y_test, clf.predict(X_test_bow), average='macro'),
                        "Log loss": log_loss(y_test, clf.predict_proba(X_test_bow))}

        return metricsDict