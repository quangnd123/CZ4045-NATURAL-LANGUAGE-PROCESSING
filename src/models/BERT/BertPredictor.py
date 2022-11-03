from typing import List

import tensorflow as tf
from transformers import BertTokenizer, TFBertForSequenceClassification 

from src.models import Predictor

class BERTPredictor(Predictor):

    def __init__(self):
        super().__init__()
        self.model_path = "models/BERT/"
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    '''
        Load model, then weights of trained model
    '''
    def load_model(self):
        ckpt = tf.train.latest_checkpoint(self.model_path)
        self.model = TFBertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=3)
        self.model.load_weights(ckpt)

    '''
       Predict
    '''
    def predict(self, texts: List[str]):
        tf_batch = self.tokenizer(texts, max_length=128, padding=True, truncation=True, return_tensors='tf')
        prediction = self.model(tf_batch)
        tf_predictions = tf.nn.softmax(prediction[0], axis=-1)

        return [{"Negative":p[0], "Neutral":p[1], "Positive":p[2]} for p in tf_predictions.numpy()]

        # predicted = tf.argmax(tf_predictions, axis=1)
        # predicted = predicted.numpy()

        # labels = ["Negative", "Neutral", "Positive"]
        # final_list = []
        # for p in predicted:
        #     final_list.append(labels[p])

        # return final_list


#How to run
# predictor = BERTPredictor()
# predictor.load_model()
# print(predictor.predict(["Hello this is good", "This video is boring and bad"]))