import pandas
import numpy as np
from ekphrasis.classes.preprocessor import TextPreProcessor
from ekphrasis.classes.tokenizer import SocialTokenizer
from ekphrasis.dicts.emoticons import emoticons
from tqdm import tqdm

from clean_comments import select_proper_data, filterPrintable, preprocess_data

data = pandas.read_csv("../../../data/comments.csv", index_col=0)[["Comment","Sentiment"]]

additional_data = pandas.read_csv("../../../data/spam_or_ham_and_sentiment_version1.csv")[["Comment in English", "Sentiment"]]
additional_data.rename(columns = {"Comment in English": "Comment"})
additional_data = additional_data[additional_data["Sentiment"] != "positive"]
additional_data["Sentiment"] = additional_data["Sentiment"].apply(lambda x: 0 if x == "negative" else 1)
data = pandas.concat([data, additional_data])

train = data.sample(frac=0.75, random_state=74858)
valid = data.drop(train.index)

test = pandas.read_csv("../../../data/annotated_final.csv", index_col=0)

def transform(data):
    return preprocess_data(data)


transform(train[["Comment", "Sentiment"]].copy()).to_csv("../../../data/comments_preprocessed_train.csv")
transform(valid[["Comment", "Sentiment"]].copy()).to_csv("../../../data/comments_preprocessed_valid.csv")
transform(test[["Comment", "Sentiment"]].copy()).to_csv("../../../data/comments_preprocessed_test.csv")
