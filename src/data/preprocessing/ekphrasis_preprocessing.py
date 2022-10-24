import pandas
import numpy as np
from ekphrasis.classes.preprocessor import TextPreProcessor
from ekphrasis.classes.tokenizer import SocialTokenizer
from ekphrasis.dicts.emoticons import emoticons
from tqdm import tqdm

from clean_comments import select_proper_data, filterPrintable

data = pandas.read_csv("../../../data/comments.csv", index_col=0)

additional_data = pandas.read_csv("../../../data/spam_or_ham_and_sentiment_version1.csv")[["Comment in English", "Sentiment"]]
additional_data.rename(columns = {"Comment in English": "Comment"})
additional_data = additional_data[additional_data["Sentiment"] != "positive"]
additional_data["Sentiment"] = additional_data["Sentiment"].apply(lambda x: 0 if x == "negative" else 1)
data = pandas.concat([data, additional_data])

train = data.sample(frac=0.75, random_state=74858)
valid = data.drop(train.index)
test = pandas.read_csv("../../../data/annotated_final.csv", index_col=0)

text_processor = TextPreProcessor(
    # terms that will be normalized
    normalize=['url', 'email', 'percent', 'money', 'phone', 'user',
        'time', 'date', 'number'],
    fix_html=True,  # fix HTML tokens

    # corpus from which the word statistics are going to be used
    # for word segmentation
    segmenter="twitter",

    # corpus from which the word statistics are going to be used
    # for spell correction
    corrector="twitter",

    unpack_hashtags=True,  # perform word segmentation on hashtags
    unpack_contractions=True,  # Unpack contractions (can't -> can not)
    spell_correct_elong=True,  # spell correction for elongated words

    # select a tokenizer. You can use SocialTokenizer, or pass your own
    # the tokenizer, should take as input a string and return a list of tokens
    # tokenizer=SocialTokenizer(lowercase=True).tokenize,

    # list of dictionaries, for replacing tokens extracted from the text,
    # with other expressions. You can pass more than one dictionaries.
    dicts=[emoticons]
)


def transform(data):
    data.dropna()
    data['Comment'].replace('', np.nan, inplace=True)
    data['Comment'].replace(' ', np.nan, inplace=True)
    data.dropna(subset=("Comment",), inplace=True)
    print("Len before", len(data))
    data["Comment"] = data["Comment"].apply(lambda x: text_processor.pre_process_doc(x))
    data["Comment"] = data["Comment"].parallel_apply(filterPrintable)
    data = select_proper_data(data)
    data.drop_duplicates(subset="Comment", inplace=True)
    print("Len after", len(data))

    data["Sentiment"] = data["Sentiment"].astype(int)

    return data


transform(train[["Comment", "Sentiment"]].copy()).to_csv("../../../data/comments_preprocessed_ekphrasis_train.csv")
transform(valid[["Comment", "Sentiment"]].copy()).to_csv("../../../data/comments_preprocessed_ekphrasis_valid.csv")
transform(test[["Comment", "Sentiment"]].copy()).to_csv("../../../data/comments_preprocessed_ekphrasis_test.csv")
