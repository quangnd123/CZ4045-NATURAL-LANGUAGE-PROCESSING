# Imports
import numpy as np
import string
from pandarallel import pandarallel
pandarallel.initialize(progress_bar=True)

from notebooks.constants import contractions

import nltk
w_tokenizer = nltk.tokenize.WhitespaceTokenizer()
lemmatizer = nltk.stem.WordNetLemmatizer()

#Please download these resources if you have'nt
# nltk.download('stopwords')
# nltk.download('wordnet')
from nltk.corpus import stopwords

from spacy_language_detection import LanguageDetector
from spacy.language import Language
import spacy
import cleantext

def get_lang_detector(nlp, name):
        return LanguageDetector(seed=123)
#Use only once
try:
    Language.factory("language_detector", func=get_lang_detector)
except:
    print("Already set up")

import pycld2 as cld2



# ------------- Helper Functions -------------#
def convertContractions(string):
    contraction_keys = list(contractions.keys())
    return " ".join(
        contractions.get(word) if word in contraction_keys else word
        for word in string.split()
    )


def filterPrintable(text):
    printable = set(string.printable)
    return "".join(filter(lambda x: x in printable, text))

def lemmatize_text(text):
    return " ".join([lemmatizer.lemmatize(w) for w in w_tokenizer.tokenize(text)])

def check_sentence_spacy(text, lang_detect):
    doc = lang_detect(text)
    detect_language = doc._.language
    if detect_language["language"] != "en":
        return 0.0
    return detect_language["score"]

def filter_non_english_spacy(df, threshold=0.2):
    lang_detect = spacy.load("en_core_web_sm")
    lang_detect.add_pipe("language_detector", last=True)
    df["LangProbability"] = df["Comment"].parallel_apply(lambda text: check_sentence_spacy(text, lang_detect))
    df = df[df["LangProbability"] >= threshold].copy()
    df.drop(columns=["LangProbability"], inplace=True)
    return df

def check_sentence_pycld2(text):
    isReliable, textBytesFound, details = cld2.detect(text)
    if not isReliable:
        return 0
    details = details[0]
    if not details[1] == "en":
        return 0
    return details[2]

def filter_non_english_pycld2(df, threshold=0.2):
    df["LangProbability"] = df["Comment"].parallel_apply(check_sentence_pycld2)
    df = df[df["LangProbability"] >= threshold].copy()
    df.drop(columns=["LangProbability"], inplace=True)
    return df

# Data Preprocessing Function
# Assumption: DataFrame has a Comment column
def select_proper_data(df):
    df_copy = df.copy()

    df_copy["IsValid"] = df_copy["Comment"].parallel_apply(lambda text: cleantext.replace_urls(text, replace_with=" URL "))\
        .parallel_apply(convertContractions)\
        .parallel_apply(filterPrintable)\
        .parallel_apply(check_sentence_pycld2)\
        .parallel_apply(lambda x: x > 0.2)

    return df[df_copy["IsValid"]]

def preprocess_data(df):
    # ------------- Process the initial data -------------#
    df_copy = df.copy()

    # Remove NaNs
    print("Dropping NaNs")
    df_copy['Comment'].replace('', np.nan, inplace=True)
    df_copy['Comment'].replace(' ', np.nan, inplace=True)
    df_copy.dropna(subset=("Comment",), inplace=True)

    print("Replacing urls")
    df_copy['Comment'] = df_copy["Comment"].parallel_apply(lambda text: cleantext.replace_urls(text))

    print("Replacing emails")
    df_copy['Comment'] = df_copy["Comment"].parallel_apply(lambda text: cleantext.replace_emails(text))

    print("Replacing numbers")
    df_copy['Comment'] = df_copy["Comment"].parallel_apply(lambda text: cleantext.replace_numbers(text))

    # Convert contractions e.g. "I'm" to "I am"
    print("Converting contractions")
    df_copy["Comment"] = df_copy["Comment"].parallel_apply(convertContractions)

    # Filter out emojis and non-english/printable chars
    print("Filtering emojis")
    df_copy["Comment"] = df_copy["Comment"].parallel_apply(filterPrintable)

    # Filter non-English comments
    print("Filtering non English comments")
    df_copy = filter_non_english_pycld2(df_copy)#filter_non_english_spacy(df_copy)

    # Convert all comments to lowercase
    print("Lowering strings")
    df_copy["Comment"] = df_copy["Comment"].str.lower()

    # remove punctuation
    print("Removing punctuations")
    df_copy["Comment"] = df_copy["Comment"].str.replace("[^\w\s]", "")

    # remove stopwords
    print("Removing stopwords")
    stop = stopwords.words("english")
    df_copy["Comment"] = df_copy["Comment"].parallel_apply(
        lambda x: " ".join(x for x in x.split() if x not in stop)
    )

    # Remove duplicate comments
    print("Removing duplicates")
    df_copy.drop_duplicates(subset="Comment", inplace=True)

    # lemmatization
    print("Lematization")
    df_copy["Comment"] = df_copy["Comment"].apply(lemmatize_text)

    df_copy["Sentiment"] = df_copy["Sentiment"].astype(int)

    return df_copy
