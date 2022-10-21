import spacy
from spacy.tokens import DocBin
import pandas
from ekphrasis.classes.preprocessor import TextPreProcessor
from ekphrasis.classes.tokenizer import SocialTokenizer
from ekphrasis.dicts.emoticons import emoticons
from tqdm import tqdm
data = pandas.read_csv("../../../data/comments_preprocessed.csv", index_col=0)

train = data.sample(frac=0.75, random_state=74858)
valid = data.drop(train.index)

nlp = spacy.blank("en")
# the DocBin will store the example documents
def to_spacy_doc(data):
    db = DocBin()
    for _, row in tqdm(data.iterrows(), total=len(data.index)):
        if type(row["Comment"]) != type("a"):
            continue
        doc = nlp(row["Comment"])
        doc.cats[str(int(row["Sentiment"]))] = True
        db.add(doc)
    return db


to_spacy_doc(train).to_disk("../../../data/spacy/preprocessed/train.spacy")
to_spacy_doc(valid).to_disk("../../../data/spacy/preprocessed/valid.spacy")
