import spacy
from spacy.tokens import DocBin
import pandas
from tqdm import tqdm
data = pandas.read_csv("./data/comments.csv", index_col=0)

train = data.sample(frac=0.75, random_state=74858)
valid = data.drop(train.index)

test = pandas.read_csv("./data/annotated_final.csv", index_col=0)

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


to_spacy_doc(train).to_disk("./data/spacy/train.spacy")
to_spacy_doc(valid).to_disk("./data/spacy/valid.spacy")
to_spacy_doc(test).to_disk("./data/spacy/test.spacy")
