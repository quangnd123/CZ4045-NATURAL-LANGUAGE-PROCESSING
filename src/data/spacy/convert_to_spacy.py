import spacy
from spacy.tokens import DocBin
import pandas
from ekphrasis.classes.preprocessor import TextPreProcessor
from ekphrasis.classes.tokenizer import SocialTokenizer
from ekphrasis.dicts.emoticons import emoticons
from tqdm import tqdm
data = pandas.read_csv("./data/comments.csv", index_col=0)

train = data.sample(frac=0.75, random_state=74858)
valid = data.drop(train.index)

text_processor = TextPreProcessor(
    # terms that will be normalized
    normalize=['url', 'email', 'percent', 'money', 'phone', 'user',
        'time', 'date', 'number'],
    # terms that will be annotated
#     annotate={"hashtag", "allcaps", "elongated", "repeated",
#         'emphasis', 'censored'},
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
    tokenizer=SocialTokenizer(lowercase=True).tokenize,

    # list of dictionaries, for replacing tokens extracted from the text,
    # with other expressions. You can pass more than one dictionaries.
    dicts=[emoticons]
)



nlp = spacy.blank("en")
# the DocBin will store the example documents
def to_spacy_doc(data):
    db = DocBin()
    for _, row in tqdm(data.iterrows(), total=len(data.index)):
        if type(row["Comment"]) != type("a"):
            continue
        doc = nlp(' '.join(text_processor.pre_process_doc(row["Comment"])))
        doc.cats[str(int(row["Sentiment"]))] = True
        db.add(doc)
    return db


to_spacy_doc(train).to_disk("./data/spacy/train.spacy")
to_spacy_doc(valid).to_disk("./data/spacy/valid.spacy")
