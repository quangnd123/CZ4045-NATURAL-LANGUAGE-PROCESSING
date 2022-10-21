from fastapi import Request, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import spacy
from ekphrasis.classes.preprocessor import TextPreProcessor
from ekphrasis.classes.tokenizer import SocialTokenizer
from ekphrasis.dicts.emoticons import emoticons

from youtube_api import YoutubeAPIClient

nlp = spacy.load("../models/fast1/model-best")

text_processor = TextPreProcessor(
    normalize=['url', 'email', 'percent', 'money', 'phone', 'user',
        'time', 'date', 'number'],
    fix_html=True,  # fix HTML tokens
    segmenter="twitter",
    corrector="twitter",
    unpack_hashtags=True,  # perform word segmentation on hashtags
    unpack_contractions=True,  # Unpack contractions (can't -> can not)
    spell_correct_elong=True,  # spell correction for elongated words
    tokenizer=SocialTokenizer(lowercase=True).tokenize,

    dicts=[emoticons]
)

youtube_api_client = YoutubeAPIClient("AIzaSyBtlgH_bgJXTpLbWFE-piFe8MHF2Fj_EME")

class Item(BaseModel):
    text: str


app = FastAPI()

origins = [
    "http://localhost:3000",
    "localhost:3000"
]


app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.put("/sentiment/text")
async def get_body(item: Item):
    processed_text = ' '.join(text_processor.pre_process_doc(item.text))
    return nlp(processed_text).cats


@app.put("/sentiment/youtubeid")
async def get_body(item: Item):
    youtube_id = item.text
    try:
        comments = youtube_api_client.get_n_newest_comments(youtube_id)
    except:
        return []
    comments = [comment["snippet"]["topLevelComment"]["snippet"]["textDisplay"] for comment in comments]
    preprocessed = [' '.join(text_processor.pre_process_doc(comment)) for comment in comments]
    return [nlp(text).cats for text in preprocessed]
