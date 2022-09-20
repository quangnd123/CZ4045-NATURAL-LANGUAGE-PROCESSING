import json
from youtube_api import YoutubeAPIClient
import os

RAW_DATA_PATH = "../../data"

api_client = YoutubeAPIClient(api_key="AIzaSyBtiwTNzTrRKn34sESw5cFa47o9H6LgBvA")

videos = ["POe9SOEKotk", "rk-yNZj3qv0", "mfsFTWdRfkw", "ht8IxB6MnSI", "Z25FKij8_eA",
          "SdLShOCvVeM", "D4qAQYlgZQs", "0-wPm99PF9U", "nyPcE29NNBU", "Rsxao9ptdmI"
          ]

comments = []

for video in videos:
    print(f"Processing: {video}")
    comments.append(api_client.get_n_newest_comments(video, 500))


os.makedirs(RAW_DATA_PATH, exist_ok=True)
with open(RAW_DATA_PATH + "/test_comments_raw.json", 'w') as fp:
    json.dump(comments, fp, indent=4)
