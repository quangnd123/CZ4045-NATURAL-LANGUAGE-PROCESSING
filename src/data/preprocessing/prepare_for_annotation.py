import json
import pandas as pd

from clean_comments import preprocess_data, select_proper_data

with open("../../../data/test_comments_raw.json") as fp:
    test_comments = json.load(fp)

data_frames = []

for video in test_comments:
    print(video[0]["snippet"]["videoId"])
    video_data = []
    for comment in video:
        video_data.append([comment["snippet"]["videoId"], comment["id"], comment["snippet"]["topLevelComment"]["snippet"]["textDisplay"]])
    video_df = pd.DataFrame(video_data, columns=["VideoId", "CommentId", "Comment"])
    video_df = select_proper_data(video_df)
    video_df = video_df.sample(n=len(video_df), random_state=67536)
    video_df.to_csv(f"../../../data/annotate/{video_df.iloc[0,0]}.csv")
    data_frames.append(video_df)

pd.concat(data_frames).sample(frac=1, random_state=1234567).to_csv(f"../../../data/annotate/concat.csv")
