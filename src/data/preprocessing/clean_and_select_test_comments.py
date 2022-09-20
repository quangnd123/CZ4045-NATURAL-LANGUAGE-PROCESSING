import json
import pandas as pd

from clean_comments import preprocess_data

with open("../../../data/test_comments_raw.json") as fp:
    test_comments = json.load(fp)

data_frames = []

for video in test_comments:
    video_data = []
    for comment in video:
        video_data.append([comment["snippet"]["videoId"], comment["id"], comment["snippet"]["topLevelComment"]["snippet"]["textDisplay"]])
    video_df = pd.DataFrame(video_data, columns=["VideoId", "CommentId", "Comment"])
    video_df = preprocess_data(video_df)
    data_frames.append(video_df.sample(n=100, random_state=67536))


concatanated_dataframes = pd.concat(data_frames)
concatanated_dataframes.to_csv("../../../data/unlabeled_data.csv")
