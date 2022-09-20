#Guide: https://www.techgeekbuzz.com/blog/how-to-extract-youtube-comments-in-python-using-youtube-api/
from googleapiclient.discovery import build

class YoutubeAPIClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.resource = build('youtube', 'v3', developerKey=api_key)

    def get_comments(self, video_id: str, n_comments: int = 100, page_token=None, order="orderUnspecified"):
        request = self.resource.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=n_comments,
            order=order,
            textFormat="plainText",
            pageToken=page_token
        )
        response = request.execute()
        comments = response['items']
        next_page_token = response['nextPageToken'] if 'nextPageToken' in response else None
        return comments, next_page_token

    def get_n_newest_comments(self, video_id, n=100):
        all_comments = []
        page_token = None
        while len(all_comments) < n:
            comments, next_page_token = self.get_comments(video_id,
                                         n_comments=min(100, n - len(all_comments)),
                                         page_token=page_token,
                                         order="time"
                                         )
            all_comments.extend(comments)
            if next_page_token is None:
                break
            page_token = next_page_token

        return all_comments
