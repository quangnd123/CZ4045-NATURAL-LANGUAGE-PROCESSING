import React, {useState} from 'react';
import axios from 'axios';


function SentimentText() {
  const [text, setText] = useState("This is awesome");
  const [sentimentText, setSentimentText] = useState({});
  const [youtubeId, setYouTubeId] = useState("0hiskhctLJ4")
  const [sentimentYoutubeId, setSentimentYoutubeId] = useState({});

async function onChangeText(event: React.ChangeEvent<HTMLInputElement>) {
  setText(event.target.value)
  const result = await axios.put("http://localhost:8000/sentiment/text", {text:event.target.value}, {
    headers: { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'}
  });
  setSentimentText(result.data);
}

async function onChangeYoutubeID(event: React.ChangeEvent<HTMLInputElement>) {
  setYouTubeId(event.target.value);
  const result = await axios.put("http://localhost:8000/sentiment/youtubeid", {text:event.target.value}, {
    headers: { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'}
  });
  const resultsArray: Array<{[key: string]: number}> = result.data;
  const reduced = resultsArray.reduce((prev: {[key:string]:number}, cur: {[key:string]:number}) => { 
    return {"0":prev["0"]+cur["0"], "1":prev["1"]+cur["1"], "2":prev["2"]+cur["2"]}
  }, {"0":0, "1":0, "2":0});
  setSentimentYoutubeId({"0": reduced["0"]/resultsArray.length, "1": reduced["1"]/resultsArray.length, "2": reduced["2"]});
}

  return (
    <div className="App">
      <h4>Text</h4>
      <input type="text" name="name" value={text} onChange={onChangeText}/>
      <h4>Text Sentiment</h4>
      <p>{JSON.stringify(sentimentText)}</p>
      <h4>Youtube Video Id</h4>
      <input type="text" name="name" value={youtubeId} onChange={onChangeYoutubeID}/>
      <h4>Youtube Video Sentiment</h4>
      <p>{JSON.stringify(sentimentYoutubeId)}</p>
    </div>
  );
}

export default SentimentText;
