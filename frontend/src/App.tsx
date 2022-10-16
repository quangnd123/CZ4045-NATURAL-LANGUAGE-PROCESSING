import React from 'react';
import logo from './logo.svg';
import './App.css';
import SentimentText from "./components/SentimentText";

function App() {
  return (
    <div className="App">
      <header className="App-header">
        <img src={logo} className="App-logo" alt="logo" />
        <SentimentText/>
      </header>
    </div>
  );
}

export default App;
