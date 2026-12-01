# Comparing SimpleRNN and Bidirectional LSTM for Airline Tweet Sentiment Analysis

Comparing SimpleRNN and Bidirectional LSTM for 3-class sentiment analysis (`negative`, `neutral`, `positive`) of US airline tweets, with a browser-based BiLSTM demo.

- **GitHub Repository:** [https://github.com/asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment](https://github.com/asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment)

## Dataset
- **Source:** [Twitter US Airline Sentiment Dataset](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) – CrowdFlower (available on Kaggle)
- **Licence:** CC BY-NC-SA 4.0
- **Classes:** `negative`, `neutral`, `positive`

*Note: `Tweets.csv` is kept locally inside `data/` and excluded from Git via `.gitignore`.*

## Current Project Structure

```text
rnn-vs-bilstm-tweet-sentiment/
├── data/               # Local dataset folder (ignored by Git)
├── notebooks/          # Training and evaluation notebook
├── site/
│   ├── plots/          # Evaluation charts (to be generated)
│   └── downloads/      # Exported models and reports (to be generated)
├── README.md
├── requirements.txt
└── .gitignore
```

## Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment.git
cd rnn-vs-bilstm-tweet-sentiment
```

### 2. Create Required Folders
```bash
mkdir -p data notebooks site/plots site/downloads
```

### 3. Set Up Python Environment
```bash
python -m venv venv
```

Activate the environment:
- **Windows (Git Bash):** `source venv/Scripts/activate`
- **Windows (Command Prompt):** `venv\Scripts\activate`
- **macOS / Linux:** `source venv/bin/activate`

Install dependencies:
```bash
pip install -r requirements.txt
```

### 4. Add the Dataset Locally
1. Download `Tweets.csv` from [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment).
2. Save it to `data/Tweets.csv`.

### 5. Run Local Server (For Web App Testing)
Once web files are added inside `site/`, preview locally using:
```bash
python -m http.server 8000 --directory site
```
Then open `http://localhost:8000` in your browser.

## Author
- **Name:** Asad Ali Sajjad
