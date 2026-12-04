# Comparing SimpleRNN, LSTM, and Bidirectional LSTM for Airline Tweet Sentiment Analysis

Comparative Deep Learning study evaluating **SimpleRNN**, **LSTM**, and **Bidirectional LSTM (BiLSTM)** for 3-class sentiment classification (`negative`, `neutral`, `positive`) on the **Twitter US Airline Sentiment** dataset, paired with a zero-backend browser inference studio.

- **GitHub Repository:** [https://github.com/asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment](https://github.com/asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment)
- **Dataset:** [Twitter US Airline Sentiment Dataset](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (CrowdFlower, CC BY-NC-SA 4.0)

---

## Key Highlights

- **Pretrained GloVe Twitter `200d` Embeddings:** Achieves **89.0%** vocabulary coverage (`8,242 / 9,264` words matched out of a `15,000`-word cap) with a 2-stage training schedule (10 epochs frozen warmup followed by 8 epochs of low-LR embedding fine-tuning).
- **Sequence Dual-Pooling Head:** Concatenates `GlobalAveragePooling1D` and `GlobalMaxPooling1D` across all recurrent timesteps (`MAX_LEN = 55`) to capture both overall tweet context and localized sentiment spikes.
- **Imbalance-Aware Optimization:** Uses smoothed inverse-frequency class weights (`power = 0.75`), `AdamW` weight decay, and a custom `MacroF1Checkpoint` callback that preserves the highest-performing validation Macro-F1 weights.
- **Zero-Backend Multi-Model Web Studio (`site/`):** Pure-JavaScript inference engine (`infer.js`) decodes lossless Float32 Base64 weights (`model.json`) to run **BiLSTM**, **LSTM**, and **SimpleRNN** side-by-side in the browser with verified numerical parity (`max diff: 5.65e-7`) against Python Keras.

---

## Held-Out Test Set Benchmarks

Evaluated on a stratified 70% / 15% / 15% split (`2,196` held-out test tweets):

| Model | Test Macro-F1 (Primary) | Test Weighted-F1 | Test Accuracy | Negative F1 | Neutral F1 | Positive F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BiLSTM (Winner)** | **0.7560** | **0.8030** | **79.78%** | **0.8689** | **0.6445** | 0.7545 |
| **LSTM** | 0.7504 | 0.7952 | 78.78% | 0.8589 | 0.6361 | **0.7562** |
| **SimpleRNN** | 0.7277 | 0.7832 | 78.14% | 0.8598 | 0.6077 | 0.7157 |

---

## Model Architecture & Preprocessing Pipeline

### 1. Tweet Cleaning & Tokenization
Both Python training and JavaScript browser inference execute identical preprocessing rules:
- **Emoji Semantics:** Converts sentiment emojis into descriptive words (`emoji.demojize` in Python; mapped dictionary in `infer.js`).
- **Social Token Normalization:** Replaces `@mentions` with `user` and URLs with `url` to align with GloVe Twitter vocabulary tokens.
- **CamelCase Hashtag Splitting:** Splits compound hashtags before lowercasing (e.g., `#WorstFlightEver` becomes `worst flight ever`).
- **Contraction Expansion:** Expands negations and auxiliaries (`can't` to `cannot`, `n't` to ` not`, `'re` to ` are`, `'ve` to ` have`, `'ll` to ` will`, `'d` to ` would`, `'m` to ` am`) so negation cues match pretrained vectors.
- **Punctuation & OOV Handling:** Preserves `!` and `?` as standalone tokens, pads/truncates sequences to `55` tokens, and maps out-of-vocabulary words to `<unk>`.

### 2. Network Topology
```text
Input (55 token IDs)
  -> Embedding (15,000 x 200d GloVe Twitter)
  -> SpatialDropout1D (0.3)
  -> Recurrent Layer (96 units: SimpleRNN | LSTM | Bidirectional LSTM)
  -> Concatenate [GlobalAveragePooling1D, GlobalMaxPooling1D]
  -> Dropout (0.35)
  -> Dense (64 units, ReLU, L2=1e-4)
  -> Dropout (0.25)
  -> Dense (3 units, Softmax: negative, neutral, positive)
```

---

## Project Structure

```text
rnn-vs-bilstm-tweet-sentiment/
├── data/                       # Local dataset folder (Tweets.csv; excluded via .gitignore)
├── notebooks/                  # Training, evaluation, and export Jupyter/Colab notebook
├── reports/                    # Test metrics CSV, full JSON report, and misclassified tweets log
├── training_artifacts/         # Saved .keras models, .weights.h5 checkpoints, vocab.json, config.json
├── site/                       # Standalone browser inference web studio
│   ├── index.html              # Interactive UI, theme switcher, benchmarks & chart lightbox
│   ├── infer.js                # Pure-JS SimpleRNN / LSTM / BiLSTM forward-pass engine
│   ├── model.json              # Lossless Float32 Base64 weights and vocabulary map
│   ├── parity.json             # Python reference probabilities for automated JS parity checks
│   ├── results.json            # Held-out test metrics and per-class scores
│   ├── plots/                  # Confusion matrices, accuracy curves, and loss curves (9 PNGs)
│   └── downloads/              # Downloadable .keras checkpoints (bilstm.keras, lstm.keras, rnn.keras)
├── README.md
└── requirements.txt
```

---

## Local Setup & Running the Web Studio

### 1. Clone the Repository
```bash
git clone [https://github.com/asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment.git](https://github.com/asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment.git)
cd rnn-vs-bilstm-tweet-sentiment
```

### 2. Set Up the Python Environment (Optional for Re-Training)
```bash
python -m venv venv
```

Activate the virtual environment:
- **Windows (Command Prompt):** `venv\Scripts\activate`
- **Windows (Git Bash):** `source venv/Scripts/activate`
- **macOS / Linux:** `source venv/bin/activate`

Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Add the Dataset Locally
1. Download `Tweets.csv` from [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment).
2. Place it at `data/Tweets.csv`.

### 4. Launch the Interactive Web Studio Locally
Because the browser fetches `model.json`, `results.json`, and `parity.json` via HTTP, serve the `site/` directory over a local HTTP server rather than opening `index.html` directly via `file://`:

```bash
python -m http.server 8000 --directory site
```

Open [http://localhost:8000](http://localhost:8000) in your browser. Verify that the top badge displays **`3 MODELS LIVE • PARITY 5.65e-7`** before testing tweets.

---

## Dataset Attribution & License

- **Dataset:** Twitter US Airline Sentiment (CrowdFlower), licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **Embeddings:** Stanford NLP [GloVe Twitter 27B (200d)](https://nlp.stanford.edu/projects/glove/).

## Author

- **Asad Ali Sajjad** — [GitHub Profile](https://github.com/asad-ali-sajjad)