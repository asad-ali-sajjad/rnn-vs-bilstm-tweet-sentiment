# Comparing SimpleRNN, LSTM, and Bidirectional LSTM for Airline Tweet Sentiment Analysis

![Course](https://img.shields.io/badge/Course-Deep%20Learning-0F766E)
![Class](https://img.shields.io/badge/Class-BSCS--7A%20%C2%B7%207th%20Semester-0B1F3A)
![Best model](https://img.shields.io/badge/BiLSTM%20test%20Macro--F1-0.7560-2DD4BF)
![Inference](https://img.shields.io/badge/Inference-in%20browser%2C%20no%20backend-38BDF8)

Comparative Deep Learning study evaluating **SimpleRNN**, **LSTM**, and **Bidirectional LSTM (BiLSTM)** for 3-class sentiment classification (`negative`, `neutral`, `positive`) on the **Twitter US Airline Sentiment** dataset, paired with a zero-backend browser studio that runs all three trained models live.

---

## Academic Information

| | |
| :--- | :--- |
| **Author / Student** | Asad Ali Sajjad |
| **Student ID** | SU92-BSCSM-F23-167 |
| **Class & Term** | BSCS-7A · 7th Semester |
| **Course & Instructor** | Deep Learning · Dr. Munir Ahmad |
| **Project type** | Deep Learning semester project |

---

## Project Deliverables

| Deliverable | Link |
| :--- | :--- |
| **Live web app** (in-browser inference studio) | Run locally (see [Launch the Web Studio](#launch-the-web-studio)); add the deployed URL here once published |
| **GitHub repository** | [asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment](https://github.com/asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment) |
| **Project report (PDF)** | [`site/docs/Asad_Ali_Sajjad_RNN_Sentiment_Report.pdf`](site/docs/Asad_Ali_Sajjad_RNN_Sentiment_Report.pdf) |
| **Presentation slides (PPTX)** | [`site/docs/Asad_Ali_Sajjad_RNN_Sentiment_Presentation.pptx`](site/docs/Asad_Ali_Sajjad_RNN_Sentiment_Presentation.pptx) |
| **Presentation slides (PDF)** | [`site/docs/Asad_Ali_Sajjad_RNN_Sentiment_Presentation.pdf`](site/docs/Asad_Ali_Sajjad_RNN_Sentiment_Presentation.pdf) |
| **Architecture guide (HTML)** | [`site/docs/rnn-bilstm-project-architecture-guide.html`](site/docs/rnn-bilstm-project-architecture-guide.html) |
| **Training notebook** | [`notebooks/rnn-vs-bilstm-tweet-sentiment.ipynb`](notebooks/rnn-vs-bilstm-tweet-sentiment.ipynb) · [Open in Colab](https://colab.research.google.com/github/asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment/blob/main/notebooks/rnn-vs-bilstm-tweet-sentiment.ipynb) |
| **Dataset** | [Twitter US Airline Sentiment (Kaggle)](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment), CrowdFlower, CC BY-NC-SA 4.0 |
| **YouTube presentation video** | _Coming soon (placeholder)_ |
| **LinkedIn project post** | _Coming soon (placeholder)_ |

---

## Key Highlights

- **Controlled comparison:** the three models differ only in the recurrent layer; preprocessing, embeddings, pooling head, split, seed and training schedule are identical.
- **Pretrained GloVe Twitter 200d embeddings:** 89.0% vocabulary coverage (`8,242 / 9,264` fitted-vocabulary words matched; the `15,000`-word cap is not binding) with a two-stage schedule: 10 epochs with frozen embeddings, then 8 epochs of low-learning-rate fine-tuning.
- **Dual-pooling head:** concatenates `GlobalAveragePooling1D` and `GlobalMaxPooling1D` over all recurrent timesteps (`MAX_LEN = 55`) to capture both overall tweet tone and the strongest local cue.
- **Imbalance-aware optimisation:** smoothed inverse-frequency class weights (`power = 0.75`), `AdamW` weight decay, and a custom `MacroF1Checkpoint` callback that keeps the weights with the best validation Macro-F1.
- **Zero-backend multi-model web studio (`site/`):** a pure-JavaScript engine (`infer.js`) decodes lossless Float32 Base64 weights (`model.json`) and runs **BiLSTM**, **LSTM** and **SimpleRNN** side by side in the browser, with verified numerical parity (`max diff: 5.65e-7`) against Python Keras. Your text never leaves your device.

---

## Held-Out Test Set Benchmarks

Evaluated on a stratified 70% / 15% / 15% split (`2,196` held-out test tweets, never used for training or checkpoint selection):

| Model | Test Macro-F1 (Primary) | Test Weighted-F1 | Test Accuracy | Negative F1 | Neutral F1 | Positive F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BiLSTM (Winner)** | **0.7560** | **0.8030** | **79.78%** | **0.8689** | **0.6445** | 0.7545 |
| **LSTM** | 0.7504 | 0.7952 | 78.78% | 0.8589 | 0.6361 | **0.7562** |
| **SimpleRNN** | 0.7277 | 0.7832 | 78.14% | 0.8598 | 0.6077 | 0.7157 |

Macro-F1 is the primary metric because Negative tweets make up 62.7% of the test set (1,377 Negative, 465 Neutral, 354 Positive).

<details>
<summary><strong>Per-class precision, recall and F1</strong></summary>

| Model | Class | Precision | Recall | F1 | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| BiLSTM | Negative | 0.9055 | 0.8351 | 0.8689 | 1,377 |
| BiLSTM | Neutral | 0.5903 | 0.7097 | 0.6445 | 465 |
| BiLSTM | Positive | 0.7411 | 0.7684 | 0.7545 | 354 |
| LSTM | Negative | 0.9126 | 0.8112 | 0.8589 | 1,377 |
| LSTM | Neutral | 0.5629 | 0.7312 | 0.6361 | 465 |
| LSTM | Positive | 0.7418 | 0.7712 | 0.7562 | 354 |
| SimpleRNN | Negative | 0.8811 | 0.8395 | 0.8598 | 1,377 |
| SimpleRNN | Neutral | 0.6178 | 0.5978 | 0.6077 | 465 |
| SimpleRNN | Positive | 0.6498 | 0.7966 | 0.7157 | 354 |

</details>

<details>
<summary><strong>BiLSTM confusion matrix (rows: true label, columns: prediction)</strong></summary>

| True \ Predicted | Negative | Neutral | Positive |
| :--- | :---: | :---: | :---: |
| **Negative** | 1,150 | 178 | 49 |
| **Neutral** | 89 | 330 | 46 |
| **Positive** | 31 | 51 | 272 |

The BiLSTM misclassifies 444 of 2,196 test tweets (20.2%). Of those, 364 (82.0%) involve the Neutral class, and the largest single group is Negative predicted as Neutral (178). Negative and Positive are rarely confused with each other (49 + 31 = 80 errors).

</details>

### Interpreting the results

- The BiLSTM leads on Macro-F1, Weighted-F1 and accuracy. Its margin over the SimpleRNN is clear (+0.0283 Macro-F1); its margin over the LSTM is small (+0.0056) and comes from **a single seed and a single split, without a significance test**.
- Neutral is the hardest class for every model (F1 0.61 to 0.64 against 0.86 to 0.87 for Negative).
- Fine-tuning the embeddings (stage 2) improved only the BiLSTM (validation Macro-F1 0.7560 to 0.7613); the LSTM and SimpleRNN kept their stage-1 checkpoints.
- Some high-confidence "errors" look like label noise (for example, "Thank you, you too!" is labelled Neutral and predicted Positive at 0.96 confidence).

---

## Model Architecture & Preprocessing Pipeline

### 1. Tweet Cleaning & Tokenization
Both Python training and JavaScript browser inference execute the same preprocessing rules:
- **Emoji semantics:** converts emojis into descriptive words (`emoji.demojize` in Python; a mapped dictionary in `infer.js`).
- **Social token normalisation:** replaces `@mentions` with `user` and URLs with `url` to align with GloVe Twitter vocabulary tokens.
- **CamelCase hashtag splitting:** splits compound hashtags before lowercasing (for example `#WorstFlightEver` becomes `worst flight ever`).
- **Contraction expansion:** `can't` to `cannot`, `won't` to `will not`, `n't` to ` not`, `'re` to ` are`, `'ve` to ` have`, `'ll` to ` will`, `'d` to ` would`, `'m` to ` am`, so negation cues match pretrained vectors.
- **Punctuation & OOV handling:** keeps `!` and `?` as standalone tokens, pads or truncates sequences to `55` tokens, and maps out-of-vocabulary words to `<unk>`.

Worked example:

```text
@United You can't be serious!! 3hr delay & lost bag #WorstFlightEver
  -> user you cannot be serious ! ! hr delay lost bag worst flight ever
```

### 2. Network Topology
```text
Input (55 token IDs)
  -> Embedding (9,265 x 200d GloVe Twitter: 9,264 vocabulary words + padding index)
  -> SpatialDropout1D (0.3)
  -> Recurrent Layer (96 units: SimpleRNN | LSTM | Bidirectional LSTM)
  -> Concatenate [GlobalAveragePooling1D, GlobalMaxPooling1D]
  -> Dropout (0.35)
  -> Dense (64 units, ReLU, L2=1e-4)
  -> Dropout (0.25)
  -> Dense (3 units, Softmax: negative, neutral, positive)
```

| Model | Pooled features | Parameters |
| :--- | :---: | :---: |
| SimpleRNN | 192 | 1,894,059 |
| LSTM | 192 | 1,979,595 |
| BiLSTM | 384 | 2,105,931 |

### 3. Two-Stage Training Protocol
18 epochs in total, batch size 64, seed 42, trained on Google Colab with TensorFlow / Keras.

| Stage | Epochs | Embeddings | Optimiser | Purpose |
| :--- | :---: | :--- | :--- | :--- |
| 1 · Warm-up | 1 to 10 | Frozen | AdamW, lr 1.5e-3, weight decay 1e-3 | Train gates and head against static GloVe vectors |
| 2 · Fine-tuning | 11 to 18 | Trainable | AdamW, lr 1.5e-4, weight decay 2e-3 | Adapt airline vocabulary at a 10x lower learning rate |

Both stages use `ReduceLROnPlateau` (factor 0.5, patience 2), smoothed class weights (`0.6226 / 1.4059 / 1.7228`) and the `MacroF1Checkpoint` callback.

---

## Web Studio

The `site/` folder is a standalone, backend-free website:

- **Live prediction:** BiLSTM, LSTM and SimpleRNN answer at once, with a consensus or "models disagree" indicator.
- **Word influence:** each word is removed in turn and the tweet is re-scored; the change in the predicted class probability is shown as colour (a leave-one-out approximation, not a full explainability method).
- **Evidence:** held-out benchmarks, per-class tables, interactive confusion matrices and training curves.
- **Project links page:** every deliverable with its full URL, search and filters, a submission checklist, and a link tester for the local files.
- **Parity check:** on load, the JavaScript output is compared with Python Keras reference probabilities (`parity.json`).

### Launch the Web Studio
Because the browser fetches `model.json` and `parity.json` via HTTP, serve the `site/` directory over a local HTTP server rather than opening `index.html` through `file://`:

```bash
python -m http.server 8000 --directory site
```

Open [http://localhost:8000](http://localhost:8000) and check that the top badge reads **`3 MODELS LIVE · PARITY 5.65e-7`** before testing tweets.

---

## Project Structure

```text
rnn-vs-bilstm-tweet-sentiment/
├── data/                       # Local dataset folder (Tweets.csv; excluded via .gitignore)
├── notebooks/                  # Training, evaluation, and export Jupyter/Colab notebook
├── reports/                    # Test metrics CSV, full JSON report, misclassified tweets, summary plots
├── training_artifacts/         # Saved .keras models, .weights.h5 checkpoints, vocab.json, config.json, histories
├── site/                       # Standalone browser studio (this is the folder to deploy)
│   ├── index.html              # Single-file UI: live demo, links page, benchmarks, charts
│   ├── infer.js                # Pure-JS SimpleRNN / LSTM / BiLSTM forward-pass engine
│   ├── model.json              # Lossless Float32 Base64 weights and vocabulary map
│   ├── parity.json             # Python reference probabilities for automated JS parity checks
│   ├── results.json            # Held-out test metrics and per-class scores
│   ├── plots/                  # Confusion matrices, accuracy curves, and loss curves (9 PNGs)
│   ├── downloads/              # Downloadable .keras checkpoints (bilstm.keras, lstm.keras, rnn.keras)
│   └── docs/                   # Project report (PDF), slides (PPTX + PDF), architecture guide (HTML)
├── README.md
├── STRUCTURE.md                # Auto-generated tree (run `tree-md` to update)
└── requirements.txt
```

---

## Reproducing the Results

```bash
git clone https://github.com/asad-ali-sajjad/rnn-vs-bilstm-tweet-sentiment.git
cd rnn-vs-bilstm-tweet-sentiment
python -m venv venv
```

Activate the virtual environment:
- **Windows (Command Prompt):** `venv\Scripts\activate`
- **Windows (Git Bash):** `source venv/Scripts/activate`
- **macOS / Linux:** `source venv/bin/activate`

```bash
pip install -r requirements.txt
```

Download `Tweets.csv` from [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment), place it at `data/Tweets.csv`, and run `notebooks/rnn-vs-bilstm-tweet-sentiment.ipynb` (GPU recommended, for example Google Colab).

---

## Limitations & Future Work

- One random seed and one data split; no confidence intervals or significance tests. A natural next step is several seeds or cross-validation, reported as mean ± standard deviation.
- The three architectures share one set of hyperparameters rather than being tuned individually.
- Single domain (US airline tweets from 2015) with crowd-sourced labels that contain some noise.
- Sarcasm and mixed-sentiment tweets are known weak spots and were not measured separately.
- Future work: a self-attention layer over the BiLSTM outputs for token-level interpretability, and a comparison with compact Transformers (DistilBERT, a Twitter-trained RoBERTa).

> Educational project. Not intended for production moderation or customer-facing decisions.

---

## Dataset Attribution & License

- **Dataset:** Twitter US Airline Sentiment (CrowdFlower), licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **Embeddings:** Stanford NLP [GloVe Twitter 27B (200d)](https://nlp.stanford.edu/projects/glove/).

## References

1. Pennington, J., Socher, R., Manning, C. (2014). GloVe: Global Vectors for Word Representation. EMNLP.
2. Hochreiter, S., Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation 9(8).
3. Schuster, M., Paliwal, K. (1997). Bidirectional recurrent neural networks. IEEE Transactions on Signal Processing 45(11).
4. Loshchilov, I., Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). ICLR.

## Author

**Asad Ali Sajjad** · SU92-BSCSM-F23-167 · BSCS-7A (7th Semester) · Deep Learning, Dr. Munir Ahmad · [GitHub Profile](https://github.com/asad-ali-sajjad)
