# Sentiment Analyzer
### NLP-powered sentiment analysis web application

A complete, self-contained web app that analyzes the emotional tone of any text —
product reviews, chat messages, song lyrics, or any free-form writing — using a
Multinomial Naive Bayes classifier trained with TF-IDF features, built entirely from scratch.

---

## Quick Start (3 steps)

### Windows
```
Double-click  run.bat
```

### Mac / Linux
```bash
chmod +x run.sh
./run.sh
```

### Manual (any platform)
```bash
pip install flask pandas
python app.py
```
Then open **http://localhost:5000** in your browser.

---

## Features

| Feature | Description |
|---|---|
| **Analyze Text** | Paste any text and get instant sentiment classification |
| **4 Analysis Modes** | Tuned for reviews, chats, lyrics, or free-form text |
| **Batch Mode** | Analyze up to 20 texts at once, one per line |
| **Model Stats** | View accuracy, confusion matrix, and classification report |
| **History** | All your past analyses saved during the session |
| **Example Texts** | 3 pre-loaded examples per mode to try instantly |

---

## Project Structure

```
SentimentAnalyzer/
│
├── app.py                    ← Flask web server (run this)
├── requirements.txt          ← Python dependencies
├── run.bat                   ← Windows launcher (double-click)
├── run.sh                    ← Mac/Linux launcher
│
├── dataset/
│   └── reviews.csv           ← 40 labeled training samples
│
├── src/
│   ├── preprocess.py         ← Text cleaning pipeline
│   ├── train_model.py        ← TF-IDF vectorizer + Naive Bayes (from scratch)
│   ├── evaluate.py           ← Accuracy, Precision, Recall, F1, Confusion Matrix
│   └── predict.py            ← Inference engine
│
├── templates/
│   └── index.html            ← Main HTML UI (Jinja2 template)
│
├── static/
│   ├── css/style.css         ← Complete design system
│   └── js/main.js            ← All UI logic (tabs, fetch, rendering)
│
└── outputs/
    └── model/                ← Auto-generated on first run
        ├── vectorizer.json   ← TF-IDF vocabulary & weights
        └── model.json        ← Trained Naive Bayes parameters
```

---

## How It Works

```
Raw Text
   ↓
Preprocessing  →  lowercase, remove punctuation, remove stopwords, stem
   ↓
TF-IDF         →  convert words to numerical feature vectors
   ↓
Naive Bayes    →  classify as Positive / Negative / Neutral
   ↓
Result         →  label + confidence % + emotion signals + insight
```

### Preprocessing Steps
1. Lowercase all text
2. Remove punctuation and numbers
3. Remove common stopwords (a, the, is, etc.)
4. Tokenize into words
5. Apply rule-based stemming (running → run)

### TF-IDF Formula
```
TF(t, d)     = count of t in d / total words in d
IDF(t)       = log((N+1) / (df(t)+1)) + 1
TF-IDF(t, d) = TF × IDF
```

### Naive Bayes
```
P(Class | Doc) = P(Class) × ∏ P(word | Class)
```
Uses Laplace smoothing (α=1.0) and log-probabilities for numerical stability.

---

## API Endpoints

The app also exposes a REST API:

```
POST /api/analyze
Body: { "text": "your text here" }
Returns: { "label", "confidence", "probabilities", "processed" }

POST /api/batch
Body: { "texts": ["text1", "text2", ...] }
Returns: { "results": [ { "text", "label", "confidence" }, ... ] }

GET /api/stats
Returns: model accuracy, confusion matrix, classification report
```

---

## Requirements

- **Python 3.8+**
- **flask** (web server)
- **pandas** (data loading)

No scikit-learn, NLTK, or other ML libraries required — everything is implemented from scratch.

---

## Adding More Training Data

Edit `dataset/reviews.csv` and add rows in this format:

```csv
text,sentiment
"Your review text here",Positive
"Another review",Negative
"A neutral one",Neutral
```

Restart the app and it will retrain automatically.

---

## Customizing the Model

In `src/train_model.py`:
- `max_features=500` — vocabulary size (increase for larger datasets)
- `alpha=1.0` — Laplace smoothing (decrease for sharper predictions)
- `test_size=0.2` — 20% held-out for evaluation

---

*Built with Python · Flask · Naive Bayes · TF-IDF*
