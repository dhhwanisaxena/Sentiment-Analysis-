"""
app.py  —  Sentiment Analyzer Web Application
==============================================
Flask server that trains the model on startup
and serves a beautiful UI at http://localhost:5000
"""

import os
import sys
import json
import webbrowser
import threading
from flask import Flask, render_template, request, jsonify

# ── Ensure src/ is on path ──────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, 'src'))

from preprocess import load_dataset, preprocess_dataframe
from train_model import TFIDFVectorizer, NaiveBayesClassifier, train_test_split
from evaluate import accuracy_score, precision_recall_f1, confusion_matrix
from predict import SentimentPredictor

# ── Paths ────────────────────────────────────────────────────────
DATASET_PATH = os.path.join(BASE, 'dataset', 'reviews.csv')
MODEL_DIR    = os.path.join(BASE, 'outputs', 'model')

app = Flask(__name__)
predictor = None
model_stats = {}

# ── Bootstrap: train model on startup ───────────────────────────
def bootstrap():
    global predictor, model_stats

    print("\n" + "="*52)
    print("  Sentiment Analyzer — Starting Up")
    print("="*52)

    # Load & preprocess
    df = load_dataset(DATASET_PATH)
    df = preprocess_dataframe(df)

    # Vectorize
    vectorizer = TFIDFVectorizer(max_features=500)
    X_all  = vectorizer.fit_transform(df['processed_text'].tolist())
    labels = df['sentiment'].tolist()

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_all, labels, test_size=0.2)

    # Train
    clf = NaiveBayesClassifier(alpha=1.0)
    clf.fit(X_train, y_train)

    # Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    vectorizer.save(os.path.join(MODEL_DIR, 'vectorizer.json'))
    clf.save(os.path.join(MODEL_DIR, 'model.json'))

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    labels_list = sorted(set(labels))
    metrics = precision_recall_f1(y_test, y_pred, labels_list)
    matrix, _ = confusion_matrix(y_test, y_pred, labels_list)

    model_stats = {
        'accuracy': round(acc * 100, 1),
        'total_samples': len(df),
        'train_size': len(X_train),
        'test_size': len(X_test),
        'vocab_size': len(vectorizer.vocabulary_),
        'classes': labels_list,
        'distribution': df['sentiment'].value_counts().to_dict(),
        'metrics': {k: {m: round(v, 4) for m, v in vals.items()} 
                    for k, vals in metrics.items()},
        'confusion_matrix': {true: {pred: cnt for pred, cnt in row.items()} 
                             for true, row in matrix.items()}
    }

    # Load predictor
    predictor = SentimentPredictor(model_dir=MODEL_DIR)
    print(f"  Model ready — Accuracy: {acc*100:.1f}%")
    print("="*52)
    print(f"  Open your browser at: http://localhost:5000")
    print("="*52 + "\n")

# ── Routes ───────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', stats=model_stats)

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    result = predictor.predict(text)
    return jsonify({
        'label': result['label'],
        'confidence': round(result['confidence'] * 100, 1),
        'probabilities': {k: round(v * 100, 1) for k, v in result['probabilities'].items()},
        'processed': result['processed']
    })

@app.route('/api/stats')
def stats():
    return jsonify(model_stats)

@app.route('/api/batch', methods=['POST'])
def batch():
    data = request.get_json()
    texts = data.get('texts', [])
    if not texts:
        return jsonify({'error': 'No texts provided'}), 400

    results = []
    for text in texts[:20]:  # cap at 20
        r = predictor.predict(text)
        results.append({
            'text': text,
            'label': r['label'],
            'confidence': round(r['confidence'] * 100, 1),
            'probabilities': {k: round(v * 100, 1) for k, v in r['probabilities'].items()}
        })
    return jsonify({'results': results})

# ── Main ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    bootstrap()

    def open_browser():
        import time
        time.sleep(1.2)
        webbrowser.open('http://localhost:5000')

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host='0.0.0.0', port=5000, debug=False)
