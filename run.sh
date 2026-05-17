#!/bin/bash

echo "============================================"
echo "  Sentiment Analyzer — Starting Up"
echo "============================================"
echo ""

# Find python
PYTHON=""
for cmd in python3 python; do
    if command -v "$cmd" &>/dev/null; then
        PYTHON="$cmd"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "[ERROR] Python is not installed."
    echo "Install Python 3.8+ from https://python.org"
    exit 1
fi

echo "Using: $($PYTHON --version)"
echo ""

# Install dependencies
echo "[1/2] Installing dependencies..."
$PYTHON -m pip install flask pandas --quiet
if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to install dependencies."
    exit 1
fi

# Run
echo "[2/2] Starting server..."
echo ""
echo "  Open your browser at:  http://localhost:5000"
echo "  Press Ctrl+C to stop"
echo ""
$PYTHON app.py
