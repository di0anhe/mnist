# MNIST Sifferigenkänning

A Streamlit app that lets you draw a digit (0–9) and predicts it using a trained Extra Trees model.

## Requirements

- Python 3.11
- pip

## Installation

```bash
pip install scikit-learn==1.9.1 pandas==2.2.3 joblib streamlit streamlit-drawable-canvas pillow numpy
```

## How to Run

### 1. Train the model

This creates `model.joblib` locally (not included in the repo due to file size).

```bash
python train_model.py
```

### 2. Start the app

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser, draw a digit, and click **Prediktera**.

## Files

| File | Description |
|------|-------------|
| `train_model.py` | Trains an Extra Trees classifier on MNIST and saves `model.joblib` |
| `app.py` | Streamlit app for drawing and predicting digits |
| `mnist.ipynb` | Notebook comparing Logistic Regression, Random Forest, and Extra Trees |
