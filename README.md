# MNIST Digit Recognizer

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

Open and run `mnist.ipynb` in Jupyter. The notebook:
- Loads the first 10 000 MNIST samples (demo) and splits them into 60% train / 20% val / 20% test
- Compares Logistic Regression, Random Forest, and Extra Trees on the validation set
- Retrains the best model (Extra Trees) on train + val combined
- Evaluates final accuracy on the held-out test set
- Retrains on the full dataset and saves the model and scaler to `model.joblib`

### 2. Start the app

```bash
streamlit run streamlit_app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser, draw a digit, and click **Prediktera**.

## Files

| File | Description |
|------|-------------|
| `mnist.ipynb` | Compares models, retrains best on full dataset, saves `model.joblib` |
| `streamlit_app.py` | Streamlit app for drawing and predicting digits |
