# AI Predicted Student Marks

A simple machine learning demo that predicts a student's marks based on the number of hours studied. It ships with two front-ends: a [Streamlit](https://streamlit.io/) web app and a [FastAPI](https://fastapi.tiangolo.com/) REST API.

The model is a **Linear Regression** trained on synthetic data, with feature scaling via `StandardScaler`.

## Live demo

Deployed on Streamlit Community Cloud: **https://demo-ml-model.streamlit.app/**

## Project structure

| File | Purpose |
|------|---------|
| `Streamlit.py` | The Streamlit web app — takes hours studied as input and predicts marks. |
| `main.py` | A FastAPI REST API exposing a `/predict` endpoint for marks prediction. |
| `model.py` | Trains the Linear Regression model on synthetic data and saves `lr_model.pkl` + `scaler.pkl`. |
| `loadedmodels.py` | Standalone script to test loading the saved model and making a prediction. |
| `lr_model.pkl` | The trained Linear Regression model (required by the app). |
| `scaler.pkl` | The fitted `StandardScaler` (required by the app). |
| `requirements.txt` | Python dependencies for deployment. |

## Run locally

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) retrain the model
python model.py

# 4a. Launch the Streamlit web app
streamlit run Streamlit.py

# 4b. Or launch the FastAPI REST API
uvicorn main:app --reload
```

The Streamlit app opens at `http://localhost:8501`.

## REST API (FastAPI)

The `main.py` app serves the same model over HTTP:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Welcome message. |
| `POST` | `/predict` | Predicts marks from hours studied. |

Start the server with `uvicorn main:app --reload`, then send a request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Hours": 6}'
# -> {"predicted_Score": 60.1...}
```

Interactive docs are available at `http://localhost:8000/docs`.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (make sure `lr_model.pkl`, `scaler.pkl`, and `requirements.txt` are committed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and connect your repo.
3. Set the main file to `Streamlit.py` and deploy.

> **Note:** Streamlit Cloud installs dependencies only from `requirements.txt` — it does not use your local virtual environment. Any package your app imports must be listed there.

## How it works

1. `model.py` generates synthetic data (`Marks ≈ 10 × Hours + noise`), trains a Linear Regression model, and saves both the model and the scaler.
2. `Streamlit.py` loads the saved model and scaler, takes the hours studied as input, scales it, and displays the predicted marks.
3. `main.py` loads the same model and scaler and exposes prediction over a FastAPI `/predict` endpoint.
