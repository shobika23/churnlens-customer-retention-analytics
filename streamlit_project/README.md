# ChurnLens — Customer Retention Analytics

An end-to-end interactive machine learning web application built with Python, scikit-learn, Joblib, Plotly, and Streamlit.

Predicts telecom customer churn probability from non-identifying subscription parameters using a real L2-regularized Logistic Regression pipeline, displays class probabilities and local feature contribution charts, and handles missing model artifacts gracefully without exposing technical tracebacks.

## Project Structure

```text
├── app.py              # Streamlit web application (UI, caching, charts, session state)
├── model.py            # Feature schema, input validation, Joblib loader, inference helpers
├── train_model.py      # Reproducible dataset generator, training pipeline, CV evaluation
├── model.joblib        # Generated after running `python train_model.py`
├── requirements.txt    # Pinned Python dependencies for local and cloud deployment
├── .gitignore          # Python, virtualenv, OS, and secret exclusions
└── README.md           # Setup and Streamlit Community Cloud deployment guide
```

## Features

- Interactive input controls using sliders, selectboxes, and radio buttons
- Genuine scikit-learn `Pipeline` (`StandardScaler` + `OneHotEncoder` + `LogisticRegression`)
- Model serialized with `joblib` and cached across sessions via `@st.cache_resource`
- Exact feature column order preserved between training and prediction
- Probability metrics (`predict_proba`) and Plotly visualizations
- Input validation with friendly warning/error messages
- Graceful handling when `model.joblib` is missing
- One-click Reset button and recent session prediction log
- Educational-use disclaimer and zero personal data collection

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # macOS / Linux
   source .venv/bin/activate
   # Windows
   .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model and generate `model.joblib`**
   ```bash
   python train_model.py
   ```

5. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```

## Deploy to Streamlit Community Cloud

1. Push all project files (including the generated `model.joblib` from step 4) to a public GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) using your GitHub account.
3. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy!** — Streamlit Cloud installs `requirements.txt` and starts the live app automatically.

## Dataset & Educational Disclaimer

This project uses a deterministic synthetic telecom subscription benchmark (2,400 accounts, fixed seed `42`, zero personally identifiable information). It is intended strictly for educational demonstration and portfolio review, not real-world commercial or automated decision-making.
