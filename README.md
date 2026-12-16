# AI-Based Fraud Transaction Detection System

A complete Flask application for detecting fraudulent card transactions with a trained scikit-learn Random Forest model.

## Features

- Registration, login, logout and protected pages
- Random Forest prediction using the public credit card fraud dataset
- Dashboard totals and Chart.js trends
- Transaction analysis, result explanations and risk scores
- Fraud alerts, history search/filtering and CSV exports
- Reports and model evaluation metrics
- SQLite by default; optional MySQL configuration

## Setup

1. Create and activate a virtual environment:
   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Place the public Kaggle credit card fraud dataset at `creditcard.csv` in the project root. The expected columns are `Time`, `V1` through `V28`, `Amount`, and `Class`.

4. Train the model:
   ```powershell
   python train_model.py
   ```

5. Start the application:
   ```powershell
   python app.py
   ```

Open `http://127.0.0.1:5000`.

## Optional MySQL

Set `DATABASE_URL` to a SQLAlchemy MySQL URL, for example:

```powershell
$env:DATABASE_URL="mysql+pymysql://root:password@localhost/fraud_detection"
```

## Model Notes

The model uses all publicly available PCA features, time and log-transformed amount. The web form supplies the user's amount and transaction time; neutral median PCA values are used for fields that are not collected, avoiding invented customer-specific PCA values. The default fraud threshold is 0.30 and can be re-evaluated in `train_model.py`. Metrics are generated from held-out test data and shown on the About page.
