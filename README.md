## Secure Banking Fraud Detection System (Python, Scikit‑learn)

This project implements an **end‑to‑end, production‑style banking fraud detection system** suitable for showcasing in applications (e.g. JP Morgan internships).

The focus is on:
- **Advanced feature engineering** on transactional, behavioural, and device signals
- **Hybrid modeling**: supervised learning + anomaly detection
- **Risk scoring and alerting** with configurable thresholds
- **Modular, testable architecture** that can plug into a real banking pipeline

### Key Capabilities
- **Ingest transaction data** from CSV or a data warehouse export.
- **Engineer fraud‑relevant features** (velocity, frequency, geolocation distance, time‑of‑day, device/IP risk, merchant patterns).
- **Train multiple models**:
  - Gradient‑boosted trees (e.g. XGBoost)
  - Interpretable linear / logistic models
  - Anomaly detection (Isolation Forest, Local Outlier Factor)
- **Calibrate and combine model outputs** into a single **risk score between 0–100**.
- **Generate alerts** for:
  - High‑risk individual transactions
  - Accounts with suspicious behaviour over a time window
- **Explain model decisions** with feature importance and per‑transaction contributions (model‑agnostic).

### Tech Stack
- **Language**: Python
- **ML / Data**: `scikit-learn`, `imbalanced-learn`, `xgboost`, `pandas`, `numpy`
- **CLI / Tooling**: `rich`, `joblib`, `pyyaml`

### Project Layout
- `fraud_detection/`
  - `config.py` – configuration (paths, thresholds, model hyperparameters)
  - `data_schema.py` – schema and validation for transaction data
  - `features.py` – feature engineering pipeline
  - `models.py` – model definitions, training, persistence
  - `evaluation.py` – metrics, cross‑validation, drift checks
  - `pipeline.py` – high‑level training & scoring workflows
  - `cli.py` – command‑line interface to train models and score transactions
- `main.py` – convenience entrypoint for CLI

### How to Run
1. **Install dependencies**

```bash
pip install -r requirements.txt
```

2. **Prepare data**
- Place your historical transactions CSV (labelled) at `data/transactions_train.csv`.
- Place your unlabelled / live transactions CSV at `data/transactions_score.csv`.

3. **Train models**

```bash
python main.py train --config configs/default.yaml
```

4. **Score new transactions**

```bash
python main.py score --config configs/default.yaml --input data/transactions_score.csv --output outputs/scored_transactions.csv
```

### How to Pitch This Project (Resume / Interview)
- **Secure Banking Fraud Detection System – Python, Scikit‑learn**
  - Developed a **hybrid fraud detection engine** combining supervised models and anomaly detection to identify high‑risk banking transactions.
  - Engineered **behavioural and geospatial features** (velocity, device fingerprinting, merchant patterns, IP risk) from raw transaction logs.
  - Designed a **risk‑scoring framework (0–100)** with automated alerting for high‑risk transactions and accounts, supporting analyst workflows.
  - Implemented **model evaluation on highly imbalanced data** (AUC‑PR, recall@K, cost‑sensitive metrics) and robust cross‑validation.


