# SentinelAI – ML-Based Network Intrusion Detection System

SentinelAI is a full-stack cybersecurity web application that analyzes network traffic datasets and applies machine learning models to classify network connection records as **Normal** or **Potentially Malicious**.

## Project Objectives

- Build an end-to-end, modular intrusion detection system grounded in reproducible machine learning workflows on the **NSL-KDD** (`KDDTrain+`, `KDDTest+`) benchmark dataset.
- Maintain strict separation between training and testing datasets and prevent data leakage by fitting preprocessing pipelines exclusively on training data and bundling preprocessing and model artifacts together.
- Train, evaluate, and compare multiple classification algorithms (**Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost**) using real evaluation metrics and confusion matrices.
- Provide a secure FastAPI backend with JWT authentication, PostgreSQL persistence, dataset validation, traffic analysis, prediction history, security alerts, and CSV report exports.
- Deliver an interactive React + TypeScript dashboard for inspecting model performance, attack distributions, and network traffic analysis results.

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Machine Learning** | Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Joblib |
| **Backend** | Python, FastAPI, Pydantic, Uvicorn, JWT Authentication, Secure Password Hashing |
| **Frontend** | React, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React |
| **Database** | PostgreSQL |
| **Development** | Git, GitHub, VS Code / Antigravity, Docker (later phase) |

## Repository Structure

```text
SentinelAI/
├── frontend/               # React + TypeScript + Vite + Tailwind CSS web UI
├── backend/                # FastAPI application, schemas, auth, DB models, and API routes
├── ml/
│   ├── data/
│   │   ├── raw/            # Original NSL-KDD datasets (KDDTrain+, KDDTest+)
│   │   └── processed/      # Cleaned and split datasets prepared for training/evaluation
│   ├── notebooks/          # Exploratory data analysis (EDA) and experimentation notebooks
│   ├── models/             # Saved preprocessing + trained model artifacts (.joblib)
│   └── src/                # Modular ML preprocessing, training, evaluation, and inference scripts
├── docs/                   # Architecture, API, ML pipeline, and setup documentation
├── .env.example            # Template for environment variables (no secrets committed)
├── .gitignore              # Git ignore rules for secrets, environments, data, and artifacts
└── README.md               # Project overview, stack, structure, and development roadmap
```

## Application Modules (Planned)

1. **Authentication** (Login / Register with JWT and hashed passwords)
2. **Overview Dashboard** (Real traffic classification summaries and system metrics)
3. **Dataset Upload and Validation** (Schema checks and preprocessing validation)
4. **Network Traffic Analysis** (Batch/record inference using saved ML pipelines)
5. **ML Model Training and Comparison** (Logistic Regression, Decision Tree, Random Forest, XGBoost)
6. **Attack Distribution Analytics** (Breakdown of detected traffic categories)
7. **Prediction History** (Persisted analysis runs and record-level predictions)
8. **Security Alerts** (Flagged malicious traffic events)
9. **Model Performance and Confusion Matrix** (Accuracy, precision, recall, F1, ROC-AUC, confusion matrices)
10. **Reports and CSV Export** (Downloadable analysis and audit reports)

## Development Roadmap

- **Phase 1 – Project Initialization:** Establish modular repository structure, documentation, `.gitignore`, and `.env.example`.
- **Phase 2 – ML Pipeline & Model Evaluation:** Acquire NSL-KDD (`KDDTrain+`, `KDDTest+`), perform EDA, build leakage-free preprocessing + training pipelines for Logistic Regression, Decision Tree, Random Forest, and XGBoost, and persist unified artifacts.
- **Phase 3 – Backend & Database:** Set up PostgreSQL schema, FastAPI application, JWT authentication, dataset validation, inference integration, and REST endpoints.
- **Phase 4 – Frontend Application:** Scaffold React + TypeScript + Vite + Tailwind CSS UI and integrate all 10 application modules with live backend APIs.
- **Phase 5 – Verification & Containerization:** End-to-end testing, documentation finalization, and Docker containerization.

## Setup & Configuration

1. Copy `.env.example` to `.env` and populate local configuration values (database credentials, JWT secret key, API URLs).
2. Follow upcoming phase instructions in `docs/` as each component (`ml/`, `backend/`, `frontend/`) is initialized.
