# ⚽ PitchIQ — Football Intelligence Platform

### Intelligence behind the game.

An end-to-end football match forecasting platform
powered by ensemble machine learning, advanced
feature engineering and automated cloud infrastructure.

[![Live Demo](https://img.shields.io/badge/Live_Demo-PitchIQ-00C896?style=for-the-badge)](https://pitchiq-v3.streamlit.app)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-3FCF8E?style=flat-square&logo=supabase&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Ensemble-orange?style=flat-square)

---

## 📌 Overview

PitchIQ is a football analytics and prediction platform
designed to forecast English Premier League matches
using historical match statistics and machine learning.

The platform integrates external football data sources,
automated feature reconstruction, ensemble inference,
persistent cloud storage and an interactive analytics
dashboard into a unified forecasting system.

Unlike a static prediction notebook, PitchIQ implements
a cloud-based pipeline for refreshing data, generating
predictions, tracking outcomes and publishing updated
forecasts.

## 📊 Project Highlights

| Component | Details |
|---|---|
| Historical dataset | 8,130 matches at launch |
| Engineered features | 96 |
| Numerical features | 95 |
| Categorical features | 1 |
| Model version | V3.0 Ensemble |
| Goal forecasting | Poisson-based model |
| Database | Supabase / PostgreSQL |
| Deployment | Streamlit Community Cloud |
| Automation | GitHub Actions |
| League | English Premier League |

## 📸 Application Showcase

### Overview Dashboard
![Overview](assets/overview.png)

### Match Analysis
![Match Analysis](assets/match-analysis.png)

### Model Performance
![Model Performance](assets/model-performance.png)

### Prediction History
![Prediction History](assets/prediction-history.png)

### System Status
![System Status](assets/system-status.png)

## ✨ Key Features

### Match Forecasting

- Home win, draw and away win probabilities
- Predicted scorelines
- Over/under 2.5 goal probabilities
- Both teams to score probabilities
- Draw-sensitive outcome predictions

### Football Analytics

- Historical match analysis
- Upcoming fixture forecasts
- League standings
- Prediction history
- Model performance tracking

### Automated Data Pipeline

- Football API integration
- Historical CSV data synchronization
- Automatic feature reconstruction
- Ensemble model inference
- Cloud-based prediction publication

### Cloud Infrastructure

- Persistent PostgreSQL storage through Supabase
- GitHub Actions refresh workflow
- Administrator authentication
- Transactional database updates
- Dry-run validation and rollback protection
- Stale-data protection
- Last successful snapshot preservation

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[GitHub Actions] --> B[Football Data Pipeline]
    C[Football API] --> B
    D[Historical CSV Data] --> B
    E[(Supabase History)] --> B
    B --> F[Feature Engineering]
    F --> G[96 Engineered Features]
    G --> H[V3 Ensemble Inference]
    G --> I[Poisson Goal Model]
    H --> J[Match Predictions]
    I --> J
    J --> K[Transaction Validation]
    K --> L[(Supabase Cloud Database)]
    L --> M[Streamlit Dashboard]
    L --> N[Prediction History and Evaluation]
```

## 🧠 Machine Learning Pipeline

1. Collect and synchronize historical football data.
2. Process and validate match records.
3. Reconstruct features for upcoming fixtures.
4. Generate predictions using the V3 ensemble.
5. Estimate goal probabilities and likely scorelines.
6. Validate the prediction publication transaction.
7. Publish verified predictions to cloud storage.
8. Track prediction performance against actual results.

## 🛠️ Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost, CatBoost |
| Statistical modelling | SciPy, Poisson distribution |
| Visualization | Plotly |
| Frontend | Streamlit |
| Database | Supabase, PostgreSQL |
| Automation | GitHub Actions |
| Version control | Git, GitHub |

## 📂 Core Project Structure

```text
PitchIQ/
├── app.py
├── api.py
├── data_engine.py
├── feature_engine.py
├── inference.py
├── pipeline.py
├── workflow.py
├── snapshot_store.py
├── scheduled_refresh.py
├── cloud_adapter.py
├── cloud_atomic.py
├── cloud_history.py
├── cloud_reconcile.py
├── cloud_runtime.py
├── cloud_snapshot.py
├── cloud_store.py
├── cloud_transaction.py
├── cloud_workflow.py
├── cloud_writer.py
├── requirements.txt
├── .github/
│   └── workflows/
│       └── pitchiq-refresh.yml
└── README.md
```

## 🚀 Getting Started

Clone the repository:

```bash
git clone https://github.com/kishlayku0124/PitchIQ.git
cd PitchIQ
```

Install dependencies in a compatible Python environment:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

Cloud functionality requires your own appropriately
configured database, model artifacts and API credentials.

Never commit credentials or administrator passwords
to version control.

## 🔄 MLOps and Reliability

PitchIQ separates prediction generation from production
publication. Refresh operations undergo validation before
committing updates to the production database.

The refresh workflow supports:

- Automated pipeline execution
- Dry-run verification
- Authorized production publication
- Atomic transactions
- Database integrity verification
- Persistent prediction snapshots

Production publication has been successfully tested.

## 📈 Model Evaluation

PitchIQ tracks historical predictions and evaluates
them against actual match outcomes.

Football predictions are inherently probabilistic.
Reported accuracy depends on the evaluation period
and the number of completed, evaluated fixtures.

## 🌐 Live Application

Explore PitchIQ:

https://pitchiq-v3.streamlit.app

## 🔮 Future Improvements

- Additional football leagues
- Explainable AI and feature importance
- Player-level statistics
- Injury and lineup integration
- Probability calibration
- Model drift monitoring
- Automated model retraining

## 👨‍💻 Author

**Kishlay Kumar**

B.Tech Computer Science Engineering Student

Interested in Artificial Intelligence, Machine Learning,
Data Science and MLOps.

GitHub: https://github.com/kishlayku0124

## Disclaimer

PitchIQ is an educational machine learning and football
analytics project. Predictions are statistical estimates,
not guaranteed match outcomes.

---

Built with Python, machine learning and a passion for football.
