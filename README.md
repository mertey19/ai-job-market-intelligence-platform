# AI & Data Science Job Market Intelligence Platform

An end-to-end, portfolio-grade data science product that analyzes 2025-2026 AI and data science hiring trends, extracts business insights, predicts salaries and seniority levels, and delivers an interactive decision dashboard.

---

## Problem Statement

Hiring managers, candidates, and workforce planners need fast, data-driven visibility into:
- what roles are growing,
- which skills are most demanded,
- how compensation shifts by location/experience/work mode,
- and what profile is likely to map to higher salary bands.

This project transforms raw job postings into market intelligence and predictive analytics.

---

## Business Value

- **Compensation benchmarking:** Estimate fair salary ranges by role, location, and skill profile.
- **Talent strategy:** Identify high-demand roles/skills for hiring prioritization.
- **Career intelligence:** Help candidates understand market signals and expected seniority.
- **Risk awareness:** Integrate `layoffs_or_hiring_signal` for market context.

---

## Project Structure

```text
ai-data-science-job-market-intelligence-platform/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   └── README.md
├── outputs/
│   ├── figures/
│   └── reports/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── explainability.py
│   ├── modeling.py
│   ├── tracking.py
│   ├── pipeline.py
│   └── utils.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_modeling.py
├── CONTRIBUTING.md
├── .pre-commit-config.yaml
├── pyproject.toml
├── run_pipeline.py
├── requirements.txt
├── requirements-app.txt
├── Dockerfile
├── .dockerignore
├── runtime.txt
├── .streamlit/
│   └── config.toml
└── README.md
```

---

## Dataset Description

Expected schema (automatically mapped defensively when column names differ):

- `job_title`
- `company`
- `location`
- `salary`
- `experience_level`
- `employment_type`
- `remote_status`
- `skills`
- `posting_date`
- `industry`
- `layoffs_or_hiring_signal`

If no raw dataset is provided, the pipeline auto-generates a realistic synthetic fallback dataset in `data/raw/` so the full app remains runnable.

---

## Methodology

1. **Data Ingestion & Schema Mapping**
   - Auto-maps alias columns to canonical names.
   - Handles missing fields defensively.

2. **Preprocessing**
   - Missing value imputation (role/experience/global salary strategy).
   - Type coercion and date parsing.
   - Categorical normalization + job title normalization.
   - Skill synonym normalization (`python3 -> python`, `sklearn -> scikit-learn`, etc.).
   - Deduplication for repeated postings.
   - Data quality report generation.

3. **Feature Engineering**
   - Skill count and cleaned skill tokens.
   - Country/city extraction from location.
   - Time features (`posting_month`, `posting_quarter`, `posting_year`).
   - Job family grouping (Analytics, Engineering, Data Science, etc.).

4. **EDA & Storytelling**
   - Top demanded skills
   - Salary distributions
   - Role frequencies
   - Remote vs onsite salary comparison
   - Experience vs salary
   - Country-based salary benchmarks
   - Monthly hiring trend over time
   - Job family composition

5. **Machine Learning**
   - **Regression:** salary prediction
     - Baseline: `DummyRegressor`
     - Candidate models: `RandomForestRegressor`, `XGBoostRegressor`
     - Optuna-based hyperparameter search for XGBoost
     - Best model selected by CV RMSE
   - **Classification:** experience level prediction
     - Baseline: `DummyClassifier`
     - Candidate models: `LogisticRegression`, `RandomForestClassifier`, imbalance-aware variants
     - RandomOverSampler / SMOTE-based experiments with threshold tuning
     - Best model selected by robust CV + validation strategy
   - Proper train/test split and cross-validation
   - Feature importance and error analysis artifacts exported

6. **Interactive Product**
   - Streamlit dashboard with filters, KPI cards, trend visuals, model prediction console, what-if simulator, and exports.
   - Error analysis panel for residual diagnostics.
   - Explainability panel based on SHAP (with fallback importance proxy).

7. **MLOps & Reliability**
   - Optional MLflow run tracking in local artifact store.
   - Pytest test suite for preprocessing and training smoke tests.

---

## Results (Generated Artifacts)

After running the pipeline:
- Processed data: `data/processed/job_market_clean.csv`
- Trained models:
  - `models/salary_model.joblib`
  - `models/experience_model.joblib`
- Error analysis:
  - `models/salary_error_analysis.csv`
  - `models/experience_classification_report.csv`
- Figures in `outputs/figures/`
- Reports:
  - `outputs/reports/model_metrics.json`
  - `outputs/reports/business_summary.md`
  - `outputs/reports/data_quality_report.json`

---

## How To Run

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run full pipeline:

```bash
python run_pipeline.py
```

4. Launch dashboard:

```bash
streamlit run app/streamlit_app.py
```

5. Run tests:

```bash
pytest -q
```

6. Enable pre-commit hooks (recommended):

```bash
pre-commit install
pre-commit install --hook-type pre-push
pre-commit run --all-files
```

---

## Deployment

### Streamlit Community Cloud

1. Push this project to GitHub.
2. In Streamlit Community Cloud, create a new app.
3. Set:
   - **Main file path:** `app/streamlit_app.py`
   - **Python version:** from `runtime.txt` (`python-3.11`)
   - **Requirements file:** `requirements-app.txt`
4. Deploy.

If no dataset/model artifacts are present, the app can still run by triggering the built-in fallback pipeline.

### Docker (Local or Cloud VM)

Build image:

```bash
docker build -t job-market-intelligence:latest .
```

Run container:

```bash
docker run --rm -p 8501:8501 -e PORT=8501 job-market-intelligence:latest
```

Open:
- `http://localhost:8501`

### Optional Production Notes

- For persistent MLflow tracking in production, use a DB-backed tracking URI (e.g. SQLite/Postgres) instead of filesystem storage.
- For deterministic startup latency, pre-generate artifacts (`data/processed`, `models`, `outputs`) before deployment.

---

## Key Insights You Can Expect

- Seniority and role family are primary salary drivers.
- Remote-friendly roles often preserve premium compensation in AI-heavy roles.
- Skill breadth correlates with salary uplift.
- Market signals provide additional context for hiring risk/opportunity.

---

## Future Improvements

- Integrate real job APIs / scraping pipelines.
- Add NLP embeddings for richer skill and title similarity modeling.
- Experiment with gradient boosting models (XGBoost/LightGBM).
- Add model monitoring and drift alerts.
- Deploy dashboard to Streamlit Community Cloud or containerized infra.

---

## One-Week Implementation Status

- Day 1-2: data cleaning, skill normalization, dedupe -> completed
- Day 3: XGBoost benchmark + Optuna search -> completed
- Day 4: SHAP explainability + error analysis panel -> completed
- Day 5: what-if simulator + export buttons -> completed
- Day 6: tests + refactor + MLflow tracking -> completed
- Day 7: README upgrade + LinkedIn post + demo script -> completed

---

## CI/CD (GitHub Actions)

This repo includes an automated workflow at `.github/workflows/ci.yml`:

- Runs on push and pull requests
- Installs dependencies from `requirements.txt`
- Executes syntax validation (`compileall`)
- Runs unit/integration smoke tests (`pytest -q`)
- Includes an optional Docker build job on manual trigger (`workflow_dispatch`)

---

## Contribution Standards

For naming conventions, comment style, testing expectations, and PR checklist, see:
- `CONTRIBUTING.md`

---

## LinkedIn Share Guide

Use these assets:
- Dashboard screenshots from `http://localhost:8504`
- Your own short demo script (60-90 sec)

### Recommended posting flow

1. Run and refresh artifacts:
   - `python run_pipeline.py`
2. Capture visuals:
   - Dashboard KPI overview
   - SHAP/feature importance panel
   - What-if simulator result
3. Write your post in your own voice and add:
   - GitHub repo link
   - 3 bullets: problem -> method -> impact
4. Publish with 4-6 focused hashtags:
   - `#DataScience #MachineLearning #MLOps #Python #AI #Analytics`

### High-performing LinkedIn format (simple)

- Hook (1 line): what problem you solved
- Build (2-4 bullets): pipeline, models, explainability, dashboard
- Results (1-2 bullets): RMSE/F1 + business value
- CTA (1 line): invite feedback/collaboration

### Portfolio tip

Pin the LinkedIn post on your profile and add the same project under "Featured" with:
- GitHub link
- 3 dashboard screenshots
- 1 short demo video

---

## LinkedIn-Friendly Summary

Built a production-style **AI & Data Science Job Market Intelligence Platform** that turns 2025-2026 job posting data into business insights and predictive analytics. Designed a complete pipeline for preprocessing, feature engineering, EDA storytelling, salary regression, and seniority classification, then shipped an interactive Streamlit dashboard with KPI cards, filters, and live prediction tools. This project demonstrates end-to-end capability across data science, ML engineering, and product-focused analytics delivery.
