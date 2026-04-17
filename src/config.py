from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
APP_DIR = PROJECT_ROOT / "app"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

DEFAULT_RANDOM_STATE = 42

# Canonical schema used across the project.
CANONICAL_COLUMNS = {
    "job_title": [
        "job_title",
        "title",
        "position",
        "role",
    ],
    "company": [
        "company",
        "company_name",
        "employer",
    ],
    "location": [
        "location",
        "city",
        "country_city",
        "geo_location",
    ],
    "salary": [
        "salary",
        "salary_usd",
        "annual_salary",
        "compensation",
        "pay",
    ],
    "experience_level": [
        "experience_level",
        "seniority",
        "level",
        "exp_level",
    ],
    "employment_type": [
        "employment_type",
        "contract_type",
        "job_type",
    ],
    "remote_status": [
        "remote_status",
        "remote",
        "work_mode",
        "onsite_remote",
    ],
    "skills": [
        "skills",
        "key_skills",
        "tech_stack",
        "required_skills",
    ],
    "posting_date": [
        "posting_date",
        "date_posted",
        "published_at",
        "job_post_date",
    ],
    "industry": [
        "industry",
        "sector",
        "domain",
    ],
    "layoffs_or_hiring_signal": [
        "layoffs_or_hiring_signal",
        "hiring_signal",
        "market_signal",
        "company_signal",
    ],
}
