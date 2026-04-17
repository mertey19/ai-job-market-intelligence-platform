from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CANONICAL_COLUMNS, RAW_DATA_DIR
from .utils import normalize_columns


def _build_salary(
    role: str,
    experience_level: str,
    location: str,
    remote_status: str,
    industry: str,
    random_generator: np.random.Generator,
) -> float:
    role_base_salary = {
        "Data Analyst": 65000,
        "Business Intelligence Analyst": 72000,
        "Data Scientist": 105000,
        "Machine Learning Engineer": 125000,
        "Data Engineer": 115000,
        "AI Engineer": 132000,
        "Research Scientist": 145000,
        "NLP Engineer": 128000,
        "Computer Vision Engineer": 130000,
        "MLOps Engineer": 138000,
        "Analytics Engineer": 108000,
        "Generative AI Engineer": 150000,
    }[role]
    experience_salary_bump = {
        "Entry": 0,
        "Mid": 18000,
        "Senior": 42000,
        "Lead": 65000,
    }[experience_level]
    location_salary_bump = {
        "USA - San Francisco": 32000,
        "USA - New York": 28000,
        "Germany - Berlin": 12000,
        "UK - London": 14000,
        "India - Bangalore": -18000,
        "Turkey - Istanbul": -20000,
        "Canada - Toronto": 10000,
        "Netherlands - Amsterdam": 13000,
        "Singapore - Singapore": 17000,
        "UAE - Dubai": 16000,
    }[location]
    remote_salary_bump = {"Remote": 7000, "Hybrid": 2500, "Onsite": 0}[remote_status]
    industry_salary_bump = {
        "Technology": 8000,
        "Finance": 10000,
        "Healthcare": 4000,
        "Retail": -1000,
        "Manufacturing": 2000,
        "Consulting": 5000,
        "Education": -5000,
    }[industry]
    salary_noise = random_generator.normal(0, 9000)
    return max(
        28000,
        role_base_salary
        + experience_salary_bump
        + location_salary_bump
        + remote_salary_bump
        + industry_salary_bump
        + salary_noise,
    )


def create_synthetic_dataset(n_rows: int = 2500, seed: int = 42) -> pd.DataFrame:
    random_generator = np.random.default_rng(seed)
    role_options = [
        "Data Analyst",
        "Business Intelligence Analyst",
        "Data Scientist",
        "Machine Learning Engineer",
        "Data Engineer",
        "AI Engineer",
        "Research Scientist",
        "NLP Engineer",
        "Computer Vision Engineer",
        "MLOps Engineer",
        "Analytics Engineer",
        "Generative AI Engineer",
    ]
    company_options = [
        "AstraLabs",
        "Nexora AI",
        "QuantBridge",
        "CloudPivot",
        "HealthPulse",
        "RetailNova",
        "InsightLoop",
        "Vertex Dynamics",
        "BlueOrbit",
        "SigmaForge",
    ]
    location_options = [
        "USA - San Francisco",
        "USA - New York",
        "Germany - Berlin",
        "UK - London",
        "India - Bangalore",
        "Turkey - Istanbul",
        "Canada - Toronto",
        "Netherlands - Amsterdam",
        "Singapore - Singapore",
        "UAE - Dubai",
    ]
    industry_options = [
        "Technology",
        "Finance",
        "Healthcare",
        "Retail",
        "Manufacturing",
        "Consulting",
        "Education",
    ]
    experience_options = ["Entry", "Mid", "Senior", "Lead"]
    employment_type_options = ["Full-time", "Contract", "Part-time", "Internship"]
    remote_status_options = ["Remote", "Hybrid", "Onsite"]
    hiring_signal_options = ["Strong Hiring", "Moderate Hiring", "Neutral", "Layoff Risk"]

    skill_bank = {
        "Data Analyst": ["SQL", "Excel", "Tableau", "Power BI", "Python", "Statistics"],
        "Business Intelligence Analyst": ["SQL", "Tableau", "Power BI", "Data Modeling", "Excel"],
        "Data Scientist": ["Python", "SQL", "Pandas", "Scikit-learn", "Statistics", "A/B Testing"],
        "Machine Learning Engineer": ["Python", "PyTorch", "TensorFlow", "MLflow", "Docker", "Kubernetes"],
        "Data Engineer": ["Python", "SQL", "Spark", "Airflow", "ETL", "Kafka"],
        "AI Engineer": ["Python", "LLMs", "LangChain", "Vector DB", "MLOps", "Prompt Engineering"],
        "Research Scientist": ["Python", "Deep Learning", "PyTorch", "Experiment Design", "NLP"],
        "NLP Engineer": ["Python", "Transformers", "NLP", "PyTorch", "LLMs"],
        "Computer Vision Engineer": ["Python", "OpenCV", "PyTorch", "Deep Learning", "MLOps"],
        "MLOps Engineer": ["Python", "Docker", "Kubernetes", "MLflow", "CI/CD", "Terraform"],
        "Analytics Engineer": ["SQL", "dbt", "Data Modeling", "Python", "Snowflake"],
        "Generative AI Engineer": ["Python", "LLMs", "RAG", "LangChain", "Vector DB", "Prompt Engineering"],
    }

    posting_date_options = pd.date_range("2025-01-01", "2026-12-31", freq="D")
    synthetic_records: list[dict[str, object]] = []
    for _ in range(n_rows):
        role = random_generator.choice(role_options)
        experience_level = random_generator.choice(experience_options, p=[0.22, 0.38, 0.28, 0.12])
        location = random_generator.choice(location_options)
        remote_status = random_generator.choice(remote_status_options, p=[0.46, 0.36, 0.18])
        industry = random_generator.choice(industry_options)
        employment_type = random_generator.choice(employment_type_options, p=[0.78, 0.13, 0.05, 0.04])
        selected_skills = random_generator.choice(
            skill_bank[role],
            size=random_generator.integers(3, 6),
            replace=False,
        )
        salary = _build_salary(
            role,
            experience_level,
            location,
            remote_status,
            industry,
            random_generator,
        )
        hiring_signal = random_generator.choice(hiring_signal_options, p=[0.38, 0.32, 0.2, 0.1])
        posting_date = random_generator.choice(posting_date_options)

        synthetic_records.append(
            {
                "job_title": role,
                "company": random_generator.choice(company_options),
                "location": location,
                "salary": round(float(salary), 2),
                "experience_level": experience_level,
                "employment_type": employment_type,
                "remote_status": remote_status,
                "skills": ", ".join(sorted(selected_skills)),
                "posting_date": pd.Timestamp(posting_date).strftime("%Y-%m-%d"),
                "industry": industry,
                "layoffs_or_hiring_signal": hiring_signal,
            }
        )

    synthetic_df = pd.DataFrame(synthetic_records)

    # Add a bit of missingness so preprocessing behaves like real-world data cleanup.
    missingness_by_column = {
        "salary": 0.05,
        "skills": 0.08,
        "industry": 0.04,
        "remote_status": 0.03,
    }
    for column_name, missing_fraction in missingness_by_column.items():
        missing_indices = synthetic_df.sample(frac=missing_fraction, random_state=seed).index
        synthetic_df.loc[missing_indices, column_name] = np.nan

    return synthetic_df


def _map_to_canonical_columns(source_df: pd.DataFrame) -> pd.DataFrame:
    mapped_df = source_df.copy()
    available_columns = {column.lower(): column for column in mapped_df.columns}
    rename_map: dict[str, str] = {}
    for canonical, aliases in CANONICAL_COLUMNS.items():
        for alias in aliases:
            if alias in available_columns:
                rename_map[available_columns[alias]] = canonical
                break
    mapped_df = mapped_df.rename(columns=rename_map)
    return mapped_df


def load_raw_jobs_data(raw_path: Path | None = None, create_if_missing: bool = True) -> pd.DataFrame:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if raw_path is None:
        raw_path = RAW_DATA_DIR / "job_market_2025_2026.csv"

    if raw_path.exists():
        raw_jobs_df = pd.read_csv(raw_path)
    elif create_if_missing:
        raw_jobs_df = create_synthetic_dataset()
        raw_jobs_df.to_csv(raw_path, index=False)
    else:
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    normalized_df = normalize_columns(raw_jobs_df)
    canonical_df = _map_to_canonical_columns(normalized_df)
    return canonical_df
