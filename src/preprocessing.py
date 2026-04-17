from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import parse_skill_list


REQUIRED_COLUMNS = [
    "job_title",
    "company",
    "location",
    "salary",
    "experience_level",
    "employment_type",
    "remote_status",
    "skills",
    "posting_date",
    "industry",
    "layoffs_or_hiring_signal",
]

SKILL_SYNONYM_MAP = {
    "python3": "python",
    "py": "python",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "pytorch lightning": "pytorch",
    "tf": "tensorflow",
    "powerbi": "power bi",
    "ms excel": "excel",
    "gcp": "google cloud",
    "aws cloud": "aws",
    "k8s": "kubernetes",
    "llm": "llms",
    "large language models": "llms",
}

JOB_TITLE_SYNONYM_MAP = {
    "sr.": "senior",
    "sr ": "senior ",
    "jr.": "entry",
    "junior": "entry",
    "ml engineer": "machine learning engineer",
    "ai/ml engineer": "ai engineer",
}


def normalize_skills_text(skills_value: str) -> str:
    items = parse_skill_list(skills_value)
    normalized = [SKILL_SYNONYM_MAP.get(skill, skill) for skill in items]
    return ", ".join(sorted(set(normalized)))


def normalize_job_title(title_value: str) -> str:
    title = str(title_value).strip().lower()
    for needle, replacement in JOB_TITLE_SYNONYM_MAP.items():
        title = title.replace(needle, replacement)
    title = " ".join(title.split())
    return title.title() if title else "Unknown"


def ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    for col in REQUIRED_COLUMNS:
        if col not in data.columns:
            data[col] = np.nan
    return data[REQUIRED_COLUMNS]


def clean_and_impute(df: pd.DataFrame) -> pd.DataFrame:
    data = ensure_schema(df)

    data["posting_date"] = pd.to_datetime(data["posting_date"], errors="coerce")
    data["salary"] = pd.to_numeric(data["salary"], errors="coerce")

    categorical_cols = [
        "job_title",
        "company",
        "location",
        "experience_level",
        "employment_type",
        "remote_status",
        "industry",
        "layoffs_or_hiring_signal",
    ]
    for col in categorical_cols:
        data[col] = data[col].fillna("Unknown").astype(str).str.strip()
        data[col] = data[col].replace({"": "Unknown"})

    data["skills"] = data["skills"].fillna("").astype(str)
    data["job_title"] = data["job_title"].apply(normalize_job_title)
    data["skills"] = data["skills"].apply(normalize_skills_text)

    # Fill salary in stages: role median first, then experience median, then global fallback.
    role_median = data.groupby("job_title")["salary"].transform("median")
    exp_median = data.groupby("experience_level")["salary"].transform("median")
    global_median = data["salary"].median()
    data["salary"] = data["salary"].fillna(role_median).fillna(exp_median).fillna(global_median)

    data["posting_date"] = data["posting_date"].fillna(data["posting_date"].median())
    return data


def deduplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    dedupe_key_cols = ["job_title", "company", "location", "posting_date", "salary"]
    before = len(data)
    data = data.sort_values("posting_date").drop_duplicates(subset=dedupe_key_cols, keep="last")
    data.attrs["dedupe_removed_rows"] = before - len(data)
    return data


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    skill_lists = data["skills"].apply(parse_skill_list)
    data["skills_clean"] = skill_lists.apply(lambda items: ", ".join(items))
    data["skill_count"] = skill_lists.apply(len)

    data["country"] = data["location"].str.split("-").str[0].str.strip()
    data["city"] = data["location"].str.split("-").str[-1].str.strip()

    data["posting_year"] = data["posting_date"].dt.year
    data["posting_month"] = data["posting_date"].dt.month
    data["posting_quarter"] = data["posting_date"].dt.quarter
    data["year_month"] = data["posting_date"].dt.to_period("M").astype(str)

    data["is_remote"] = (data["remote_status"].str.lower() == "remote").astype(int)

    title = data["job_title"].str.lower()
    data["job_family"] = np.select(
        [
            title.str.contains("analyst"),
            title.str.contains("scientist"),
            title.str.contains("engineer"),
            title.str.contains("mlops"),
            title.str.contains("research"),
        ],
        ["Analytics", "Data Science", "Engineering", "MLOps", "Research"],
        default="Other",
    )

    return data


def build_data_quality_report(df: pd.DataFrame) -> dict[str, object]:
    missing_pct = (df.isna().mean() * 100).round(2).to_dict()
    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "missing_pct_by_column": missing_pct,
        "duplicates_removed": int(df.attrs.get("dedupe_removed_rows", 0)),
        "unique_companies": int(df["company"].nunique()) if "company" in df.columns else 0,
        "unique_titles": int(df["job_title"].nunique()) if "job_title" in df.columns else 0,
    }
