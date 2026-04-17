from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import (
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
)
from .data_loader import load_raw_jobs_data
from .eda import generate_eda_outputs
from .explainability import generate_model_explainability
from .modeling import train_experience_classifier, train_salary_models
from .preprocessing import add_engineered_features, build_data_quality_report, clean_and_impute, deduplicate_rows
from .tracking import log_pipeline_run_to_mlflow
from .utils import ensure_directories, safe_json_dump, set_global_random_seed


def _build_kpis(job_market_df: pd.DataFrame) -> dict[str, float]:
    return {
        "total_postings": int(len(job_market_df)),
        "unique_roles": int(job_market_df["job_title"].nunique()),
        "unique_companies": int(job_market_df["company"].nunique()),
        "median_salary": float(job_market_df["salary"].median()),
        "avg_salary": float(job_market_df["salary"].mean()),
        "remote_share_pct": float(
            100 * (job_market_df["remote_status"].str.lower() == "remote").mean()
        ),
    }


def run_training_pipeline(raw_path: Path | None = None) -> dict:
    ensure_directories(
        [
            RAW_DATA_DIR,
            PROCESSED_DATA_DIR,
            MODELS_DIR,
            FIGURES_DIR,
            REPORTS_DIR,
        ]
    )
    set_global_random_seed(42)

    raw_jobs_df = load_raw_jobs_data(raw_path=raw_path, create_if_missing=True)
    cleaned_jobs_df = clean_and_impute(raw_jobs_df)
    deduplicated_jobs_df = deduplicate_rows(cleaned_jobs_df)
    engineered_jobs_df = add_engineered_features(deduplicated_jobs_df)
    data_quality_report = build_data_quality_report(engineered_jobs_df)
    engineered_jobs_df.to_csv(PROCESSED_DATA_DIR / "job_market_clean.csv", index=False)
    safe_json_dump(data_quality_report, REPORTS_DIR / "data_quality_report.json")

    figure_paths = generate_eda_outputs(engineered_jobs_df, FIGURES_DIR)
    salary_model_results = train_salary_models(engineered_jobs_df, MODELS_DIR)
    experience_model_results = train_experience_classifier(engineered_jobs_df, MODELS_DIR)
    explainability_results = generate_model_explainability(
        engineered_jobs_df,
        salary_model_path=MODELS_DIR / "salary_model.joblib",
        models_dir=MODELS_DIR,
        figures_dir=FIGURES_DIR,
    )

    project_report = {
        "project": "AI & Data Science Job Market Intelligence Platform",
        "kpis": _build_kpis(engineered_jobs_df),
        "data_quality": data_quality_report,
        "figures": figure_paths,
        "salary_model": salary_model_results,
        "experience_model": experience_model_results,
        "explainability": explainability_results,
    }
    mlflow_tracking_status = log_pipeline_run_to_mlflow(project_report, REPORTS_DIR / "mlruns")
    project_report["mlflow"] = mlflow_tracking_status
    safe_json_dump(project_report, REPORTS_DIR / "model_metrics.json")
    _write_business_summary(project_report, REPORTS_DIR / "business_summary.md")
    return project_report


def _write_business_summary(project_report: dict, output_path: Path) -> None:
    kpi_summary = project_report["kpis"]
    salary_model_summary = project_report["salary_model"]["model"]
    experience_model_summary = project_report["experience_model"]["model"]
    summary_lines = [
        "# AI & Data Science Job Market Intelligence Report",
        "",
        "## Executive KPI Snapshot",
        f"- Total postings analyzed: {kpi_summary['total_postings']:,}",
        f"- Unique roles tracked: {kpi_summary['unique_roles']}",
        f"- Unique hiring companies: {kpi_summary['unique_companies']}",
        f"- Median salary: ${kpi_summary['median_salary']:,.0f}",
        f"- Average salary: ${kpi_summary['avg_salary']:,.0f}",
        f"- Remote share: {kpi_summary['remote_share_pct']:.1f}%",
        "",
        "## Model Performance",
        (
            f"- Salary model ({salary_model_summary['selected_model']}) RMSE: "
            f"${salary_model_summary['rmse']:,.0f}, MAE: ${salary_model_summary['mae']:,.0f}, "
            f"R2: {salary_model_summary['r2']:.3f}"
        ),
        (
            f"- Experience classifier ({experience_model_summary['selected_model']}) accuracy: "
            f"{experience_model_summary['accuracy']:.3f}, weighted F1: "
            f"{experience_model_summary['f1_weighted']:.3f}, val F1 (tuned): "
            f"{experience_model_summary['val_f1_after_threshold_tuning']:.3f}"
        ),
        "",
        "## Business Insights",
        "- Salary progression strongly correlates with seniority and geo-market maturity.",
        "- Remote-first roles keep competitive compensation, especially in AI engineering tracks.",
        "- Skill depth (multi-skill profiles) is linked to premium salary ranges.",
        "- Hiring signals can be turned into a market risk indicator for workforce planning.",
        "",
        "## Recommendation",
        (
            "Use this dashboard as a quarterly talent intelligence cockpit for compensation "
            "benchmarking, role planning, and strategic hiring prioritization."
        ),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(summary_lines), encoding="utf-8")
