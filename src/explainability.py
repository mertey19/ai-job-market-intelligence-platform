from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

matplotlib.use("Agg")

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def generate_model_explainability(
    prepared_df: pd.DataFrame,
    salary_model_path: Path,
    models_dir: Path,
    figures_dir: Path,
    sample_size: int = 300,
) -> dict[str, Any]:
    salary_pipeline = joblib.load(salary_model_path)
    preprocessor = salary_pipeline.named_steps["preprocessor"]
    estimator = salary_pipeline.named_steps["model"]

    sampled_jobs_df = prepared_df.sample(n=min(sample_size, len(prepared_df)), random_state=42).copy()
    sampled_features = sampled_jobs_df[
        [
            "job_title",
            "company",
            "location",
            "employment_type",
            "remote_status",
            "skills_clean",
            "industry",
            "layoffs_or_hiring_signal",
            "country",
            "city",
            "job_family",
            "skill_count",
            "is_remote",
            "posting_month",
            "posting_quarter",
            "posting_year",
        ]
    ]
    transformed_features = preprocessor.transform(sampled_features)
    if sparse.issparse(transformed_features):
        transformed_features = transformed_features.toarray()
    transformed_features = np.asarray(transformed_features, dtype=float)
    feature_names = preprocessor.get_feature_names_out()

    explainability_summary = {
        "method": "feature_importance_fallback",
        "summary_csv": str(models_dir / "shap_summary.csv"),
        "summary_plot": str(figures_dir / "shap_summary.png"),
    }

    # Prefer SHAP when the dependency is installed and the model supports it.
    if HAS_SHAP and hasattr(estimator, "predict"):
        explainer = shap.TreeExplainer(estimator)
        raw_shap_values = explainer.shap_values(transformed_features)

        if isinstance(raw_shap_values, list):
            shap_array = np.array(raw_shap_values[0])
        else:
            shap_array = np.array(raw_shap_values)

        mean_abs_shap_values = np.abs(shap_array).mean(axis=0)
        summary_df = (
            pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap_values})
            .sort_values("mean_abs_shap", ascending=False)
            .head(25)
        )
        summary_df.to_csv(models_dir / "shap_summary.csv", index=False)

        summary_figure, summary_axis = plt.subplots(figsize=(10, 7))
        sorted_summary_df = summary_df.sort_values("mean_abs_shap")
        summary_axis.barh(
            sorted_summary_df["feature"],
            sorted_summary_df["mean_abs_shap"],
            color="#1f77b4",
        )
        summary_axis.set_title("SHAP Summary (Top Features)")
        summary_axis.set_xlabel("Mean |SHAP Value|")
        summary_figure.tight_layout()
        summary_figure.savefig(figures_dir / "shap_summary.png", dpi=150)
        plt.close(summary_figure)

        explainability_summary["method"] = "shap_tree_explainer"
        return explainability_summary

    # Fall back to model importances when SHAP is unavailable.
    if hasattr(estimator, "feature_importances_"):
        feature_importances = estimator.feature_importances_
        summary_df = (
            pd.DataFrame({"feature": feature_names, "mean_abs_shap": feature_importances})
            .sort_values("mean_abs_shap", ascending=False)
            .head(25)
        )
        summary_df.to_csv(models_dir / "shap_summary.csv", index=False)

        fallback_figure, fallback_axis = plt.subplots(figsize=(10, 7))
        sorted_summary_df = summary_df.sort_values("mean_abs_shap")
        fallback_axis.barh(
            sorted_summary_df["feature"],
            sorted_summary_df["mean_abs_shap"],
            color="#ff7f0e",
        )
        fallback_axis.set_title("Feature Importance Proxy (SHAP Fallback)")
        fallback_axis.set_xlabel("Importance Score")
        fallback_figure.tight_layout()
        fallback_figure.savefig(figures_dir / "shap_summary.png", dpi=150)
        plt.close(fallback_figure)

    return explainability_summary
