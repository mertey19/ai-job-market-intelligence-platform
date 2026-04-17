from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import mlflow

    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


def log_pipeline_run_to_mlflow(
    report: dict[str, Any],
    tracking_dir: Path,
    run_name: str = "job_market_pipeline_run",
) -> dict[str, Any]:
    if not HAS_MLFLOW:
        return {"enabled": False, "reason": "mlflow_not_installed"}

    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_dir.as_uri())
    mlflow.set_experiment("ai_ds_job_market_intelligence")

    kpis = report.get("kpis", {})
    salary_model = report.get("salary_model", {}).get("model", {})
    exp_model = report.get("experience_model", {}).get("model", {})

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "salary_selected_model": salary_model.get("selected_model", "unknown"),
                "experience_selected_model": exp_model.get("selected_model", "unknown"),
                "total_postings": kpis.get("total_postings", 0),
                "unique_roles": kpis.get("unique_roles", 0),
            }
        )
        mlflow.log_metrics(
            {
                "salary_rmse": float(salary_model.get("rmse", 0.0)),
                "salary_mae": float(salary_model.get("mae", 0.0)),
                "salary_r2": float(salary_model.get("r2", 0.0)),
                "experience_f1_weighted": float(exp_model.get("f1_weighted", 0.0)),
                "experience_accuracy": float(exp_model.get("accuracy", 0.0)),
            }
        )
        run_id = mlflow.active_run().info.run_id if mlflow.active_run() else "unknown"
    return {"enabled": True, "tracking_uri": tracking_dir.as_uri(), "run_id": run_id}
