from __future__ import annotations

from pathlib import Path

from src.pipeline import run_training_pipeline


def main() -> None:
    report = run_training_pipeline()
    print("Pipeline complete.")
    print(f"Records analyzed: {report['kpis']['total_postings']}")
    print(f"Salary model RMSE: {report['salary_model']['model']['rmse']:.2f}")
    print(f"Experience model F1: {report['experience_model']['model']['f1_weighted']:.3f}")
    print("Artifacts generated in data/, models/, and outputs/.")


if __name__ == "__main__":
    main()
