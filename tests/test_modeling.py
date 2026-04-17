from __future__ import annotations

from pathlib import Path

from src.data_loader import create_synthetic_dataset
from src.modeling import train_experience_classifier, train_salary_models
from src.preprocessing import add_engineered_features, clean_and_impute, deduplicate_rows


def _prepare_df():
    raw = create_synthetic_dataset(n_rows=500, seed=7)
    cleaned = clean_and_impute(raw)
    deduped = deduplicate_rows(cleaned)
    return add_engineered_features(deduped)


def test_salary_training_returns_selected_model(tmp_path: Path) -> None:
    df = _prepare_df()
    result = train_salary_models(df, tmp_path)
    assert "selected_model" in result["model"]
    assert result["model"]["rmse"] > 0


def test_experience_training_returns_metrics(tmp_path: Path) -> None:
    df = _prepare_df()
    result = train_experience_classifier(df, tmp_path)
    assert result["model"]["f1_weighted"] >= 0
    assert "selected_model" in result["model"]
