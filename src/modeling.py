from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings
from itertools import product

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.exceptions import ConvergenceWarning

from .config import DEFAULT_RANDOM_STATE

try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import optuna

    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

try:
    from imblearn.ensemble import BalancedRandomForestClassifier
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False


FEATURE_COLUMNS = [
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

CATEGORICAL_FEATURES = [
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
]

NUMERIC_FEATURES = [
    "skill_count",
    "is_remote",
    "posting_month",
    "posting_quarter",
    "posting_year",
]


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )


def _extract_feature_importance(model: Pipeline, top_n: int = 20) -> list[dict[str, float]]:
    preprocessor: ColumnTransformer = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return []
    feature_names = preprocessor.get_feature_names_out()
    importances = estimator.feature_importances_
    top_idx = np.argsort(importances)[::-1][:top_n]
    return [
        {"feature": str(feature_names[idx]), "importance": float(importances[idx])}
        for idx in top_idx
    ]


def _regression_metrics(y_true: pd.Series, preds: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, preds))),
        "r2": float(r2_score(y_true, preds)),
    }


def _tune_xgb_params_with_optuna(
    training_features: pd.DataFrame,
    training_target: pd.Series,
    trials: int = 12,
) -> dict[str, float] | None:
    if not (HAS_XGBOOST and HAS_OPTUNA):
        return None

    sampled_features = training_features.sample(
        n=min(1200, len(training_features)),
        random_state=DEFAULT_RANDOM_STATE,
    )
    sampled_target = training_target.loc[sampled_features.index]
    tuning_cv = KFold(n_splits=3, shuffle=True, random_state=DEFAULT_RANDOM_STATE)

    def objective(trial: optuna.Trial) -> float:
        candidate = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=trial.suggest_int("n_estimators", 220, 520),
                        max_depth=trial.suggest_int("max_depth", 5, 10),
                        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                        subsample=trial.suggest_float("subsample", 0.7, 1.0),
                        colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 1.0),
                        reg_lambda=trial.suggest_float("reg_lambda", 0.5, 3.0),
                        random_state=DEFAULT_RANDOM_STATE,
                        n_jobs=-1,
                        objective="reg:squarederror",
                    ),
                ),
            ]
        )
        tuned_rmse = -cross_val_score(
            candidate,
            sampled_features,
            sampled_target,
            cv=tuning_cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        ).mean()
        return float(tuned_rmse)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return {**study.best_params}


def _build_regression_candidates(optuna_xgb_params: dict[str, float] | None = None) -> dict[str, Pipeline]:
    candidates: dict[str, Pipeline] = {
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=320,
                        max_depth=22,
                        min_samples_split=4,
                        random_state=DEFAULT_RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    }
    if HAS_XGBOOST:
        tuned = optuna_xgb_params or {}
        candidates["xgboost"] = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=int(tuned.get("n_estimators", 450)),
                        max_depth=int(tuned.get("max_depth", 8)),
                        learning_rate=float(tuned.get("learning_rate", 0.05)),
                        subsample=float(tuned.get("subsample", 0.85)),
                        colsample_bytree=float(tuned.get("colsample_bytree", 0.85)),
                        reg_lambda=float(tuned.get("reg_lambda", 1.0)),
                        random_state=DEFAULT_RANDOM_STATE,
                        n_jobs=-1,
                        objective="reg:squarederror",
                    ),
                ),
            ]
        )
    return candidates


def _predict_with_class_thresholds(
    proba: np.ndarray,
    classes: np.ndarray,
    thresholds: dict[str, float],
) -> np.ndarray:
    class_thresholds = np.array([thresholds.get(str(cls), 1.0) for cls in classes], dtype=float)
    adjusted_scores = proba / class_thresholds
    pred_idx = np.argmax(adjusted_scores, axis=1)
    return classes[pred_idx]


def _to_dense_if_sparse(matrix_values):
    if sparse.issparse(matrix_values):
        return matrix_values.toarray()
    return matrix_values


def _tune_class_thresholds(
    model: Pipeline,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> tuple[dict[str, float], float]:
    if not hasattr(model.named_steps["model"], "predict_proba"):
        return {}, f1_score(validation_target, model.predict(validation_features), average="weighted")

    classes = model.named_steps["model"].classes_
    predicted_probabilities = model.predict_proba(validation_features)
    class_labels = [str(cls) for cls in classes]

    # Search class-wise thresholds to avoid collapsing minority classes.
    candidate_values = [0.75, 0.9, 1.0, 1.1, 1.25]
    best_thresholds = {label: 1.0 for label in class_labels}
    best_score = f1_score(validation_target, model.predict(validation_features), average="weighted")

    for threshold_combo in product(candidate_values, repeat=len(class_labels)):
        class_threshold_map = {
            class_labels[i]: threshold_combo[i] for i in range(len(class_labels))
        }
        adjusted_predictions = _predict_with_class_thresholds(
            predicted_probabilities,
            classes,
            class_threshold_map,
        )
        weighted_f1 = f1_score(validation_target, adjusted_predictions, average="weighted")
        if weighted_f1 > best_score:
            best_score = weighted_f1
            best_thresholds = class_threshold_map
    return best_thresholds, float(best_score)


def train_salary_models(df: pd.DataFrame, models_dir: Path) -> dict[str, Any]:
    feature_frame = df[FEATURE_COLUMNS].copy()
    salary_target = df["salary"].astype(float)
    train_features, test_features, train_salary, test_salary = train_test_split(
        feature_frame,
        salary_target,
        test_size=0.2,
        random_state=DEFAULT_RANDOM_STATE,
    )

    baseline_regressor = DummyRegressor(strategy="mean")
    baseline_regressor.fit(train_features, train_salary)
    baseline_predictions = baseline_regressor.predict(test_features)
    baseline_metrics = {
        "mae": float(mean_absolute_error(test_salary, baseline_predictions)),
        "rmse": float(np.sqrt(mean_squared_error(test_salary, baseline_predictions))),
        "r2": float(r2_score(test_salary, baseline_predictions)),
    }

    regression_cv = KFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    optuna_xgb_params = _tune_xgb_params_with_optuna(train_features, train_salary)
    regression_candidates = _build_regression_candidates(optuna_xgb_params=optuna_xgb_params)
    candidate_metrics: dict[str, dict[str, float]] = {}
    best_model_name: str | None = None
    best_cv_rmse = float("inf")
    best_regression_pipeline: Pipeline | None = None

    for candidate_name, candidate_pipeline in regression_candidates.items():
        candidate_cv_rmse = -cross_val_score(
            candidate_pipeline,
            train_features,
            train_salary,
            cv=regression_cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        candidate_pipeline.fit(train_features, train_salary)
        candidate_predictions = candidate_pipeline.predict(test_features)
        regression_metrics = _regression_metrics(test_salary, candidate_predictions)
        regression_metrics["cv_rmse_mean"] = float(candidate_cv_rmse.mean())
        regression_metrics["cv_rmse_std"] = float(candidate_cv_rmse.std())
        candidate_metrics[candidate_name] = regression_metrics

        if regression_metrics["cv_rmse_mean"] < best_cv_rmse:
            best_cv_rmse = regression_metrics["cv_rmse_mean"]
            best_model_name = candidate_name
            best_regression_pipeline = candidate_pipeline

    assert best_regression_pipeline is not None and best_model_name is not None
    best_predictions = best_regression_pipeline.predict(test_features)
    selected_model_metrics = candidate_metrics[best_model_name]

    error_analysis = pd.DataFrame(
        {
            "actual_salary": test_salary.values,
            "predicted_salary": best_predictions,
            "residual": test_salary.values - best_predictions,
            "abs_error": np.abs(test_salary.values - best_predictions),
        }
    ).sort_values("abs_error", ascending=False)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_regression_pipeline, models_dir / "salary_model.joblib")
    error_analysis.to_csv(models_dir / "salary_error_analysis.csv", index=False)

    return {
        "baseline": baseline_metrics,
        "model": {
            "selected_model": best_model_name,
            **selected_model_metrics,
        },
        "optuna_xgboost_best_params": optuna_xgb_params or {},
        "candidate_models": candidate_metrics,
        "feature_importance": _extract_feature_importance(best_regression_pipeline),
        "holdout_predictions": error_analysis.head(50).to_dict(orient="records"),
    }


def train_experience_classifier(df: pd.DataFrame, models_dir: Path) -> dict[str, Any]:
    labeled_rows = df[df["experience_level"].ne("Unknown")].copy()
    feature_frame = labeled_rows[FEATURE_COLUMNS].copy()
    experience_target = labeled_rows["experience_level"].astype(str)
    train_features_full, test_features, train_target_full, test_target = train_test_split(
        feature_frame,
        experience_target,
        test_size=0.2,
        random_state=DEFAULT_RANDOM_STATE,
        stratify=experience_target,
    )
    train_features, validation_features, train_target, validation_target = train_test_split(
        train_features_full,
        train_target_full,
        test_size=0.2,
        random_state=DEFAULT_RANDOM_STATE,
        stratify=train_target_full,
    )

    baseline_classifier = DummyClassifier(strategy="most_frequent")
    baseline_classifier.fit(train_features_full, train_target_full)
    baseline_predictions = baseline_classifier.predict(test_features)
    baseline_metrics = {
        "accuracy": float(accuracy_score(test_target, baseline_predictions)),
        "f1_weighted": float(f1_score(test_target, baseline_predictions, average="weighted")),
    }

    clf_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    max_iter=2500,
                    solver="saga",
                    class_weight="balanced",
                    random_state=DEFAULT_RANDOM_STATE,
                ),
            ),
        ]
    )
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=24,
                    random_state=DEFAULT_RANDOM_STATE,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    classifier_candidates: dict[str, Any] = {
        "logistic_regression": clf_pipeline,
        "random_forest": rf_pipeline,
    }
    if HAS_XGBOOST:
        xgb_pipeline = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=350,
                        max_depth=8,
                        learning_rate=0.07,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        random_state=DEFAULT_RANDOM_STATE,
                        n_jobs=-1,
                        objective="multi:softprob",
                        eval_metric="mlogloss",
                    ),
                ),
            ]
        )
        classifier_candidates["xgboost"] = xgb_pipeline

    if HAS_IMBLEARN:
        ros_rf_pipeline = ImbPipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("sampler", RandomOverSampler(random_state=DEFAULT_RANDOM_STATE)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=350,
                        max_depth=24,
                        random_state=DEFAULT_RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        classifier_candidates["ros_random_forest"] = ros_rf_pipeline

        smote_brf_pipeline = ImbPipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("to_dense", FunctionTransformer(_to_dense_if_sparse, accept_sparse=True)),
                ("sampler", SMOTE(random_state=DEFAULT_RANDOM_STATE, k_neighbors=3)),
                (
                    "model",
                    BalancedRandomForestClassifier(
                        n_estimators=320,
                        max_depth=24,
                        random_state=DEFAULT_RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        classifier_candidates["smote_balanced_random_forest"] = smote_brf_pipeline

    validation_scores: dict[str, float] = {}
    candidate_cv_scores: dict[str, float] = {}
    fitted_candidate_models: dict[str, Pipeline] = {}
    selection_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    for candidate_name, candidate_model in classifier_candidates.items():
        try:
            if candidate_name == "logistic_regression":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=ConvergenceWarning)
                    candidate_model.fit(train_features, train_target)
            else:
                candidate_model.fit(train_features, train_target)
            fitted_candidate_models[candidate_name] = candidate_model
            validation_predictions = candidate_model.predict(validation_features)
            validation_scores[candidate_name] = float(
                f1_score(validation_target, validation_predictions, average="weighted")
            )
            if candidate_name == "logistic_regression":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=ConvergenceWarning)
                    cv_scores = cross_val_score(
                        candidate_model,
                        train_features_full,
                        train_target_full,
                        cv=selection_cv,
                        scoring="f1_weighted",
                        n_jobs=-1,
                    )
            else:
                cv_scores = cross_val_score(
                    candidate_model,
                    train_features_full,
                    train_target_full,
                    cv=selection_cv,
                    scoring="f1_weighted",
                    n_jobs=-1,
                )
            candidate_cv_scores[candidate_name] = float(cv_scores.mean())
        except Exception:
            # Some optional candidates may fail in certain environments; skip and continue.
            continue

    if not validation_scores:
        raise RuntimeError("No classification candidate could be trained successfully.")

    best_cv_score = max(candidate_cv_scores.values())
    close_candidate_names = [
        candidate_name
        for candidate_name, score in candidate_cv_scores.items()
        if score >= (best_cv_score - 0.005)
    ]
    preference_order = [
        "random_forest",
        "ros_random_forest",
        "smote_balanced_random_forest",
        "logistic_regression",
        "xgboost",
    ]
    best_model_name = close_candidate_names[0]
    for preferred in preference_order:
        if preferred in close_candidate_names:
            best_model_name = preferred
            break
    best_classifier_pipeline = fitted_candidate_models[best_model_name]

    tuned_thresholds, tuned_validation_f1 = _tune_class_thresholds(
        best_classifier_pipeline,
        validation_features,
        validation_target,
    )

    # Train once more on the full training split before final test scoring.
    if best_model_name == "logistic_regression":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            best_classifier_pipeline.fit(train_features_full, train_target_full)
    else:
        best_classifier_pipeline.fit(train_features_full, train_target_full)

    if tuned_thresholds and hasattr(best_classifier_pipeline.named_steps["model"], "predict_proba"):
        test_probabilities = best_classifier_pipeline.predict_proba(test_features)
        best_test_predictions = _predict_with_class_thresholds(
            test_probabilities,
            best_classifier_pipeline.named_steps["model"].classes_,
            tuned_thresholds,
        )
    else:
        best_test_predictions = best_classifier_pipeline.predict(test_features)

    final_eval_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    final_cv_scores = cross_val_score(
        best_classifier_pipeline,
        train_features_full,
        train_target_full,
        cv=final_eval_cv,
        scoring="f1_weighted",
        n_jobs=-1,
    )
    classification_metrics = classification_report(test_target, best_test_predictions, output_dict=True)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_classifier_pipeline, models_dir / "experience_model.joblib")
    pd.DataFrame(classification_report(test_target, best_test_predictions, output_dict=True)).transpose().to_csv(
        models_dir / "experience_classification_report.csv"
    )

    return {
        "baseline": baseline_metrics,
        "model": {
            "selected_model": best_model_name,
            "accuracy": float(accuracy_score(test_target, best_test_predictions)),
            "f1_weighted": float(f1_score(test_target, best_test_predictions, average="weighted")),
            "cv_f1_mean": float(final_cv_scores.mean()),
            "cv_f1_std": float(final_cv_scores.std()),
            "val_f1_before_threshold_tuning": float(validation_scores[best_model_name]),
            "val_f1_after_threshold_tuning": float(tuned_validation_f1),
        },
        "validation_candidate_scores": validation_scores,
        "cv_candidate_scores": candidate_cv_scores,
        "class_thresholds": tuned_thresholds,
        "classification_report": classification_metrics,
        "feature_importance": _extract_feature_importance(best_classifier_pipeline),
    }
