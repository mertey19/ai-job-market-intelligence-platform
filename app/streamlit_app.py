from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# Keep local package imports working even when Streamlit is launched from a different folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.modeling import FEATURE_COLUMNS
from src.pipeline import run_training_pipeline
from src.utils import parse_skill_list


st.set_page_config(
    page_title="AI & DS Job Market Intelligence",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    processed_path = PROCESSED_DATA_DIR / "job_market_clean.csv"
    if not processed_path.exists():
        run_training_pipeline()
    return pd.read_csv(processed_path)


@st.cache_resource(show_spinner=False)
def load_models():
    salary_model = joblib.load(MODELS_DIR / "salary_model.joblib")
    experience_model = joblib.load(MODELS_DIR / "experience_model.joblib")
    return salary_model, experience_model


@st.cache_data(show_spinner=False)
def load_reports() -> tuple[dict, pd.DataFrame]:
    metrics_path = REPORTS_DIR / "model_metrics.json"
    error_path = MODELS_DIR / "salary_error_analysis.csv"
    metrics = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    error_df = pd.read_csv(error_path) if error_path.exists() else pd.DataFrame()
    return metrics, error_df


def kpi_card(title: str, value: str) -> None:
    st.markdown(
        f"""
        <div style="padding:14px;border:1px solid #e6e6e6;border-radius:12px;background:#fafafa;">
            <div style="font-size:0.9rem;color:#666;">{title}</div>
            <div style="font-size:1.6rem;font-weight:700;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Market Filters")
    role_options = sorted(df["job_title"].dropna().unique().tolist())
    location_options = sorted(df["location"].dropna().unique().tolist())
    exp_options = sorted(df["experience_level"].dropna().unique().tolist())
    remote_options = sorted(df["remote_status"].dropna().unique().tolist())

    selected_roles = st.sidebar.multiselect("Role", role_options, default=role_options[:5])
    selected_locations = st.sidebar.multiselect("Location", location_options)
    selected_experience_levels = st.sidebar.multiselect("Experience", exp_options)
    selected_remote_status = st.sidebar.multiselect("Remote Status", remote_options)
    skill_filter = st.sidebar.text_input("Skill contains", placeholder="python")

    filtered_jobs = df.copy()
    if selected_roles:
        filtered_jobs = filtered_jobs[filtered_jobs["job_title"].isin(selected_roles)]
    if selected_locations:
        filtered_jobs = filtered_jobs[filtered_jobs["location"].isin(selected_locations)]
    if selected_experience_levels:
        filtered_jobs = filtered_jobs[filtered_jobs["experience_level"].isin(selected_experience_levels)]
    if selected_remote_status:
        filtered_jobs = filtered_jobs[filtered_jobs["remote_status"].isin(selected_remote_status)]
    if skill_filter.strip():
        skill_query = skill_filter.strip().lower()
        filtered_jobs = filtered_jobs[
            filtered_jobs["skills_clean"].str.lower().str.contains(skill_query, na=False)
        ]
    return filtered_jobs


def _top_skills_chart(df: pd.DataFrame):
    skill_counter = Counter()
    df["skills_clean"].apply(parse_skill_list).apply(skill_counter.update)
    top_skills = pd.DataFrame(skill_counter.most_common(15), columns=["skill", "count"])
    return px.bar(
        top_skills.sort_values("count"),
        x="count",
        y="skill",
        orientation="h",
        title="Top Skills",
    )


def _build_prediction_row(
    job_title: str,
    company: str,
    location: str,
    employment_type: str,
    remote_status: str,
    skills_text: str,
    industry: str,
    signal: str,
    posting_year: int,
    posting_month: int,
) -> pd.DataFrame:
    skills_clean = ", ".join(parse_skill_list(skills_text))
    country = location.split("-")[0].strip() if "-" in location else location
    city = location.split("-")[-1].strip() if "-" in location else location
    lower_title = job_title.lower()
    if "analyst" in lower_title:
        family = "Analytics"
    elif "scientist" in lower_title:
        family = "Data Science"
    elif "engineer" in lower_title:
        family = "Engineering"
    elif "mlops" in lower_title:
        family = "MLOps"
    elif "research" in lower_title:
        family = "Research"
    else:
        family = "Other"

    row = {
        "job_title": job_title,
        "company": company,
        "location": location,
        "employment_type": employment_type,
        "remote_status": remote_status,
        "skills_clean": skills_clean,
        "industry": industry,
        "layoffs_or_hiring_signal": signal,
        "country": country,
        "city": city,
        "job_family": family,
        "skill_count": len(parse_skill_list(skills_text)),
        "is_remote": int(remote_status.lower() == "remote"),
        "posting_month": posting_month,
        "posting_quarter": ((posting_month - 1) // 3) + 1,
        "posting_year": posting_year,
    }
    return pd.DataFrame([row])[FEATURE_COLUMNS]


def _what_if_scenarios(
    base_payload: dict[str, object],
    df: pd.DataFrame,
    salary_model,
    dimension: str,
) -> pd.DataFrame:
    options_lookup = {
        "remote_status": sorted(df["remote_status"].dropna().unique().tolist()),
        "location": sorted(df["location"].dropna().unique().tolist()),
        "employment_type": sorted(df["employment_type"].dropna().unique().tolist()),
        "industry": sorted(df["industry"].dropna().unique().tolist()),
    }
    scenario_rows: list[dict[str, object]] = []
    for option in options_lookup[dimension]:
        scenario = {**base_payload, dimension: option}
        scenario_input = _build_prediction_row(
            job_title=str(scenario["job_title"]),
            company=str(scenario["company"]),
            location=str(scenario["location"]),
            employment_type=str(scenario["employment_type"]),
            remote_status=str(scenario["remote_status"]),
            skills_text=str(scenario["skills_text"]),
            industry=str(scenario["industry"]),
            signal=str(scenario["signal"]),
            posting_year=int(scenario["posting_year"]),
            posting_month=int(scenario["posting_month"]),
        )
        scenario_rows.append(
            {dimension: option, "predicted_salary": float(salary_model.predict(scenario_input)[0])}
        )
    return pd.DataFrame(scenario_rows).sort_values("predicted_salary", ascending=False)


def main() -> None:
    st.title("AI & Data Science Job Market Intelligence Platform")
    st.caption("2025-2026 trend analytics, salary benchmarking, and experience-level prediction.")

    df = load_dataset()
    salary_model, experience_model = load_models()
    metrics_report, error_df = load_reports()

    filtered_jobs = _apply_filters(df)
    if filtered_jobs.empty:
        st.warning("No rows match current filters. Adjust filters in the sidebar.")
        return

    postings_col, median_salary_col, avg_salary_col, remote_share_col = st.columns(4)
    with postings_col:
        kpi_card("Postings", f"{len(filtered_jobs):,}")
    with median_salary_col:
        kpi_card("Median Salary", f"${filtered_jobs['salary'].median():,.0f}")
    with avg_salary_col:
        kpi_card("Avg Salary", f"${filtered_jobs['salary'].mean():,.0f}")
    with remote_share_col:
        remote_share = 100 * (filtered_jobs["remote_status"].str.lower() == "remote").mean()
        kpi_card("Remote Share", f"{remote_share:.1f}%")

    salary_dist_col, exp_salary_col = st.columns(2)
    with salary_dist_col:
        fig_salary = px.histogram(filtered_jobs, x="salary", nbins=35, title="Salary Distribution")
        st.plotly_chart(fig_salary, width="stretch")
    with exp_salary_col:
        fig_exp = px.box(
            filtered_jobs,
            x="experience_level",
            y="salary",
            color="experience_level",
            title="Experience vs Salary",
        )
        st.plotly_chart(fig_exp, width="stretch")

    trend_col, skills_col = st.columns(2)
    with trend_col:
        monthly_trend = filtered_jobs.groupby("year_month").size().reset_index(name="postings")
        fig_trend = px.line(
            monthly_trend, x="year_month", y="postings", markers=True, title="Hiring Trend Over Time"
        )
        st.plotly_chart(fig_trend, width="stretch")
    with skills_col:
        fig_skills = _top_skills_chart(filtered_jobs)
        st.plotly_chart(fig_skills, width="stretch")

    st.subheader("Error Analysis")
    if not error_df.empty:
        residual_dist_col, top_error_col = st.columns(2)
        with residual_dist_col:
            fig_residual_dist = px.histogram(
                error_df,
                x="residual",
                nbins=35,
                title="Residual Distribution (Salary Model)",
            )
            st.plotly_chart(fig_residual_dist, width="stretch")
        with top_error_col:
            top_error_rows = error_df.nlargest(25, "abs_error")
            fig_top_abs_error = px.bar(
                top_error_rows,
                x="abs_error",
                y=top_error_rows.index.astype(str),
                orientation="h",
                title="Top Absolute Salary Errors",
            )
            st.plotly_chart(fig_top_abs_error, width="stretch")
    else:
        st.info("Error analysis artifacts not found yet. Run `python run_pipeline.py` first.")

    st.subheader("Model Explainability")
    shap_path = MODELS_DIR / "shap_summary.csv"
    if shap_path.exists():
        shap_df = pd.read_csv(shap_path).head(20)
        fig_shap = px.bar(
            shap_df.sort_values("mean_abs_shap"),
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title="Top Features Driving Salary Predictions",
        )
        st.plotly_chart(fig_shap, width="stretch")
    else:
        st.info("Explainability artifacts not found yet. Run `python run_pipeline.py` first.")

    st.subheader("Model Prediction Console")
    with st.form("prediction_form"):
        role_form_col, company_form_col, skill_form_col = st.columns(3)
        with role_form_col:
            job_title = st.selectbox("Job Title", sorted(df["job_title"].unique()))
            location = st.selectbox("Location", sorted(df["location"].unique()))
            remote_status = st.selectbox("Remote Status", sorted(df["remote_status"].unique()))
        with company_form_col:
            company = st.text_input("Company", value="YourCompany")
            employment_type = st.selectbox("Employment Type", sorted(df["employment_type"].unique()))
            industry = st.selectbox("Industry", sorted(df["industry"].unique()))
        with skill_form_col:
            skills_text = st.text_input("Skills (comma-separated)", value="Python, SQL, Machine Learning")
            signal = st.selectbox("Hiring Signal", sorted(df["layoffs_or_hiring_signal"].unique()))
            posting_year = int(st.number_input("Posting Year", min_value=2025, max_value=2030, value=2026))
            posting_month = int(st.number_input("Posting Month", min_value=1, max_value=12, value=6))

        submitted = st.form_submit_button("Predict")

    if submitted:
        base_payload = {
            "job_title": job_title,
            "company": company,
            "location": location,
            "employment_type": employment_type,
            "remote_status": remote_status,
            "skills_text": skills_text,
            "industry": industry,
            "signal": signal,
            "posting_year": posting_year,
            "posting_month": posting_month,
        }
        pred_row = _build_prediction_row(
            job_title=base_payload["job_title"],
            company=base_payload["company"],
            location=base_payload["location"],
            employment_type=base_payload["employment_type"],
            remote_status=base_payload["remote_status"],
            skills_text=base_payload["skills_text"],
            industry=base_payload["industry"],
            signal=base_payload["signal"],
            posting_year=base_payload["posting_year"],
            posting_month=base_payload["posting_month"],
        )
        pred_salary = float(salary_model.predict(pred_row)[0])
        pred_experience = str(experience_model.predict(pred_row)[0])

        salary_result_col, exp_result_col = st.columns(2)
        with salary_result_col:
            st.success(f"Predicted Salary: ${pred_salary:,.0f}")
        with exp_result_col:
            st.info(f"Predicted Experience Level: {pred_experience}")

        st.dataframe(pred_row, width="stretch")

        st.subheader("What-If Salary Simulator")
        what_if_dimension = st.selectbox(
            "Vary this factor",
            options=["remote_status", "location", "employment_type", "industry"],
            index=0,
        )
        scenario_df = _what_if_scenarios(
            base_payload=base_payload,
            df=df,
            salary_model=salary_model,
            dimension=what_if_dimension,
        )
        fig_what_if = px.bar(
            scenario_df,
            x="predicted_salary",
            y=what_if_dimension,
            orientation="h",
            title=f"What-If Impact by {what_if_dimension.replace('_', ' ').title()}",
        )
        st.plotly_chart(fig_what_if, width="stretch")
        st.dataframe(scenario_df, width="stretch")

    st.subheader("Export")
    filtered_csv = filtered_jobs.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Dataset (CSV)",
        data=filtered_csv,
        file_name="filtered_job_market_data.csv",
        mime="text/csv",
    )
    if metrics_report:
        metrics_bytes = json.dumps(metrics_report, indent=2).encode("utf-8")
        st.download_button(
            label="Download Metrics Report (JSON)",
            data=metrics_bytes,
            file_name="model_metrics.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
