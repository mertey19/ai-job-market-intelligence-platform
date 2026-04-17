from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .utils import parse_skill_list

matplotlib.use("Agg")


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_eda_outputs(analysis_df: pd.DataFrame, figures_dir: Path) -> dict[str, str]:
    sns.set_theme(style="whitegrid")
    figure_paths: dict[str, str] = {}

    # Salary distribution gives the first high-level compensation view.
    salary_distribution_fig, salary_distribution_axis = plt.subplots(figsize=(10, 5))
    sns.histplot(
        analysis_df["salary"],
        bins=40,
        kde=True,
        ax=salary_distribution_axis,
        color="#1f77b4",
    )
    salary_distribution_axis.set_title("Salary Distribution")
    salary_distribution_axis.set_xlabel("Annual Salary (USD)")
    salary_dist_path = figures_dir / "salary_distribution.png"
    _save_figure(salary_distribution_fig, salary_dist_path)
    figure_paths["salary_distribution"] = str(salary_dist_path)

    top_role_counts = analysis_df["job_title"].value_counts().head(12).sort_values()
    top_roles_fig, top_roles_axis = plt.subplots(figsize=(10, 6))
    top_role_counts.plot(kind="barh", ax=top_roles_axis, color="#2ca02c")
    top_roles_axis.set_title("Top Job Roles by Posting Volume")
    top_roles_axis.set_xlabel("Number of Postings")
    top_roles_path = figures_dir / "top_roles.png"
    _save_figure(top_roles_fig, top_roles_path)
    figure_paths["top_roles"] = str(top_roles_path)

    remote_comparison_fig, remote_comparison_axis = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=analysis_df,
        x="remote_status",
        y="salary",
        hue="remote_status",
        ax=remote_comparison_axis,
        palette="Set2",
        legend=False,
    )
    remote_comparison_axis.set_title("Salary by Remote Status")
    remote_comparison_axis.set_xlabel("Remote Status")
    remote_salary_path = figures_dir / "remote_vs_salary.png"
    _save_figure(remote_comparison_fig, remote_salary_path)
    figure_paths["remote_vs_salary"] = str(remote_salary_path)

    experience_order = ["Entry", "Mid", "Senior", "Lead", "Unknown"]
    experience_salary_fig, experience_salary_axis = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=analysis_df,
        x="experience_level",
        y="salary",
        order=experience_order,
        hue="experience_level",
        ax=experience_salary_axis,
        palette="Blues",
        legend=False,
    )
    experience_salary_axis.set_title("Experience Level vs Salary")
    experience_salary_axis.set_xlabel("Experience Level")
    exp_salary_path = figures_dir / "experience_vs_salary.png"
    _save_figure(experience_salary_fig, exp_salary_path)
    figure_paths["experience_vs_salary"] = str(exp_salary_path)

    country_average_salary = (
        analysis_df.groupby("country")["salary"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
    )
    country_comparison_fig, country_comparison_axis = plt.subplots(figsize=(9, 6))
    country_average_salary.plot(kind="barh", ax=country_comparison_axis, color="#ff7f0e")
    country_comparison_axis.set_title("Average Salary by Country")
    country_comparison_axis.set_xlabel("Average Salary (USD)")
    country_salary_path = figures_dir / "country_salary_comparison.png"
    _save_figure(country_comparison_fig, country_salary_path)
    figure_paths["country_salary_comparison"] = str(country_salary_path)

    monthly_posting_trend = analysis_df.groupby("year_month").size().reset_index(name="postings")
    trend_fig, trend_axis = plt.subplots(figsize=(11, 5))
    sns.lineplot(
        data=monthly_posting_trend,
        x="year_month",
        y="postings",
        marker="o",
        ax=trend_axis,
        color="#9467bd",
    )
    trend_axis.set_title("Monthly AI & Data Science Job Demand Trend")
    trend_axis.set_xlabel("Year-Month")
    trend_axis.set_ylabel("Posting Count")
    trend_axis.tick_params(axis="x", rotation=45)
    trends_path = figures_dir / "posting_trends_over_time.png"
    _save_figure(trend_fig, trends_path)
    figure_paths["posting_trends_over_time"] = str(trends_path)

    skill_counter = Counter()
    analysis_df["skills_clean"].apply(parse_skill_list).apply(skill_counter.update)
    top_skill_counts = pd.Series(dict(skill_counter.most_common(15)))
    top_skills_fig, top_skills_axis = plt.subplots(figsize=(10, 6))
    top_skill_counts.sort_values().plot(kind="barh", ax=top_skills_axis, color="#8c564b")
    top_skills_axis.set_title("Top In-Demand Skills")
    top_skills_axis.set_xlabel("Frequency")
    top_skills_path = figures_dir / "top_skills.png"
    _save_figure(top_skills_fig, top_skills_path)
    figure_paths["top_skills"] = str(top_skills_path)

    job_family_fig, job_family_axis = plt.subplots(figsize=(8, 5))
    job_family_counts = analysis_df["job_family"].value_counts()
    sns.barplot(
        x=job_family_counts.index,
        y=job_family_counts.values,
        hue=job_family_counts.index,
        ax=job_family_axis,
        palette="viridis",
        legend=False,
    )
    job_family_axis.set_title("Job Family Distribution")
    job_family_axis.set_xlabel("Job Family")
    job_family_axis.set_ylabel("Posting Count")
    job_family_axis.tick_params(axis="x", rotation=25)
    family_path = figures_dir / "job_family_distribution.png"
    _save_figure(job_family_fig, family_path)
    figure_paths["job_family_distribution"] = str(family_path)

    return figure_paths
