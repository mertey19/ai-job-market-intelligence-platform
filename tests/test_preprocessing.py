from __future__ import annotations

import pandas as pd

from src.preprocessing import clean_and_impute, deduplicate_rows


def test_clean_and_dedupe_behaviour() -> None:
    df = pd.DataFrame(
        [
            {
                "job_title": "Sr. Data Scientist",
                "company": "A",
                "location": "USA - New York",
                "salary": 120000,
                "experience_level": "Senior",
                "employment_type": "Full-time",
                "remote_status": "Remote",
                "skills": "Python3, sklearn, SQL",
                "posting_date": "2026-01-01",
                "industry": "Technology",
                "layoffs_or_hiring_signal": "Strong Hiring",
            },
            {
                "job_title": "Sr. Data Scientist",
                "company": "A",
                "location": "USA - New York",
                "salary": 120000,
                "experience_level": "Senior",
                "employment_type": "Full-time",
                "remote_status": "Remote",
                "skills": "python, scikit learn, sql",
                "posting_date": "2026-01-01",
                "industry": "Technology",
                "layoffs_or_hiring_signal": "Strong Hiring",
            },
        ]
    )

    cleaned = clean_and_impute(df)
    deduped = deduplicate_rows(cleaned)

    assert len(deduped) == 1
    assert deduped["job_title"].iloc[0] == "Senior Data Scientist"
    assert "scikit-learn" in deduped["skills"].iloc[0]
