# Contributing Guide

Thanks for contributing to this project.

## Development Setup

1. Create a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run tests before opening a PR:

```bash
pytest -q
```

4. Install git hooks:

```bash
pre-commit install
pre-commit install --hook-type pre-push
```

## Code Style Rules

### Naming

- Use descriptive variable names that explain intent.
- Avoid short names like `x`, `y`, `df`, `tmp` unless they are truly local and obvious.
- Prefer domain names such as:
  - `engineered_jobs_df`
  - `salary_model_results`
  - `validation_features`

### Comments

- Keep comments short and practical.
- Explain *why* a block exists, not line-by-line *what* obvious code does.
- Write comments in a natural human style.
- Remove stale comments after refactors.

### Functions

- Keep functions focused on one concern.
- Extract repeated logic into helpers.
- Prefer explicit parameter names and clear return values.

### Robustness

- Write defensive code for schema changes and missing columns.
- Preserve fallback behavior (e.g., synthetic dataset support).
- Do not remove existing safety checks unless replaced with equivalent logic.

## Testing Expectations

- New behavior should include at least one test update/addition.
- Existing tests must pass:
  - preprocessing tests
  - modeling smoke tests

## Pre-commit Checks

- Before each commit, formatting/lint checks run automatically.
- Before each push, the test suite runs automatically.
- You can run all checks manually:

```bash
pre-commit run --all-files
```

## Pull Request Checklist

- [ ] Code follows naming and comment rules in this file.
- [ ] `pytest -q` passes locally.
- [ ] README is updated if behavior or setup changed.
- [ ] No unrelated files are modified.
