# Contributing & Code Review Guide

Thanks for contributing to **Cost-Aware Credit Card Fraud Detection**.

## Branching & Pull Requests

1. Create a focused branch from `main` (for example, `feat/...`, `fix/...`, or `docs/...`).
2. Keep commits small, descriptive, and scoped to one change.
3. Open a pull request against `main` using the repository PR template and request a review.

## Pre-PR Verification Checklist

Before opening or updating a pull request, run the audit check locally:

```bash
python verify.py
```

If you modify `dashboard.py` or `policy.py`, also launch the dashboard locally and confirm all controls and tables render cleanly:

```bash
python -m streamlit run dashboard.py --server.address localhost
```

> **Note:** Do not overwrite the reference CSVs under `outputs/` unless you are intentionally regenerating the full study and documenting the changes in the PR description.

## Code Review Guidelines

- Every PR should pass the **Verify Simulation Outputs** GitHub Actions workflow before merging.
- Reviewers check correctness of cost/policy equations, reproducibility of `outputs/` invariants, and dashboard usability.
- Address or discuss all review comments before merging into `main`.
