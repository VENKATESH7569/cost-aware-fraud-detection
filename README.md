# CIS 480 — Cost-Aware Credit Card Fraud Detection

[![Verify Simulation Outputs](https://github.com/bastolacodes/cost-aware-fraud-detection/actions/workflows/verify.yml/badge.svg)](https://github.com/bastolacodes/cost-aware-fraud-detection/actions/workflows/verify.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Start here.** The `outputs/` directory contains scores from 120,000 simulated test purchases over 40 days. The interactive dashboard uses these immediately. The full study generates its own inputs with seed `480`. No bank records, credentials, external datasets, or network services are required to run the study after installation.

## Dashboard Preview

![Fraud Review Simulation Dashboard](assets/dashboard-preview.png)

### Key Results (Base Assumptions: 5 reviews / 1,000 purchases, $5 review cost, $20 false-alert cost, 80% preventable loss)

| Policy | Reviews | Frauds Caught | False Alerts | Precision | Dollar Recall | Modeled Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| No reviews | 0 | 0 | 0 | — | 0.0% | 133,134.37 |
| Largest amount | 600 | 58 | 542 | 9.7% | 50.0% | 93,773.58 |
| Probability cutoff (0.50) | 187 | 118 | 69 | 63.1% | 56.5% | 75,311.81 |
| Highest probability | 600 | 203 | 397 | 33.8% | 73.0% | 66,282.21 |
| **Positive expected benefit** | **521** | **160** | **361** | **30.7%** | **79.5%** | **58,336.87** |

> Positive expected benefit saves **$7,945.34** over ranking by probability alone under the same daily review limit while using fewer reviews (521 vs. 600).

## Open the dashboard

From the project directory in Terminal, using Python 3.12+ on macOS or Linux, run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install pandas==2.2.3 numpy==2.3.5 streamlit==1.68.0
python -m streamlit run dashboard.py --server.address localhost
```

The app shows the saved test scores and all 40 days. The probability cutoff control defaults to `0.50`. Use `0.20075441518530146` to reproduce the expanded tuned comparison at base costs. Replacing the economics in the dashboard changes the benefit queue; it does not retune the cutoff on test data. Close the app with `Control+C`.

## Repeat the complete study

From the same directory with the virtual environment active, run:

```bash
python -m pip install -r requirements.txt
python study.py > repeat.log
python verify.py
```

On Apple Silicon, if XGBoost reports a missing `libomp` library, install the OpenMP runtime with Homebrew using `brew install libomp`. The original execution used Linux x86-64 and the CPU XGBoost distribution. The resource measurements in `study.py` use the Unix `resource` module. On macOS the peak memory value is bytes instead of Linux KiB. Runtime, tiny floating-point differences, tied ranks, and model results can vary by platform. The pinned environment was exercised on Linux only.

The study rewrites generated CSVs and creates `raw.parquet` and `features.parquet`. To retain the supplied copies, run from a duplicate directory. The original execution log stays in `outputs/run.log`. `Analysis.ipynb` is an optional reader for an existing Jupyter environment with the project dependencies installed; its final command is commented out to protect the reference outputs.

## Where the report numbers come from

- `study.py` generates 200 days of 3,000 purchases, builds nine SQL features, checks 500 sampled histories, fits the models, calibrates XGBoost, tunes cutoffs, and scores outcomes.
- `policy.py` contains the cutoff search, per-day queue logic, and cost equations. The original experiment charges the amount of missed fraud plus the fee for every false alert. The expanded experiment includes residual fraud, every review fee, and a separate legitimate-review cost.
- `outputs/models.csv` contains the model comparison for the original proposal, where each score uses its own uncapped cutoff. For Isolation Forest a larger score means more anomalous. AP means average precision. Brier scores for the amount and anomaly rules are undefined.
- `outputs/scenarios.csv` gives 252 combinations of assumptions, budget, and policy. The budget is reviews per 1,000. The label `fill_benefit` forces all slots to be used. The label `benefit` requires positive expected value. The `threshold` row uses the base-case uncapped validation cutoff for all sensitivity settings.
- `outputs/days.csv` stores paired daily costs and `outputs/importance.csv` stores mean absolute TreeSHAP contributions in raw log-odds units. `outputs/run.log` includes the unrounded cutoff values, calibration bands, fraud group counts, matched daily workload, temporal results, and paired bootstrap.
- `outputs/test_scores.csv` has generated transaction ID, simulated day, reference label `y`, dollar amount, and estimated probability `p`. Only the evaluation stage uses `y`. No card identity or transaction record comes from a person.
- `verify.py` checks saved scores, queue limits, and key reported results. The generator, dashboard, and analysis code were prepared with OpenAI ChatGPT and Codex.

The principal model uses a sigmoid fitted on an independent calibration period. Test-day economic comparisons are conditional on assumed intervention effects. A flag does not mean a charge was declined or that funds were actually recovered.

## Local verification notes (macOS / Apple Silicon)

- Verified against the supplied `outputs/` files using Python 3.13 (`numpy 2.2.6`, `pandas 2.3.1`, `streamlit 1.54.0`): `verify.py` passed all 252 scenarios and principal report totals, `dashboard.py` rendered cleanly with no runtime errors, and all active code cells in `Analysis.ipynb` executed without error.
- If `python3` in `PATH` resolves to a Python installation without packages (for example, Homebrew Python 3.14), create a dedicated virtual environment or invoke the Python interpreter that has the dependencies installed.
- Running `study.py` end-to-end requires the full dependency set in `requirements.txt` (`scipy`, `scikit-learn`, `duckdb`, and `xgboost`), plus `brew install libomp` on Apple Silicon if XGBoost reports a missing OpenMP runtime.

## License

This project is licensed under the [MIT License](LICENSE).
