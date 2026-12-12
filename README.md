# Home Credit Default Risk — Leak-Free Binary Classification (CS4048 Data Science, Fall 2026)

## Setup
```bash
pip install -r requirements.txt
```
## Dataset
Download `application_train.csv`, `application_test.csv` and `HomeCredit_columns_description.csv` **from Google Classroom (GCR)** into `data/`. Raw files are not committed (`data/` is in `.gitignore`). Expected shapes: train 307,511 x 122; test 48,744 x 121.

## Run
Open `notebooks/01_end_to_end_pipeline.ipynb` and run all cells (about 20 min on 2 CPU cores; set env `HC_SAMPLE=0.05` for a 1-minute dry run).

## Layout
`notebooks/` end-to-end notebook · `src/hc_pipeline.py` reusable `clean`, `engineer`, `Winsorizer`, `FrequencyEncoder`, `build_prep` · `reports/` leaderboard + submission · `slides/` viva slides

## Final leaderboard (held-out test, seed 42)
See `reports/leaderboard.csv` (CV ROC-AUC mean ± std, test ROC-AUC, P/R/F1 at 0.5 and tuned threshold, log-loss, Brier).
