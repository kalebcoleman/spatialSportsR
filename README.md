# spatialSportsR

R package + Python analytics for NBA shot prediction.

## Setup

R package (dependencies are listed in `DESCRIPTION`; `renv.lock` pins the author's environment):

```r
renv::restore()        # optional: reproduce the pinned R library
devtools::load_all()
devtools::test()
```

Python analysis (Python 3 with the packages in `requirements.txt`; `gam_analysis.py` also needs `pygam`):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install pygam   # optional, only for analysis/gam_analysis.py
```

The SQLite database (`data/parsed/nba.sqlite`) is not committed. Build it with the R pipeline first (see [Data Updates](#data-updates) and the vignettes in `vignettes/`). The model scripts and the Streamlit app read it from that path, or from `SPATIALSPORTSR_DB_PATH` if set.

## Quick Start

```bash
# Python analysis
python analysis/expected_points_analysis.py  # Train xFG model
python analysis/gam_analysis.py              # Train GAM + PDPs
python analysis/advanced_analytics.py        # Residuals, SDI, Clusters
python analysis/player_performance_analysis.py  # Player summaries + shot charts
python analysis/shot_density.py              # League shot density
python analysis/salary_collector.py          # Fetch player salaries (Basketball-Reference)
python analysis/value_analysis.py            # Salary value + FG residual plots

# Streamlit App
streamlit run app/streamlit_app.py
```

## Features

### xFG Model (Logistic Regression)
- **True Out-of-Sample Evaluation**: Trained on 5-season rolling window (2020-21 to 2024-25), predicts on current season (2025-26) to eliminate data leakage.
- Metrics: Accuracy, AUC-ROC, Log Loss, and **Brier Score** (calibration).
- Saved to `analysis/data/model_metrics_xfg.csv`.
- Features: location, distance, shot type, zone, game clock.

### Advanced Analytics
1. **Residual Analysis** - Over/underperformance vs expectations (Green=Over, Red=Under).
2. **Shot Difficulty Index (SDI)** - Quantifies shot complexity based on 5-year historical difficulty.
3. **Player Archetypes** - role-aware GMM clustering (e.g., "Guard - Perimeter-Focused (High Usage)", "Big - Paint-Dominant").
4. **Value Analysis** - POE per $1M identifying underpaid stars and efficient role players.
5. **GAM PDPs** - Nonlinear effects visualizing the "zone of death" and shot angle impacts.

### Streamlit Dashboard
Interactive web app for exploring shot data and metrics.

- **Shot Map**: Filter by season, team, player. View shot charts with zones, accuracy, and detailed xFG metrics per shot.
- **SDI Explorer**: Interactive scatter plot of Shot Difficulty vs Actual Efficiency.
  - Highlights elite finishers (high efficiency, low difficulty) vs elite shot-makers (high efficiency, high difficulty).
  - Dynamic filtering by season and shot volume.
  - Seamless navigation to player shot charts.

### Visualizations
- **Shot Difficulty vs Actual Efficiency**: Y-axis = Actual FG%, Color = FG% Residual. Identifies elite shot-makers who convert difficult attempts.
- **Residual Heatmaps**: Spatial overperformance maps for individual players.
- **Archetype Scatter**: Clusters players by shot diet and difficulty.

## Key Findings (2025-26 Out-of-Sample)

Snapshot from the CSVs committed in `analysis/data/` (metrics dated 2026-02-10); the daily update job regenerates these, so numbers drift during the season.

- **Elite Shot Makers**: Shai Gilgeous-Alexander, Luke Kennard, Nikola Jokić.
- **Top Value**: Cam Spencer (+36 POE/$M), Collin Gillespie (+34 POE/$M).
- **Model Accuracy**: ~63% on unseen data.

## Data

- SQLite: `data/parsed/nba.sqlite` (built locally, gitignored)
- **Training Data**: ~1.06M shots (2020-21 to 2024-25)
- **Evaluation Data**: ~142K shots (2025-26 Regular Season)
- 467 player salaries (2024-25) from Basketball-Reference in `analysis/data/player_salaries_2024-25.csv`
- Model metrics: `analysis/data/model_metrics_xfg.csv` and `analysis/data/model_metrics_gam.csv`

## Data Updates

Manual run:

```bash
Rscript scripts/update_season.R --season=2026 --season-type=regular --backfill-days=3 --sources=espn,nba_stats
```

Install the daily launchd job (macOS, 4:00 AM local time). The plist uses absolute paths from the author's machine, so first edit `WorkingDirectory`, `ProgramArguments`, `StandardOutPath` and `StandardErrorPath` in `scripts/launchd/com.spatialSportsR.update.plist` to point at your clone, then run from the repo root:

```bash
launchctl bootstrap gui/$(id -u) "$PWD/scripts/launchd/com.spatialSportsR.update.plist"
```

Note: the launchd job runs `scripts/update_season.sh`, which executes the data update and then refreshes analysis figures. To skip analysis, set `SKIP_ANALYSIS=1` in your environment before running the script.

Normalize ESPN seasons to `YYYY-YY` (SQLite + RDS):

```bash
Rscript scripts/normalize_espn_seasons.R
```

Uninstall the launchd job:

```bash
launchctl bootout gui/$(id -u)/com.spatialSportsR.update
```

Logs:
- `logs/update_season.out`
- `logs/update_season.err`
- `logs/update_season_runs.csv`

## Structure

```
spatialSportsR/
├── R/                  # R package source
├── man/                # roxygen2 docs
├── tests/testthat/     # R unit tests
├── vignettes/          # R vignettes (quickstart, SQLite, spatial plots)
├── scripts/            # Data update / Postgres sync scripts + launchd plist
├── analysis/           # Python scripts (see analysis/README.md)
│   ├── expected_points_analysis.py
│   ├── gam_analysis.py
│   ├── advanced_analytics.py
│   ├── player_performance_analysis.py
│   ├── shot_density.py
│   ├── salary_collector.py
│   ├── value_analysis.py
│   ├── data/           # CSV outputs (metrics, player tables, salaries)
│   ├── figures/        # Generated plots
│   ├── docs/           # Methodology notes
│   └── reports/        # R Markdown report
├── app/                # Streamlit dashboard
└── data/parsed/        # SQLite database (generated, not committed)
```

## License

MIT, see [LICENSE.md](LICENSE.md).
