# Freight rate prediction

Predicts `posted_rate` for 12,000 loads moving in November and December 2025, learning from 48,000 labeled loads from January to October.

Tested on three two-month periods it had not seen, the submitted model had a mean absolute percentage error of 1.35% on clean rates, and 3.73% once the 1.4% of rates that look corrupted are included. [report.pdf](report.pdf) covers the data split, the validation results, the December chart and the limits.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-lock.txt

python train_predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`train_predict.py` takes a few seconds. It writes `validation_predictions.csv` and fills the `predicted_rate` column of `data/december_chart_inputs.csv`. `score.py` is the provided scorer, unchanged. It writes `scorer_results/candidate_december.png`.

`requirements-lock.txt` pins the exact versions behind the submitted numbers, tested on Python 3.12 and 3.13. On another Python version, install `requirements.txt` instead. It gives version ranges, tested on 3.11 and 3.14.

To reproduce the tables and figures in the report, and to run the tests:

```bash
python -m freight.backtest
python -m freight.robustness
python -m freight.explore
python -m pytest
```

Each of these takes under a minute. The CatBoost comparison is separate because nothing else needs that package. It also takes about a minute:

```bash
python -m pip install catboost==1.2.10
python -m freight.catboost_benchmark
```

## How it works

The logarithm of the rate per mile is modeled as a sum of effects, fitted by ridge regression:

- **The load:** equipment, and smooth curves for distance and weight
- **The place:** a smooth curve over coordinates, plus a small effect for each lane that shrinks towards zero when the lane has few loads
- **The date:** `market_index`, a trend, the market level, and a surge into each quarter end that differs by equipment

Three choices matter most:

- **Validation runs forward in time.** Every load to price comes after the last labeled day, so each test trains on earlier months and scores the next two. A random split gives the wrong ranking.
- **`quote_signal` is not used.** It tracks the rate per mile almost perfectly in nine of the ten labeled months, but its direction flips between months. In August that link disappears, and I found none in November or December either.
- **Location comes from coordinates, not city names.** Eight cities, touching 1,447 of the loads to price, never appear in the labeled data.

The model treats `market_index` as known on the day it is pricing, because the validation file includes it. Section 7 of the report shows the cost when it has to be forecast.

## Results

Mean absolute percentage error. Clean rates leave out the ones that look corrupted.

| Model | Random 5-fold | May-Jun | Jul-Aug | Sep-Oct | Mean of the 3 windows | Same, all rates |
|---|--:|--:|--:|--:|--:|--:|
| Median rate per mile lookup | 4.16 | 6.10 | 3.70 | 3.55 | 4.45 | 6.74 |
| Boosted trees with `quote_signal` | 1.06 | 2.01 | 3.60 | 1.92 | 2.51 | 4.83 |
| Boosted trees without it | 1.40 | 2.09 | 2.05 | 1.85 | 2.00 | 4.35 |
| CatBoost, also given cities and lanes | 1.31 | 1.94 | 1.56 | 1.78 | 1.76 | 4.11 |
| Rate model with boosted trees on top | 1.18 | 1.23 | 1.44 | 1.38 | 1.35 | 3.72 |
| **Rate model (submitted)** | **1.19** | **1.24** | **1.45** | **1.38** | **1.35** | **3.73** |

About 1.4% of the labeled rates are two to six times too high or too low, with nothing in between. They are left out of training. In each test, a lookup table built only from that test's training loads decides which rates to set aside. If the scoring data has such rates too, they will dominate any averaged error.

## Where things are

| Path | What it does |
|---|---|
| `train_predict.py` | Trains on all labeled loads and writes both prediction files |
| `freight/data.py` | Loads and checks the files, and repairs weights and `market_index` |
| `freight/market.py` | Finds the dates where the market level shifts |
| `freight/features.py` | Builds the regression columns, one block per effect |
| `freight/model.py` | The rate model: drops corrupted rates, fits the effects, shrinks lane effects |
| `freight/settings.py` | The settings chosen by hand |
| `freight/baselines.py` | The models it was compared against |
| `freight/backtest.py` | Forward validation, model comparison and error breakdown |
| `freight/robustness.py` | Market shifts, new cities, an unknown `market_index`, and changed settings |
| `freight/explore.py` | Data checks and the report figures |
| `freight/catboost_benchmark.py` | The optional CatBoost comparison |
| `reports/` | `tables/`, `figures/`, and `report.html`, the source of `report.pdf` |
| `tests/` | Tests, including one that retrains the model and compares it with the submitted files |
| `docs/challenge_readme.md` | The original challenge instructions |
