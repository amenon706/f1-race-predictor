# F1 Race Predictor

Regression models that predict where each driver will finish in a Formula 1 race, using only information available before lights out.

The main model is a linear regression on 10 pre-race predictors. It gets **77.5% of the top 10 right** (about 7.75 of 10 drivers per race), tested on 44 races from 2025 and 2026.

## Results

Each race is predicted by a model trained only on earlier races (walk-forward testing), covering 2025 through São Paulo 2026.

| Model | Top-10 accuracy | MAE (places) | RMSE |
|---|---|---|---|
| Baseline: finish = grid position | 77.0% | 2.96 | 4.28 |
| v2 gradient boosting | 77.3% | 2.33 | 3.19 |
| **Model 1: linear, 10 predictors** | **77.5%** | **2.44** | **3.24** |
| Option B: logistic on top 10 | 77.3% | n/a | n/a |

What this shows:

- **Grid position does most of the work.** Dropping it costs 4.3 points of top-10 accuracy. No other predictor costs more than 0.5.
- **The gain over the grid is in position error, not in the top-10 list.** Top-10 accuracy is only half a point above simply using the starting order, but average error falls from 2.96 to 2.44 places.
- **Retirements limit accuracy.** Of the 99 wrong top-10 picks, 41 were drivers who did not finish.

## The 10 predictors

Grid position, qualifying gap to the fastest time, driver form (last 5 races), team form (last 5 races), positions gained (last 5 finishes), DNF rate (last 20 races), driver history at the circuit, circuit overtaking, wet/dry, and grid penalty.

## Run it

```bash
pip install -r requirements.txt
bash get_data.sh

python top10_dataset.py data/f1db data/weather.csv out/f1_top10_dataset.csv
python v4_features.py data/f1db out/v4_feats.pkl
python top10_models.py out/f1_top10_dataset.csv out/v4_feats.pkl out
```

`get_data.sh` downloads the latest race data, so results shift slightly as races are added. Gradient boosting results also vary a little between scikit-learn versions.

## Files

| File | What it does |
|---|---|
| `top10_dataset.py` | Builds the dataset: one row per driver per race, 2014 onward |
| `top10_models.py` | Trains and tests the main models |
| `top10_improve.py` | Drop-one tests, interactions, training windows, and why picks miss |
| `top10_predict.py` | Predicts an upcoming race from a grid CSV |
| `v1_model.py` | First version: grid, wet/dry and circuit overtaking |
| `v2_model.py` | Adds qualifying, penalties, and driver and team form |
| `v4_features.py`, `v4_backtest.py` | Tests 15 more driver variables, which did not help |
| `compare_all.py` | Runs all 11 model versions on the same races |

`top10_predict.py` needs the upcoming race to be in the dataset as placeholder rows, with `positionText` set to `TBD`.

## Limitations

- Crashes, safety cars and strategy can't be seen in pre-race data.
- Wet/dry labels come from Wikipedia through 2022 and were added by hand for 2023 to São Paulo 2026. Later races default to dry until added in `top10_dataset.py`.
- The wet flag uses the actual race weather as a stand-in for the forecast.

## Data

Race data from [f1db](https://github.com/f1db/f1db). Wet/dry labels from [F1-Wet-Race-Finder](https://github.com/RoverKnight/F1-Wet-Race-Finder). Neither is included in this repo.
