# Zero-shot foundation models for customer churn prediction

ML4Science project (CS-433, EPFL) with the Chair of Technology Marketing, ETH Zurich, mentor: Patrick Bachmann.

Team: Hassan Baddour, Helena Jovic, Anas El Madhi

We compare pretrained foundation models used zero-shot (TabPFN, Chronos-Bolt) with models trained on the data of the firm (naive baseline, BG/NBD, Pareto/NBD, XGBoost, LSTM) for two tasks: predicting churn (no purchase in the holdout period) and the number of future purchases. Datasets: CDNOW and Online Retail II. We also look at how the ranking changes with fewer customers and a shorter purchase history.

## Files

- `project.ipynb`: main notebook, runs everything and contains all results and plots
- `data_prep.py`: download, cleaning, calibration / holdout split, features
- `baselines.py`: naive, BG/NBD, Pareto/NBD, XGBoost, metrics
- `foundation.py`: TabPFN and Chronos-Bolt (zero-shot)
- `lstm.py`: LSTM trained on the weekly purchase series, and our hybrid model (LSTM + RFM features, ensemble of 5 seeds)
- `experiments.py`: cohort size, history length and robustness experiments
- `results/`: saved results of the experiments (csv)

## How to run

Tested with Python 3.14 on a MacBook (Apple M5). No GPU needed, TabPFN uses the Mac GPU (MPS) automatically if there is one.

```
pip install -r requirements.txt
jupyter notebook project.ipynb
```

Run the notebook from this folder (it uses relative paths).

The raw data is included in `data/`. If the files are missing, the first cells download them again:

- CDNOW: copied from the `lifetimes` package
- Online Retail II: downloaded from UCI (https://archive.ics.uci.edu/dataset/502/online+retail+ii)

TabPFN needs a (free) license: the first time, it opens a browser to log in at Prior Labs and accept the license. The model weights of TabPFN and Chronos are downloaded automatically.

The experiments of sections 5, 6 and 7 take about 50 min in total, so the results are saved in `results/` and loaded if the csv files exist. Delete them to run the experiments again. All random seeds are fixed.

## Notebook sections

1. Data preparation: cleaning, one transaction per customer and day, calibration / holdout split, features
2. Exploratory data analysis
3. Baselines: naive, BG/NBD, Pareto/NBD, XGBoost
4. Foundation models (TabPFN, Chronos) and LSTM, main results table
5. Main experiment: number of training customers and length of the history
6. Robustness checks
7. Our own model: hybrid LSTM (and Chronos-Bolt base)
8. Conclusion

Running time on our MacBook: sections 1-4 about 10 min, sections 5-7 about 50 min if `results/` is empty.

## Notes

- On Mac, xgboost has to be imported before torch (done in `foundation.py`) and torch uses one thread, otherwise it crashes or freezes.
