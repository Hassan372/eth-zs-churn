import numpy as np
import pandas as pd

# baselines (xgboost) has to be imported before torch, otherwise xgboost crashes on mac
from baselines import FEATURES, evaluate, make_train_set

import torch
from chronos import BaseChronosPipeline
from tabpfn import TabPFNClassifier, TabPFNRegressor


def predict_batches(f, X, size=5000):
    # predict in batches, otherwise out of memory on mac with all the CDNOW customers
    return np.concatenate([f(X[i:i + size]) for i in range(0, len(X), size)])


def tabpfn(df, cal, start, cal_end, weeks, n_context=3000, seed=0, presets=None):
    # same train set as xgboost, tabpfn only uses it as context (no training)
    train, label_weeks = make_train_set(cal, start, cal_end)
    if len(train) > n_context:
        train = train.sample(n_context, random_state=seed)

    clf = TabPFNClassifier(random_state=seed)
    clf.fit(train[FEATURES], train["churn"])
    reg = TabPFNRegressor(random_state=seed, presets=presets)
    reg.fit(train[FEATURES], train["n_holdout"])

    churn_prob = predict_batches(clf.predict_proba, df[FEATURES])[:, 1]
    n_pred = np.clip(predict_batches(reg.predict, df[FEATURES]), 0, None) * weeks / label_weeks
    weekly = np.full(weeks, n_pred.sum() / weeks)
    return evaluate(df, churn_prob, n_pred), weekly


def load_chronos(size="small"):
    torch.set_num_threads(1)  # fix freeze on mac after xgboost
    return BaseChronosPipeline.from_pretrained(f"amazon/chronos-bolt-{size}", device_map="cpu")


def weekly_counts(cal, start, cal_end, ids):
    n_weeks = (cal_end - start).days // 7
    week = (cal["date"] - start).dt.days // 7
    counts = pd.crosstab(cal["customer_id"], week)
    counts = counts.reindex(columns=range(n_weeks), fill_value=0).loc[ids]
    first_week = week.groupby(cal["customer_id"]).min().loc[ids]
    return counts, first_week


def chronos_forecast(pipe, series, weeks):
    preds = []
    for i in range(0, len(series), 1024):
        q, _ = pipe.predict_quantiles(series[i:i + 1024], prediction_length=weeks)
        preds.append(q.mean(dim=-1))  # mean of quantiles, the median is almost always 0
    return torch.cat(preds).clamp(min=0).numpy()


def chronos_customers(pipe, df, cal, start, cal_end, weeks):
    counts, first_week = weekly_counts(cal, start, cal_end, df.index)
    # series of each customer starts at his first purchase
    series = [torch.tensor(row[f:], dtype=torch.float32) for row, f in zip(counts.values, first_week.values)]
    forecast = chronos_forecast(pipe, series, weeks)

    n_pred = forecast.sum(axis=1)
    churn_prob = np.exp(-n_pred)  # same as naive model
    return evaluate(df, churn_prob, n_pred, churn_score=-n_pred), forecast.sum(axis=0)


def chronos_aggregate(pipe, cal, start, cal_end, weeks):
    # total weekly transactions of the cohort
    n_weeks = (cal_end - start).days // 7
    week = (cal["date"] - start).dt.days // 7
    total = week.value_counts().reindex(range(n_weeks), fill_value=0).sort_index()
    forecast = chronos_forecast(pipe, [torch.tensor(total.values, dtype=torch.float32)], weeks)
    return forecast[0]
