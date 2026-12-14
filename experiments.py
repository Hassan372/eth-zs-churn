import numpy as np
import pandas as pd

import baselines
import foundation
from data_prep import split_data, drop_big_spenders, make_features


def split_customers(ids, test_frac=0.3, seed=0):
    # fixed test customers for all experiments, the rest is the pool we can train on
    rng = np.random.default_rng(seed)
    test_ids = pd.Index(rng.choice(ids, size=int(len(ids) * test_frac), replace=False))
    return ids.difference(test_ids), test_ids


def run_zero_shot(d, test, pipe):
    # these models don't learn from other customers, only from the history of each test customer
    return {
        "1. Naive": baselines.naive(test, d["weeks"])[0],
        "5. Chronos": foundation.chronos_customers(pipe, test, d["cal"], d["start"], d["cal_end"], d["weeks"])[0],
    }


def run_trained(d, train_ids, test, seed=0):
    # models that learn from the train customers, evaluated on the test customers
    train = d["df"].loc[train_ids]
    cal_train = d["cal"][d["cal"]["customer_id"].isin(train_ids)]
    out = {}
    for model, f in [("2. BG/NBD", baselines.bgnbd), ("2. Pareto/NBD", baselines.pareto_nbd)]:
        try:
            out[model] = f(test, d["weeks"], train_df=train)[0]
        except Exception as e:  # the fit can fail with very few customers
            print(model, "failed:", e)
    out["3. XGBoost"] = baselines.xgboost(test, cal_train, d["start"], d["cal_end"], d["weeks"], verbose=False)[0]
    out["4. TabPFN"] = foundation.tabpfn(test, cal_train, d["start"], d["cal_end"], d["weeks"], seed=seed)[0]
    return out


def cohort_size_experiment(d, pool, test_ids, pipe, sizes, seeds):
    test = d["df"].loc[test_ids]
    rows = []
    for model, scores in run_zero_shot(d, test, pipe).items():
        rows.append({"model": model, "size": np.nan, "seed": np.nan, **scores})

    # sizes bigger than the pool are skipped, and we always add "all customers of the pool"
    sizes = [s for s in sizes if s < len(pool)] + [len(pool)]
    for size in sizes:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            train_ids = pd.Index(rng.choice(pool, size=size, replace=False))
            print("size", size, "seed", seed)
            for model, scores in run_trained(d, train_ids, test, seed).items():
                rows.append({"model": model, "size": size, "seed": seed, **scores})
            if size == len(pool):
                break  # with all customers the seed only changes the tabpfn context, one run is enough
    return pd.DataFrame(rows)


def history_experiment(daily, start, cohort_weeks, hold_weeks, history, test_ids, pipe, drop_big=False):
    rows = []
    for cal_weeks in history:
        print("history", cal_weeks, "weeks")
        cal, hold, cal_end = split_data(daily, start, cal_weeks, cohort_weeks, hold_weeks)
        if drop_big:
            cal, hold, _ = drop_big_spenders(cal, hold)
        df = make_features(cal, hold, cal_end)
        d = dict(df=df, cal=cal, hold=hold, start=pd.Timestamp(start), cal_end=cal_end, weeks=hold_weeks)

        test = df.loc[df.index.intersection(test_ids)]
        train_ids = df.index.difference(test_ids)
        models = {**run_zero_shot(d, test, pipe), **run_trained(d, train_ids, test)}
        for model, scores in models.items():
            rows.append({"model": model, "history": cal_weeks, **scores})
    return pd.DataFrame(rows)
