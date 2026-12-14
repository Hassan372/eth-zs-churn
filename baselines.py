import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, ParetoNBDFitter
from sklearn.metrics import roc_auc_score, brier_score_loss, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier, XGBRegressor

from data_prep import make_features

FEATURES = ["rate", "weeks_since_last", "T", "monetary", "gap_mean", "gap_std"]


def evaluate(df, churn_prob, n_pred, churn_score=None):
    if churn_score is None:
        churn_score = churn_prob
    return {
        "AUC": roc_auc_score(df["churn"], churn_score),
        "Brier": brier_score_loss(df["churn"], churn_prob),
        "MAE": mean_absolute_error(df["n_holdout"], n_pred),
        "RMSE": root_mean_squared_error(df["n_holdout"], n_pred),
    }


def naive(df, weeks):
    # keep the calibration purchase rate, P(churn) from a poisson with that rate
    n_pred = df["rate"] * weeks
    churn_prob = np.exp(-n_pred)
    weekly = np.full(weeks, df["rate"].sum())
    return evaluate(df, churn_prob, n_pred, churn_score=df["weeks_since_last"]), weekly


def btyd(df, weeks, model, train_df=None):
    # fit on train_df if given (used in the experiments), otherwise on df itself
    if train_df is None:
        train_df = df
    model.fit(train_df["frequency"], train_df["recency"], train_df["T"])
    p_alive = model.conditional_probability_alive(df["frequency"], df["recency"], df["T"])
    n_pred = model.conditional_expected_number_of_purchases_up_to_time(weeks, df["frequency"], df["recency"], df["T"])

    # cumulative expected purchases after 0, 1, 2, ... weeks -> weekly sales
    cum = [model.conditional_expected_number_of_purchases_up_to_time(t, df["frequency"], df["recency"], df["T"]).sum()
           for t in range(weeks + 1)]
    return evaluate(df, 1 - p_alive, n_pred), np.diff(cum)


def bgnbd(df, weeks, train_df=None):
    return btyd(df, weeks, BetaGeoFitter(), train_df)


def pareto_nbd(df, weeks, train_df=None):
    return btyd(df, weeks, ParetoNBDFitter(), train_df)


def make_train_set(cal, start, cal_end):
    # split the calibration period again: features on the first half, labels on the second half
    mid = start + (cal_end - start) / 2
    train = make_features(cal[cal["date"] < mid], cal[cal["date"] >= mid], mid)
    label_weeks = (cal_end - mid).days / 7
    return train, label_weeks


def xgboost(df, cal, start, cal_end, weeks, verbose=True):
    train, label_weeks = make_train_set(cal, start, cal_end)

    grid = {"max_depth": [2, 3, 4], "n_estimators": [100, 300], "learning_rate": [0.05]}
    clf = GridSearchCV(XGBClassifier(random_state=0), grid, cv=5, scoring="roc_auc")
    clf.fit(train[FEATURES], train["churn"])
    reg = GridSearchCV(XGBRegressor(random_state=0), grid, cv=5, scoring="neg_mean_absolute_error")
    reg.fit(train[FEATURES], train["n_holdout"])
    if verbose:
        print("best params:", clf.best_params_, reg.best_params_)

    churn_prob = clf.predict_proba(df[FEATURES])[:, 1]
    # label window is shorter than the holdout, so we scale the counts
    n_pred = np.clip(reg.predict(df[FEATURES]), 0, None) * weeks / label_weeks
    weekly = np.full(weeks, n_pred.sum() / weeks)
    return evaluate(df, churn_prob, n_pred), weekly
