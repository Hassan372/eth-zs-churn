import copy

import numpy as np
import pandas as pd

# baselines (xgboost) has to be imported before torch, otherwise xgboost crashes on mac
from baselines import evaluate, make_train_set
from foundation import weekly_counts

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split


class ChurnLSTM(nn.Module):
    # reads the weekly purchases of a customer, two outputs: churn logit and log of expected purchases
    # n_static > 0: hybrid model, the rfm features go through a small mlp and are added to the lstm output
    def __init__(self, hidden=32, n_static=0):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.n_static = n_static
        size = hidden
        if n_static > 0:
            self.mlp = nn.Sequential(nn.Linear(n_static, 32), nn.ReLU())
            size = hidden + 32
        self.churn_head = nn.Linear(size, 1)
        self.count_head = nn.Linear(size, 1)

    def forward(self, x, s=None):
        _, (h, _) = self.lstm(x)
        h = h[-1]
        if self.n_static > 0:
            h = torch.cat([h, self.mlp(s)], dim=1)
        return self.churn_head(h).squeeze(1), self.count_head(h).squeeze(1)


def get_series(cal, start, end, ids):
    # weekly purchases from the start of the calibration, log1p so big buyers are less extreme
    n_weeks = int(np.ceil((end - start).days / 7))
    counts, _ = weekly_counts(cal, start, start + pd.Timedelta(weeks=n_weeks), ids)
    return torch.tensor(np.log1p(counts.values), dtype=torch.float32).unsqueeze(-1)


def get_static(df):
    # rfm features for the hybrid model, divided by T when they are in weeks
    # (the train customers are observed for half of the calibration only, without this the count output explodes)
    T = df["T"].clip(lower=1)
    x = pd.DataFrame({
        "rate": df["rate"],
        "since_last": df["weeks_since_last"] / T,
        "monetary": np.log1p(df["monetary"]),
        "gap_mean": (df["gap_mean"] / T).fillna(-1),  # nan = only 1 purchase
        "gap_std": (df["gap_std"] / T).fillna(-1),
    })
    return torch.tensor(x.values, dtype=torch.float32)


def train_lstm(x, churn, n, seed=0, lr=0.01, epochs=100, patience=10, s=None):
    torch.manual_seed(seed)
    if s is None:
        s = torch.zeros(len(x), 0)  # no static features

    # 20% of the train customers for early stopping
    data = TensorDataset(x, churn, n, s)
    n_val = max(len(data) // 5, 1)
    train_data, val_data = random_split(data, [len(data) - n_val, n_val])
    train_loader = DataLoader(train_data, batch_size=256, shuffle=True)
    x_val, churn_val, count_val, s_val = val_data[:]

    model = ChurnLSTM(n_static=s.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    poisson = nn.PoissonNLLLoss(log_input=True)

    best_loss = np.inf
    wait = 0
    for epoch in range(epochs):
        model.train()
        for xb, churn_b, n_b, s_b in train_loader:
            optimizer.zero_grad()
            logit, log_n = model(xb, s_b)
            loss = bce(logit, churn_b) + poisson(log_n, n_b)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logit, log_n = model(x_val, s_val)
            val_loss = (bce(logit, churn_val) + poisson(log_n, count_val)).item()

        # early stopping: keep the best model on the validation set
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait == patience:
                break

    model.load_state_dict(best_state)
    return model


def lstm(df, cal, start, cal_end, weeks, seed=0, pred_cal=None, lr=0.01):
    # same train set as xgboost: series of the first half of the calibration, labels on the second half
    # pred_cal = transactions of the customers in df (in the experiments cal only has the train customers)
    if pred_cal is None:
        pred_cal = cal
    train, label_weeks = make_train_set(cal, start, cal_end)
    mid = start + (cal_end - start) / 2
    x_train = get_series(cal[cal["date"] < mid], start, mid, train.index)
    churn = torch.tensor(train["churn"].values, dtype=torch.float32)
    n = torch.tensor(train["n_holdout"].values, dtype=torch.float32)
    model = train_lstm(x_train, churn, n, seed, lr)

    # predict with the series of the full calibration
    model.eval()
    with torch.no_grad():
        logit, log_n = model(get_series(pred_cal, start, cal_end, df.index))
    churn_prob = torch.sigmoid(logit).numpy()
    n_pred = torch.exp(log_n).numpy() * weeks / label_weeks
    weekly = np.full(weeks, n_pred.sum() / weeks)
    return evaluate(df, churn_prob, n_pred), weekly


def hybrid(df, cal, start, cal_end, weeks, seeds=(0, 1, 2, 3, 4), use_static=True, pred_cal=None):
    # our own model: lstm on the weekly series + rfm features, average of 5 lstms (one per seed)
    # use_static=False -> just an ensemble of the normal lstm
    if pred_cal is None:
        pred_cal = cal
    train, label_weeks = make_train_set(cal, start, cal_end)
    mid = start + (cal_end - start) / 2
    x_train = get_series(cal[cal["date"] < mid], start, mid, train.index)
    x_pred = get_series(pred_cal, start, cal_end, df.index)
    # pad the train series with zeros at the start so they have the same length as the series we predict on
    pad = torch.zeros(len(x_train), x_pred.shape[1] - x_train.shape[1], 1)
    x_train = torch.cat([pad, x_train], dim=1)
    churn = torch.tensor(train["churn"].values, dtype=torch.float32)
    n = torch.tensor(train["n_holdout"].values, dtype=torch.float32)

    s_train, s_pred = None, None
    if use_static:
        s_train = get_static(train)
        mean, std = s_train.mean(0), s_train.std(0) + 1e-6
        s_train = (s_train - mean) / std
        s_pred = (get_static(df) - mean) / std

    probs, counts = [], []
    for seed in seeds:
        model = train_lstm(x_train, churn, n, seed, s=s_train)
        model.eval()
        with torch.no_grad():
            logit, log_n = model(x_pred, s_pred)
        probs.append(torch.sigmoid(logit).numpy())
        counts.append(torch.exp(log_n).numpy())
    churn_prob = np.mean(probs, axis=0)
    n_pred = np.mean(counts, axis=0) * weeks / label_weeks
    weekly = np.full(weeks, n_pred.sum() / weeks)
    return evaluate(df, churn_prob, n_pred), weekly
