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
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.churn_head = nn.Linear(hidden, 1)
        self.count_head = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        h = h[-1]
        return self.churn_head(h).squeeze(1), self.count_head(h).squeeze(1)


def get_series(cal, start, end, ids):
    # weekly purchases from the start of the calibration, log1p so big buyers are less extreme
    n_weeks = int(np.ceil((end - start).days / 7))
    counts, _ = weekly_counts(cal, start, start + pd.Timedelta(weeks=n_weeks), ids)
    return torch.tensor(np.log1p(counts.values), dtype=torch.float32).unsqueeze(-1)


def train_lstm(x, churn, n, seed=0, lr=0.01, epochs=100, patience=10):
    torch.manual_seed(seed)

    # 20% of the train customers for early stopping
    data = TensorDataset(x, churn, n)
    n_val = max(len(data) // 5, 1)
    train_data, val_data = random_split(data, [len(data) - n_val, n_val])
    train_loader = DataLoader(train_data, batch_size=256, shuffle=True)
    x_val, churn_val, count_val = val_data[:]

    model = ChurnLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    poisson = nn.PoissonNLLLoss(log_input=True)

    best_loss = np.inf
    wait = 0
    for epoch in range(epochs):
        model.train()
        for xb, churn_b, n_b in train_loader:
            optimizer.zero_grad()
            logit, log_n = model(xb)
            loss = bce(logit, churn_b) + poisson(log_n, n_b)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logit, log_n = model(x_val)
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
