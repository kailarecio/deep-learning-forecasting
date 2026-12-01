import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from src.dto.config import NNConfig
from src.dto.enums import ModelName
from src.dto.fold import Fold
from src.models.statistical import smearing_factor


class RecurrentForecaster(nn.Module):
    """RNN / LSTM / GRU encoder with a linear head on the last hidden state."""

    RNN_CLASSES = {ModelName.RNN: nn.RNN, ModelName.LSTM: nn.LSTM, ModelName.GRU: nn.GRU}

    def __init__(self, cell: ModelName, n_features: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.rnn = self.RNN_CLASSES[cell](
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def train_nn_model(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray, nn_cfg: NNConfig) -> tuple[nn.Module, int]:
    """
    Mini-batch Adam on MSE with early stopping on validation loss.

    Returns:
        (model loaded with the best validation-loss weights, number of epochs run)
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=nn_cfg.lr, weight_decay=nn_cfg.weight_decay)
    loss_fn = nn.MSELoss()

    Xt, yt = torch.as_tensor(X_train, dtype=torch.float32), torch.as_tensor(y_train, dtype=torch.float32)
    Xv, yv = torch.as_tensor(X_val, dtype=torch.float32), torch.as_tensor(y_val, dtype=torch.float32)

    best_loss, best_state, bad_epochs, epoch = np.inf, None, 0, 0
    for epoch in range(1, nn_cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt))
        for start in range(0, len(Xt), nn_cfg.batch_size):
            batch = perm[start:start + nn_cfg.batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(Xt[batch]), yt[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), yv).item()

        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= nn_cfg.patience:
                break

    model.load_state_dict(best_state)
    return model, epoch


def make_windows(X: np.ndarray, idx: np.ndarray, lookback: int) -> np.ndarray:
    """Stack look-back windows ending at each position in idx -> (len(idx), lookback, n_features)."""
    windows = sliding_window_view(X, lookback, axis=0)    # (bars - L + 1, features, L)
    return windows[idx - lookback + 1].transpose(0, 2, 1)


def fit_predict_nn(name: ModelName, feats: pd.DataFrame, fold: Fold, nn_cfg: NNConfig, lookback: int, seed: int,
                   features: list[str]) -> tuple[np.ndarray, int]:
    """
    Normalize on training rows, window, train with early stopping, forecast the test block.

    Args:
        name: recurrent cell (RNN / LSTM / GRU)
        feats: output of vol_features()
        fold: walk-forward fold
        nn_cfg: network and training settings
        lookback: input window length (hours)
        seed: torch seed for weight initialization and batch order
        features: input columns (config.features.nn_inputs for the arms, ablation.rv_only_inputs for the RV-only twins)

    Returns:
        (variance forecasts for fold.test_idx, epochs run)
    """
    X = feats[features].to_numpy(dtype=float)
    y = feats['y'].to_numpy()

    # normalization statistics from training rows only (early rows have NaN rolling features)
    rows = slice(0, fold.train_idx.max() + 1)
    mu, sd = np.nanmean(X[rows], axis=0), np.nanstd(X[rows], axis=0)
    sd[sd == 0] = 1.0
    X_norm = (X - mu) / sd
    y_mu, y_sd = y[fold.train_idx].mean(), y[fold.train_idx].std()

    torch.manual_seed(seed)
    model = RecurrentForecaster(name, X.shape[1], nn_cfg.hidden_size, nn_cfg.num_layers, nn_cfg.dropout)
    model, epochs = train_nn_model(
        model,
        make_windows(X_norm, fold.train_idx, lookback), (y[fold.train_idx] - y_mu) / y_sd,
        make_windows(X_norm, fold.val_idx, lookback), (y[fold.val_idx] - y_mu) / y_sd,
        nn_cfg,
    )

    model.eval()
    with torch.no_grad():
        def predict(idx: np.ndarray) -> np.ndarray:
            windows = torch.as_tensor(make_windows(X_norm, idx, lookback), dtype=torch.float32)
            return model(windows).numpy() * y_sd + y_mu

        smear = smearing_factor(y[fold.val_idx] - predict(fold.val_idx))
        return np.exp(predict(fold.test_idx)) * smear * feats['s_next'].to_numpy()[fold.test_idx], epochs
