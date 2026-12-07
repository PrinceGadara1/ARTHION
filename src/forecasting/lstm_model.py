"""
src/forecasting/lstm_model.py

Step 2.2-S7: Multi-task PriceLSTM (next-day return + direction logit),
chronological train/val splitting with train-only PerStockScaler,
AdamW + Huber + BCEWithLogits training with early stopping and grad clipping,
and walk-forward fit/predict entrypoint.
"""

from __future__ import annotations

import copy
from datetime import date
import random
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from config import settings
from src.forecasting.features import TARGET_COLUMNS
from src.forecasting.lstm_data import PerStockScaler, SeqDataset
from src.utils.logger import get_logger

logger = get_logger(__name__)


def set_lstm_seed(seed: int = settings.RANDOM_SEED) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible LSTM runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PriceLSTM(nn.Module):
    """
    2-layer LSTM reading a (B, SEQ_LEN, F) feature window and predicting
    (next_day_return, direction_logit) from the final hidden state.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout_p = float(dropout)

        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout_p if self.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=self.dropout_p)
        self.head = nn.Linear(self.hidden_size, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]
        return self.head(self.dropout(last_hidden))


def compute_multitask_loss(
    outputs: torch.Tensor,
    y_ret: torch.Tensor,
    y_up: torch.Tensor,
    huber_fn: nn.Module,
    bce_fn: nn.Module,
) -> torch.Tensor:
    """Combined Huber(return) + BCEWithLogits(direction) loss."""
    return huber_fn(outputs[:, 0], y_ret) + bce_fn(outputs[:, 1], y_up)


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    huber_fn: nn.Module,
    bce_fn: nn.Module,
) -> tuple[float, float]:
    """Return (mean_loss, directional_accuracy) over *loader*."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for xb, y_up_b, y_ret_b in loader:
            out = model(xb)
            loss = compute_multitask_loss(out, y_ret_b, y_up_b, huber_fn, bce_fn)
            n = xb.size(0)
            total_loss += float(loss.item()) * n
            preds_up = (out[:, 1] >= 0.0).float()
            total_correct += int((preds_up == y_up_b).sum().item())
            total_count += n

    if total_count == 0:
        return float("nan"), float("nan")
    return total_loss / total_count, total_correct / total_count


def train_price_lstm(
    train_ds: torch.utils.data.Dataset,
    input_size: int,
    *,
    val_ds: torch.utils.data.Dataset | None = None,
    max_epochs: int = settings.LSTM_MAX_EPOCHS,
    batch_size: int = settings.LSTM_BATCH_SIZE,
    lr: float = 1e-3,
    patience: int | None = 5,
    grad_clip: float = 1.0,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    num_threads: int = settings.LSTM_NUM_THREADS,
    seed: int = settings.RANDOM_SEED,
    init_state_dict: dict[str, Any] | None = None,
) -> tuple[PriceLSTM, dict[str, Any]]:
    """
    Train PriceLSTM with AdamW, gradient clipping, and optional early stopping on val_ds.
    Restores the best-validation checkpoint before returning.
    """
    if len(train_ds) == 0:
        raise ValueError("train_ds is empty; cannot train PriceLSTM")

    torch.set_num_threads(int(num_threads))
    set_lstm_seed(seed)

    model = PriceLSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    if init_state_dict is not None:
        model.load_state_dict(copy.deepcopy(init_state_dict))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    huber_fn = nn.HuberLoss()
    bce_fn = nn.BCEWithLogitsLoss()

    gen = torch.Generator()
    gen.manual_seed(int(seed))
    train_loader = DataLoader(
        train_ds,
        batch_size=min(int(batch_size), len(train_ds)),
        shuffle=True,
        generator=gen,
    )
    eval_train_loader = DataLoader(
        train_ds,
        batch_size=min(int(batch_size), len(train_ds)),
        shuffle=False,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=min(int(batch_size), len(val_ds)), shuffle=False)
        if val_ds is not None and len(val_ds) > 0
        else None
    )

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    if val_loader is not None and patience is not None:
        best_val_loss, _ = _evaluate_loader(model, val_loader, huber_fn, bce_fn)
    else:
        best_val_loss = float("inf")
    no_improve = 0

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []

    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_count = 0

        for xb, y_up_b, y_ret_b in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = compute_multitask_loss(out, y_ret_b, y_up_b, huber_fn, bce_fn)
            loss.backward()
            if grad_clip is not None and grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))
            optimizer.step()

            n = xb.size(0)
            running_loss += float(loss.item()) * n
            with torch.no_grad():
                running_correct += int(((out[:, 1] >= 0.0).float() == y_up_b).sum().item())
            running_count += n

        tr_loss = running_loss / running_count
        tr_acc = running_correct / running_count
        train_losses.append(tr_loss)
        train_accs.append(tr_acc)

        if val_loader is not None:
            va_loss, va_acc = _evaluate_loader(model, val_loader, huber_fn, bce_fn)
            val_losses.append(va_loss)
            val_accs.append(va_acc)

            if va_loss < best_val_loss - 1e-6:
                best_val_loss = va_loss
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
                if patience is not None and no_improve >= int(patience):
                    logger.info(
                        "Early stopping at epoch %d (best_epoch=%d, best_val_loss=%.6f)",
                        epoch,
                        best_epoch,
                        best_val_loss,
                    )
                    break
        else:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    if val_loader is None and train_losses:
        # Ensure eval-mode accuracy is also recorded for clean diagnostics.
        _, eval_tr_acc = _evaluate_loader(model, eval_train_loader, huber_fn, bce_fn)
        train_accs[-1] = eval_tr_acc

    model.load_state_dict(best_state)
    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_ran": len(train_losses),
    }
    return model, history


def predict_price_lstm(
    model: PriceLSTM,
    dataset: torch.utils.data.Dataset,
    *,
    batch_size: int = settings.LSTM_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (prob_up, pred_ret) numpy arrays aligned with *dataset* order."""
    if len(dataset) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    model.eval()
    loader = DataLoader(dataset, batch_size=min(int(batch_size), len(dataset)), shuffle=False)
    probs: list[np.ndarray] = []
    rets: list[np.ndarray] = []

    with torch.no_grad():
        for xb, _, _ in loader:
            out = model(xb)
            rets.append(out[:, 0].cpu().numpy().astype(float))
            probs.append(torch.sigmoid(out[:, 1]).cpu().numpy().astype(float))

    return np.concatenate(probs), np.concatenate(rets)


def _to_date(val: Any) -> date:
    if isinstance(val, date) and not isinstance(val, pd.Timestamp):
        return val
    return pd.Timestamp(val).date()


def _prepare_train_val_datasets(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    seq_len: int,
    shuffle_labels: bool,
    seed: int,
) -> tuple[PerStockScaler, torch.utils.data.Dataset, torch.utils.data.Dataset | None]:
    """
    Split train_df chronologically (90% train, 10% validation), fit PerStockScaler
    strictly on the inner train slice, and construct lazy SeqDatasets.
    """
    work_targets = train_df[TARGET_COLUMNS].copy()
    if shuffle_labels:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(work_targets))
        work_targets["target_up"] = work_targets["target_up"].to_numpy()[perm]
        work_targets["target_ret_next"] = work_targets["target_ret_next"].to_numpy()[perm]

    train_dates = sorted({_to_date(d) for d in train_df.index.get_level_values("trade_date")})
    dt_series = pd.Series(
        [_to_date(d) for d in train_df.index.get_level_values("trade_date")],
        index=train_df.index,
    )

    if len(train_dates) >= seq_len + 5:
        n_val_dates = max(1, int(round(len(train_dates) * 0.1)))
        tr_dates = train_dates[:-n_val_dates]
        va_dates = train_dates[-n_val_dates:]
        tr_cutoff = tr_dates[-1]

        inner_train_feats = train_df.loc[dt_series <= tr_cutoff, list(feature_cols)]
        scaler = PerStockScaler(feature_cols, allow_unseen=True).fit(inner_train_feats)
        scaled_all = scaler.transform(train_df[list(feature_cols)])

        train_ds = SeqDataset(
            scaled_all,
            work_targets,
            seq_len=seq_len,
            feature_cols=feature_cols,
            valid_dates=tr_dates,
        )
        val_ds = SeqDataset(
            scaled_all,
            work_targets,
            seq_len=seq_len,
            feature_cols=feature_cols,
            valid_dates=va_dates,
        )
        if len(train_ds) > 0 and len(val_ds) > 0:
            return scaler, train_ds, val_ds

    # Fallback for short synthetic panels where date-level 90/10 leaves < seq_len rows.
    scaler = PerStockScaler(feature_cols, allow_unseen=True).fit(train_df[list(feature_cols)])
    scaled_all = scaler.transform(train_df[list(feature_cols)])
    full_ds = SeqDataset(scaled_all, work_targets, seq_len=seq_len, feature_cols=feature_cols)
    if len(full_ds) >= 10:
        sample_dates = full_ds.sample_index().get_level_values("trade_date")
        order = np.argsort(np.array([_to_date(d) for d in sample_dates]))
        split_at = max(1, int(len(order) * 0.9))
        return scaler, Subset(full_ds, order[:split_at].tolist()), Subset(full_ds, order[split_at:].tolist())
    return scaler, full_ds, None


def lstm_fit_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    context_features: pd.DataFrame | None = None,
    seq_len: int = settings.SEQ_LEN,
    max_epochs: int = settings.LSTM_MAX_EPOCHS,
    batch_size: int = settings.LSTM_BATCH_SIZE,
    lr: float = 1e-3,
    patience: int | None = 5,
    grad_clip: float = 1.0,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    num_threads: int = settings.LSTM_NUM_THREADS,
    seed: int = settings.RANDOM_SEED,
    shuffle_labels: bool = False,
    warm_start: bool = False,
    fold_tracker: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Fit PerStockScaler + PriceLSTM on *train_df* and predict (prob_up, pred_ret)
    aligned 1-to-1 with *test_df*.
    """
    t0 = time.perf_counter()
    scaler, train_ds, val_ds = _prepare_train_val_datasets(
        train_df,
        feature_cols,
        seq_len=seq_len,
        shuffle_labels=shuffle_labels,
        seed=seed,
    )

    init_state = (
        fold_tracker.get("last_state_dict")
        if (warm_start and fold_tracker is not None)
        else None
    )

    model, history = train_price_lstm(
        train_ds,
        input_size=len(feature_cols),
        val_ds=val_ds,
        max_epochs=max_epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
        grad_clip=grad_clip,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        num_threads=num_threads,
        seed=seed,
        init_state_dict=init_state,
    )

    test_dates = sorted({_to_date(d) for d in test_df.index.get_level_values("trade_date")})
    max_test_date = test_dates[-1]

    if context_features is not None:
        ctx_dates = pd.Series(
            [_to_date(d) for d in context_features.index.get_level_values("trade_date")],
            index=context_features.index,
        )
        causal_ctx = context_features.loc[ctx_dates <= max_test_date, feature_cols]
    else:
        causal_ctx = pd.concat(
            [train_df[feature_cols], test_df[feature_cols]],
            axis=0,
        )
        causal_ctx = causal_ctx.loc[~causal_ctx.index.duplicated(keep="last")].sort_index()

    scaled_ctx = scaler.transform(causal_ctx)
    dummy_targets = pd.DataFrame(
        {
            "target_up": np.zeros(len(scaled_ctx), dtype=np.float32),
            "target_ret_next": np.zeros(len(scaled_ctx), dtype=np.float32),
        },
        index=scaled_ctx.index,
    )

    test_ds = SeqDataset(
        scaled_ctx,
        dummy_targets,
        seq_len=seq_len,
        feature_cols=feature_cols,
        valid_dates=test_dates,
    )
    probs, rets = predict_price_lstm(model, test_ds, batch_size=batch_size)

    pred_frame = pd.DataFrame(
        {"prob_up": probs, "pred_ret": rets},
        index=test_ds.sample_index(),
    )

    aligned = pd.DataFrame(index=test_df.index)
    aligned["prob_up"] = 0.5
    aligned["pred_ret"] = 0.0
    common = aligned.index.intersection(pred_frame.index)
    aligned.loc[common, "prob_up"] = pred_frame.loc[common, "prob_up"].to_numpy(dtype=float)
    aligned.loc[common, "pred_ret"] = pred_frame.loc[common, "pred_ret"].to_numpy(dtype=float)

    n_missing = len(aligned) - len(common)
    if n_missing > 0:
        logger.warning(
            "lstm_fit_predict: %d/%d test rows lacked %d-day history; filled neutral defaults",
            n_missing,
            len(aligned),
            seq_len,
        )

    elapsed = time.perf_counter() - t0
    if fold_tracker is not None:
        fold_tracker["last_state_dict"] = copy.deepcopy(model.state_dict())
        fold_times = fold_tracker.setdefault("fold_times", [])
        fold_times.append(elapsed)
        fold_tracker.setdefault("best_epochs", []).append(history["best_epoch"])
        fold_tracker.setdefault("epochs_ran", []).append(history["epochs_ran"])

        total_folds = fold_tracker.get("total_folds")
        avg_time = sum(fold_times) / len(fold_times)
        if total_folds:
            projected_total = avg_time * total_folds
            remaining = avg_time * max(0, total_folds - len(fold_times))
            logger.info(
                "LSTM Fold %d/%d | wall=%.2fs | epochs=%d (best=%d, val_loss=%.5f) | projected_total=%.1fs (remaining=%.1fs)",
                len(fold_times),
                total_folds,
                elapsed,
                history["epochs_ran"],
                history["best_epoch"],
                history["best_val_loss"],
                projected_total,
                remaining,
            )
        else:
            logger.info(
                "LSTM Fold %d | wall=%.2fs | epochs=%d (best=%d, val_loss=%.5f)",
                len(fold_times),
                elapsed,
                history["epochs_ran"],
                history["best_epoch"],
                history["best_val_loss"],
            )

    return aligned


def run_overfit_check(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    n_samples: int = 256,
    seq_len: int = settings.SEQ_LEN,
    epochs: int = 120,
    lr: float = 3e-3,
    seed: int = settings.RANDOM_SEED,
) -> dict[str, Any]:
    """
    Break 1 diagnostic: overfit *n_samples* windows with early stopping disabled
    and measure train accuracy vs subsequent chronological validation loss.
    """
    scaler = PerStockScaler(feature_cols, allow_unseen=True).fit(train_df[list(feature_cols)])
    scaled = scaler.transform(train_df[list(feature_cols)])
    full_ds = SeqDataset(scaled, train_df[TARGET_COLUMNS], seq_len=seq_len, feature_cols=feature_cols)

    if len(full_ds) < n_samples + 32:
        n_train = max(16, int(len(full_ds) * 0.7))
        n_val = len(full_ds) - n_train
    else:
        n_train = int(n_samples)
        n_val = min(int(n_samples), len(full_ds) - n_train)

    sample_dates = full_ds.sample_index().get_level_values("trade_date")
    order = np.argsort(np.array([_to_date(d) for d in sample_dates]))
    tiny_train = Subset(full_ds, order[:n_train].tolist())
    tiny_val = Subset(full_ds, order[n_train : n_train + n_val].tolist())

    _, history = train_price_lstm(
        tiny_train,
        input_size=len(feature_cols),
        val_ds=tiny_val,
        max_epochs=epochs,
        batch_size=min(64, n_train),
        lr=lr,
        patience=None,
        dropout=0.0,
        seed=seed,
    )
    logger.info(
        "Overfit check (%d train, %d val, %d epochs): train_acc %.2f%% -> %.2f%% | val_loss %.4f -> %.4f",
        n_train,
        n_val,
        history["epochs_ran"],
        history["train_accs"][0] * 100.0,
        history["train_accs"][-1] * 100.0,
        history["val_losses"][0],
        history["val_losses"][-1],
    )
    return history
