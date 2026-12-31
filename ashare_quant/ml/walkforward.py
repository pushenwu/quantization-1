"""严格 walk-forward 神经网络训练与预测。

切分规则（每个重训窗口一个 fold）：
  - 测试期 = 季度（可配）滚动窗口；每个 fold 只用测试起点之前已经“完全可得”的标签训练：
    对任一训练日 t，其标签用到了 T+1+h 日开盘价，要求 label_end_date(t) < test_start；
  - 验证集取训练时间轴上最后 val_frac 的交易日用于早停，拟合段与验证段之间再留 h+1 日 embargo，
    保证训练拟合段的标签不会跨入验证段；
  - 特征标准化参数（均值/标准差）只在拟合段样本上估计；
  - 早停只依据验证集 RankIC，测试期只做前向预测，不参与任何拟合/选择。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ashare_quant.ml.dataset import NNData

logger = logging.getLogger("ashare_quant.ml.walkforward")


@dataclass
class Fold:
    fold_id: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    test_idx: np.ndarray
    fit_idx: np.ndarray
    val_idx: np.ndarray
    max_label_end_fit: str
    max_label_end_val: str


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)
    # 处理并列：平均排名
    sorted_a = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return np.nan
    ra = _rankdata(a[m])
    rb = _rankdata(b[m])
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else np.nan


def daily_rank_ic(pred: np.ndarray, y: np.ndarray, date_ids: np.ndarray) -> float:
    ics = []
    for d in np.unique(date_ids):
        m = date_ids == d
        ic = spearman(pred[m], y[m])
        if np.isfinite(ic):
            ics.append(ic)
    return float(np.mean(ics)) if ics else np.nan


def make_folds(data: NNData, cfg: dict[str, Any], horizon: int | None = None) -> list[Fold]:
    nn_cfg = cfg.get("nn", {})
    bt = cfg["backtest"]
    bt_start = pd.Timestamp(bt["start_date"])
    bt_end = pd.Timestamp(bt["end_date"])
    retrain_months = int(nn_cfg.get("retrain_months", 3))
    val_frac = float(nn_cfg.get("val_frac", 0.15))
    window_months = int(nn_cfg.get("train_window_months", 0))  # 0 = 扩展窗口
    h = int(horizon if horizon is not None else data.primary_horizon)
    dates = data.dates
    label_end = data.label_end_idxs[h]
    y_h = data.ys[h]
    label_end_dates = np.array(
        [dates[i] if i >= 0 else pd.NaT for i in label_end], dtype=object
    )
    has_label = (label_end >= 0) & np.isfinite(y_h).any(axis=1)

    fold_bounds = []
    cur = bt_start
    while cur <= bt_end:
        nxt = cur + pd.DateOffset(months=retrain_months)
        fold_bounds.append((cur, nxt))
        cur = nxt

    folds: list[Fold] = []
    for k, (t0, t1) in enumerate(fold_bounds):
        test_idx = np.where((dates >= t0) & (dates < t1))[0]
        if not len(test_idx):
            continue
        train_mask = has_label & (pd.to_datetime(label_end_dates) < t0)
        if window_months > 0:
            train_mask &= dates >= (t0 - pd.DateOffset(months=window_months))
        train_idx = np.where(train_mask)[0]
        if len(train_idx) < 30:
            logger.warning("fold %d (%s): 训练日不足 %d", k, t0.date(), len(train_idx))
            continue
        n_val = max(int(round(len(train_idx) * val_frac)), 5)
        val_idx = train_idx[-n_val:]
        val_start = dates[val_idx[0]]
        # 拟合段与验证段之间留 embargo：拟合标签的可得日必须早于验证起点
        fit_mask = train_mask & (pd.to_datetime(label_end_dates) < val_start)
        fit_idx = np.where(fit_mask)[0]
        if len(fit_idx) < 20:
            continue
        folds.append(Fold(
            fold_id=k,
            test_start=t0,
            test_end=t1,
            test_idx=test_idx,
            fit_idx=fit_idx,
            val_idx=val_idx,
            max_label_end_fit=str(pd.to_datetime(label_end_dates[fit_idx]).max().date()),
            max_label_end_val=str(pd.to_datetime(label_end_dates[val_idx]).max().date()),
        ))
    return folds


def pack_samples(data: NNData, date_idx: np.ndarray, require_label: bool = True, horizon: int | None = None):
    h = int(horizon if horizon is not None else data.primary_horizon)
    y_h = data.ys[h]
    xs, ys, d_ids = [], [], []
    for t in date_idx:
        m = data.elig[t]
        if require_label:
            m = m & np.isfinite(y_h[t])
        if m.sum() < 30:
            continue
        xs.append(data.X[t][m])
        ys.append(y_h[t][m])
        d_ids.append(np.full(int(m.sum()), t, dtype=np.int32))
    if not xs:
        return (
            np.zeros((0, data.X.shape[2]), dtype="float32"),
            np.zeros(0, dtype="float32"),
            np.zeros(0, dtype="int32"),
        )
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(d_ids)


def _standardize_fit(X: np.ndarray):
    mu = X.mean(axis=0, dtype=np.float64).astype("float32")
    sd = X.std(axis=0, dtype=np.float64).astype("float32")
    sd = np.where(sd < 1e-6, 1.0, sd).astype("float32")
    return mu, sd


def _apply_std(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, clip: float = 5.0) -> np.ndarray:
    z = (X - mu) / sd
    np.clip(z, -clip, clip, out=z)
    return z.astype("float32", copy=False)


# ----------------------------------------------------------------------------
# PyTorch MLP
# ----------------------------------------------------------------------------
def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _build_mlp(n_in: int, hidden: list[int], dropout: float, activation: str = "relu"):
    import torch.nn as nn

    act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}.get(activation, nn.ReLU)
    layers: list = []
    prev = n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.LayerNorm(h), act(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def fit_predict_mlp(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    d_val: np.ndarray,
    X_test: np.ndarray,
    nn_cfg: dict[str, Any],
    seed: int = 42,
):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    model = _build_mlp(
        X_fit.shape[1],
        list(nn_cfg.get("hidden", [128, 64])),
        float(nn_cfg.get("dropout", 0.15)),
        str(nn_cfg.get("activation", "relu")),
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(nn_cfg.get("lr", 1e-3)),
        weight_decay=float(nn_cfg.get("weight_decay", 1e-4)),
    )
    loss_fn = torch.nn.MSELoss()
    batch_size = int(nn_cfg.get("batch_size", 4096))
    max_epochs = int(nn_cfg.get("max_epochs", 20))
    patience = int(nn_cfg.get("patience", 4))
    grad_clip = float(nn_cfg.get("grad_clip", 1.0))

    Xv = torch.from_numpy(X_val)
    yv = y_val
    best_ic = -np.inf
    best_state = None
    best_epoch = 0
    bad = 0
    history = []
    n = len(X_fit)

    def _predict_t(X: torch.Tensor, bs: int = 65536) -> np.ndarray:
        model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(X), bs):
                outs.append(model(X[s:s + bs]).squeeze(-1).numpy())
        return np.concatenate(outs) if outs else np.zeros(0, dtype="float32")

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        n_batches = 0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            xb = torch.from_numpy(X_fit[idx.numpy()])
            yb = torch.from_numpy(y_fit[idx.numpy()])
            opt.zero_grad()
            out = model(xb).squeeze(-1)
            loss = loss_fn(out, yb)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        pred_val = _predict_t(Xv)
        val_ic = daily_rank_ic(pred_val, yv, d_val)
        history.append({"epoch": ep, "train_loss": total_loss / max(n_batches, 1), "val_ic": val_ic})
        improved = np.isfinite(val_ic) and val_ic > best_ic + 1e-5
        if improved:
            best_ic = val_ic
            best_epoch = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    pred_test = _predict_t(torch.from_numpy(X_test)) if len(X_test) else np.zeros(0, dtype="float32")
    info = {
        "best_epoch": best_epoch,
        "val_rank_ic": best_ic if np.isfinite(best_ic) else np.nan,
        "epochs_run": len(history),
        "history": history,
    }
    return pred_test, info


# ----------------------------------------------------------------------------
# 线性基线（walk-forward Ridge，用于消融对照）
# ----------------------------------------------------------------------------
def fit_predict_ridge(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    d_val: np.ndarray,
    X_test: np.ndarray,
    alphas: list[float] | None = None,
):
    alphas = alphas or [1.0, 10.0, 100.0, 1000.0]
    n, f = X_fit.shape
    ones = np.ones((n, 1), dtype="float64")
    Xa = np.hstack([X_fit.astype("float64"), ones])
    xtx = Xa.T @ Xa
    xty = Xa.T @ y_fit.astype("float64")
    Xv = np.hstack([X_val.astype("float64"), np.ones((len(X_val), 1))])
    best = (None, -np.inf, None)
    for alpha in alphas:
        reg = np.eye(f + 1) * alpha
        reg[-1, -1] = 0.0  # 不惩罚截距
        try:
            w = np.linalg.solve(xtx + reg, xty)
        except np.linalg.LinAlgError:
            continue
        ic = daily_rank_ic((Xv @ w).astype("float32"), y_val, d_val)
        if np.isfinite(ic) and ic > best[1]:
            best = (w, ic, alpha)
    if best[0] is None:
        w = np.zeros(f + 1)
        best = (w, np.nan, alphas[-1])
    w, val_ic, alpha = best
    Xt = np.hstack([X_test.astype("float64"), np.ones((len(X_test), 1))])
    pred = (Xt @ w).astype("float32") if len(X_test) else np.zeros(0, dtype="float32")
    return pred, {"val_rank_ic": val_ic, "alpha": alpha}


def walk_forward_predict(
    data: NNData,
    cfg: dict[str, Any],
    model_kind: str = "mlp",
    horizon: int | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, list[dict], dict]:
    """对每个 fold 训练并预测测试期，返回 date × code 打分面板、fold 记录与诊断。"""
    nn_cfg = cfg.get("nn", {})
    h = int(horizon if horizon is not None else data.primary_horizon)
    folds = make_folds(data, cfg, horizon=h)
    T, N = len(data.dates), len(data.codes)
    score = np.full((T, N), np.nan, dtype="float32")
    fold_records: list[dict] = []
    used_torch = _torch_available()
    seed = int(seed if seed is not None else nn_cfg.get("seed", 42))
    max_train_samples = int(nn_cfg.get("max_train_samples", 800_000))

    for fold in folds:
        X_fit, y_fit, d_fit = pack_samples(data, fold.fit_idx, horizon=h)
        X_val, y_val, d_val = pack_samples(data, fold.val_idx, horizon=h)
        if len(X_fit) < 500 or len(X_val) < 100:
            logger.warning("fold %d 样本不足，跳过", fold.fold_id)
            continue
        rng = np.random.default_rng(seed + fold.fold_id)
        if len(X_fit) > max_train_samples:
            keep = rng.choice(len(X_fit), size=max_train_samples, replace=False)
            keep.sort()
            X_fit, y_fit, d_fit = X_fit[keep], y_fit[keep], d_fit[keep]
        mu, sd = _standardize_fit(X_fit)
        X_fit_s = _apply_std(X_fit, mu, sd)
        X_val_s = _apply_std(X_val, mu, sd)

        # 测试期样本（按日期顺序 packing，便于回写）
        test_xs, test_code_idx, test_date_pos = [], [], []
        test_date_ids = []
        for t in fold.test_idx:
            m = data.elig[t]
            if m.sum() == 0:
                continue
            test_xs.append(data.X[t][m])
            test_code_idx.append(np.where(m)[0])
            test_date_pos.append(np.full(int(m.sum()), t, dtype=np.int32))
        if test_xs:
            X_test = np.concatenate(test_xs)
            X_test_s = _apply_std(X_test, mu, sd)
            code_idx_all = np.concatenate(test_code_idx)
            date_pos_all = np.concatenate(test_date_pos)
        else:
            X_test_s = np.zeros((0, X_fit.shape[1]), dtype="float32")
            code_idx_all = np.zeros(0, dtype=int)
            date_pos_all = np.zeros(0, dtype=int)

        if model_kind == "mlp":
            if not used_torch:
                raise RuntimeError("未安装 PyTorch，无法训练 MLP；请改用 model_kind='ridge' 或安装 torch")
            pred_test, info = fit_predict_mlp(
                X_fit_s, y_fit, X_val_s, y_val, d_val, X_test_s, nn_cfg, seed=seed + fold.fold_id
            )
        elif model_kind == "ridge":
            pred_test, info = fit_predict_ridge(X_fit_s, y_fit, X_val_s, y_val, d_val, X_test_s)
        else:
            raise ValueError(f"未知模型类型: {model_kind}")
        if len(pred_test):
            score[date_pos_all, code_idx_all] = pred_test
        rec = {
            "fold_id": fold.fold_id,
            "model": model_kind,
            "horizon": h,
            "seed": seed,
            "test_start": fold.test_start.strftime("%Y-%m-%d"),
            "test_end": fold.test_end.strftime("%Y-%m-%d"),
            "n_fit_dates": int(len(fold.fit_idx)),
            "n_val_dates": int(len(fold.val_idx)),
            "n_fit_samples": int(len(X_fit)),
            "n_val_samples": int(len(X_val)),
            "fit_last_date": str(data.dates[fold.fit_idx[-1]].date()),
            "fit_max_label_end": fold.max_label_end_fit,
            "val_first_date": str(data.dates[fold.val_idx[0]].date()),
            "val_last_date": str(data.dates[fold.val_idx[-1]].date()),
            "val_max_label_end": fold.max_label_end_val,
            "test_first_label_date": str(data.dates[fold.test_idx[0]].date()),
            "test_last_date": str(data.dates[fold.test_idx[-1]].date()),
            "best_epoch": info.get("best_epoch"),
            "epochs_run": info.get("epochs_run"),
            "val_rank_ic": info.get("val_rank_ic"),
            "ridge_alpha": info.get("alpha"),
        }
        fold_records.append(rec)
        logger.info(
            "fold %d [%s ~ %s) %s h=%d seed=%d: fit %d 日(末标签 %s) / val %d 日 / best_epoch=%s val_IC=%.4f",
            fold.fold_id, rec["test_start"], rec["test_end"], model_kind, h, seed,
            rec["n_fit_dates"], rec["fit_max_label_end"], rec["n_val_dates"],
            rec["best_epoch"], rec["val_rank_ic"] if np.isfinite(rec["val_rank_ic"]) else np.nan,
        )

    score_df = pd.DataFrame(score, index=data.dates, columns=data.codes)
    diagnostics = {
        "model": model_kind,
        "horizon": h,
        "seed": seed,
        "torch_used": bool(used_torch and model_kind == "mlp"),
        "n_folds": len(fold_records),
    }
    return score_df, fold_records, diagnostics


def cross_section_pct_rank(score: pd.DataFrame) -> pd.DataFrame:
    """把打分逐日横截面化为 (0, 1) 分位（不跨日、不用未来数据），用于多模型集成与平均。"""
    return score.rank(axis=1, pct=True)


def walk_forward_ensemble(
    data: NNData,
    cfg: dict[str, Any],
    model_kind: str = "mlp",
    horizons: list[int] | None = None,
    seeds: list[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], list[dict], dict]:
    """多尺度标签 × 多随机种子集成：每个模型输出逐日横截面分位，等权平均。"""
    nn_cfg = cfg.get("nn", {})
    horizons = list(horizons if horizons is not None else nn_cfg.get("label_horizons", [data.primary_horizon]))
    if seeds is None:
        if model_kind == "mlp":
            seeds = list(nn_cfg.get("seeds", [int(nn_cfg.get("seed", 42))]))
        else:
            seeds = [int(nn_cfg.get("seed", 42))]
    per_model: dict[str, pd.DataFrame] = {}
    records: list[dict] = []
    diags: list[dict] = []
    for h in horizons:
        for s in seeds:
            key = f"{model_kind}_h{h}_s{s}"
            logger.info("ensemble 训练 %s", key)
            sc, folds, diag = walk_forward_predict(data, cfg, model_kind=model_kind, horizon=h, seed=s)
            per_model[key] = sc
            records += folds
            diags.append(diag)
    ranked = [cross_section_pct_rank(sc) for sc in per_model.values()]
    ens = sum(r.fillna(0.0) for r in ranked) / float(len(ranked))
    ens = ens.where(np.isfinite(next(iter(per_model.values()))))
    diag = {
        "model": model_kind,
        "horizons": horizons,
        "seeds": seeds,
        "n_models": len(per_model),
        "torch_used": bool(any(d["torch_used"] for d in diags)),
        "n_folds": int(len(records) / max(len(per_model), 1)),
    }
    return ens.astype("float32"), per_model, records, diag
