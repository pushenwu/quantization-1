"""神经网络 walk-forward、PIT 股票池（主板/ST/立案调查）与低换手组合引擎单元测试。"""
import numpy as np
import pandas as pd
import pytest

from ashare_quant.config import load_config
from ashare_quant.data.investigation import build_blacklist_mask
from ashare_quant.data.universe import is_main_board, main_board_mask
from ashare_quant.factors.registry import compute_eligible, compute_factors
from ashare_quant.ml.dataset import build_nn_data, cross_section_rank_label, forward_open_returns
from ashare_quant.ml.walkforward import make_folds, walk_forward_predict
from ashare_quant.model.portfolio import compute_exposure_series, run_portfolio_backtest
from ashare_quant.synth import make_synthetic_dataset


def _small_cfg():
    cfg = load_config("configs/nn.yaml")
    cfg["data"]["source"] = "synthetic"
    cfg["data"]["end_date"] = "2026-12-26"
    cfg["backtest"]["start_date"] = "2026-06-01"
    cfg["backtest"]["warmup_start"] = "2025-01-01"
    cfg["portfolio"]["start_date"] = "2026-06-01"
    cfg["portfolio"]["end_date"] = "2026-12-26"
    cfg["portfolio"]["warmup_start"] = "2025-01-01"
    cfg["portfolio"]["top_n"] = 10
    cfg["portfolio"]["rebalance_days"] = 5
    cfg["portfolio"]["trend_filter"]["enabled"] = False
    cfg["portfolio"]["vol_target"]["enabled"] = False
    cfg["nn"]["label_horizon_days"] = 5
    cfg["nn"]["retrain_months"] = 60
    cfg["nn"]["hidden"] = [16]
    cfg["nn"]["max_epochs"] = 2
    cfg["nn"]["patience"] = 1
    cfg["nn"]["batch_size"] = 4096
    cfg["nn"]["max_train_samples"] = 60000
    cfg["nn"]["use_industry"] = True
    return cfg


@pytest.fixture(scope="module")
def bundle_and_ds():
    cfg = _small_cfg()
    ds = make_synthetic_dataset(cfg)
    bundle = compute_factors(cfg, ds, keep_panels=True)
    return cfg, ds, bundle


def test_main_board_pool_rules():
    included = ["600000", "601398", "603000", "605000", "000001", "001979", "002594", "003816"]
    excluded = ["300001", "301001", "688001", "689009", "920001", "830001", "430001", "900901"]
    for c in included:
        assert is_main_board(c, include_002=True), c
    for c in excluded:
        assert not is_main_board(c, include_002=True), c
    assert not is_main_board("002594", include_002=False)
    m = main_board_mask(included + excluded)
    assert m.sum() == len(included)


def test_st_and_investigation_eligibility_pit(bundle_and_ds):
    cfg, ds, bundle = bundle_and_ds
    cfg2 = {**cfg, "data": {**cfg["data"], "universe": {**cfg["data"]["universe"],
            "main_board_only": True, "main_board_include_002": True,
            "exclude_st": True, "exclude_investigation": True,
            "investigation_cooldown_months": 12}}}
    panels = bundle.panels
    dates = panels["close"].index
    cols = list(panels["close"].columns)
    main_cols = [c for c in cols if is_main_board(c)]
    other_col = next((c for c in cols if not is_main_board(c)), None)
    # 人工构造一只非主板股票（创业板）如果合成数据里没有
    if other_col is None:
        other_col = "300999"
        for k, df in panels.items():
            panels[k] = df.copy()
            panels[k][other_col] = panels[k].iloc[:, 0]
        cols = list(panels["close"].columns)
    target = main_cols[0]
    t_st = dates[len(dates) // 2]
    t_ann = dates[len(dates) // 3]
    st = pd.DataFrame(False, index=dates, columns=cols)
    st.loc[dates >= t_st, target] = True
    ds2 = make_synthetic_dataset(cfg)
    ds2.st_daily = st
    ds2.stock_basic = None
    ds2.investigation_events = pd.DataFrame({
        "date": [t_ann], "code": [target], "name": ["x"], "title": ["关于收到证监会立案告知书的公告"],
        "category": ["立案"], "url": [""], "event_type": ["investigation"],
    })
    el = compute_eligible(ds2, panels, cfg2)
    # 创业板不在股票池
    assert other_col not in el.columns
    # 立案调查：公告日前可交易、公告后冷却期内不可、冷却期结束后恢复
    before = dates[dates < t_ann]
    assert el.loc[before, target].any(), "公告前应可交易"
    ann_end = t_ann + pd.DateOffset(months=12)
    during = dates[(dates >= t_ann) & (dates < ann_end) & (dates < t_st)]
    if len(during):
        assert not el.loc[during, target].any(), "立案公告后在冷却期内必须剔除"
    # ST：实施后不可交易
    assert not el.loc[dates >= t_st, target].any(), "ST 生效后必须剔除"
    assert el.loc[dates < min(t_ann, t_st), target].any(), "事件前应可交易"


def test_blacklist_mask_cooldown_and_penalty():
    dates = pd.bdate_range("2024-01-01", "2025-12-31")
    ann = pd.Timestamp("2024-06-03")
    events = pd.DataFrame({
        "date": [ann, ann],
        "code": ["600000", "600001"],
        "name": ["a", "b"],
        "title": ["立案告知书", "行政处罚事先告知书"],
        "category": ["立案", "行政处罚"],
        "url": ["", ""],
        "event_type": ["investigation", "penalty"],
    })
    mask = build_blacklist_mask(events, dates, ["600000", "600001"], cooldown_months=12, include_penalty=False)
    i_ann = int(np.searchsorted(dates.values, np.datetime64(ann)))
    i_exp = int(np.searchsorted(dates.values, np.datetime64(ann + pd.DateOffset(months=12))))
    assert not mask.iloc[:i_ann, 0].any(), "公告日前不得剔除（无前视）"
    assert mask.iloc[i_ann:i_exp, 0].all(), "公告日起整个冷却期内必须剔除"
    assert not mask.iloc[i_exp:, 0].any(), "冷却期后应解除"
    assert not mask.iloc[:, 1].any(), "默认不纳入行政处罚"
    mask2 = build_blacklist_mask(events, dates, ["600000", "600001"], cooldown_months=12, include_penalty=True, penalty_cooldown_months=3)
    i_exp2 = int(np.searchsorted(dates.values, np.datetime64(ann + pd.DateOffset(months=3))))
    assert mask2.iloc[i_ann:i_exp2, 1].all()
    assert not mask2.iloc[i_exp2:, 1].any()


def test_forward_returns_and_rank_label_use_future_window():
    dates = pd.bdate_range("2024-01-01", periods=20)
    open_ = pd.DataFrame(np.arange(20 * 30, dtype=float).reshape(20, 30) + 100, index=dates,
                         columns=[f"s{i}" for i in range(30)])
    panels = {"open": open_}
    fwd = forward_open_returns(panels, horizon=5)
    # t=0：T+1 开盘买入 -> T+6 开盘卖出
    expected = open_.iloc[6, 0] / open_.iloc[1, 0] - 1
    assert np.isclose(fwd.iloc[0, 0], expected, atol=1e-6)
    assert np.isnan(fwd.iloc[-5, 0])
    lab = cross_section_rank_label(fwd)
    row = lab.iloc[0].dropna()
    assert len(row) == 30
    assert row.max() <= 1.0 and row.min() >= -1.0


def test_nn_labels_do_not_change_when_future_prices_perturbed(bundle_and_ds):
    cfg, ds, bundle = bundle_and_ds
    panels = bundle.panels
    data = build_nn_data(bundle, ds, panels, cfg)
    cutoff = data.dates[-40]
    # 复制面板并扰动 cutoff 之后的 open 价格
    panels2 = {k: v.copy() for k, v in panels.items()}
    mask = panels2["open"].index > cutoff
    rng = np.random.default_rng(0)
    panels2["open"].loc[mask] = panels2["open"].loc[mask] * rng.uniform(0.5, 2.0, size=(int(mask.sum()), panels2["open"].shape[1]))
    data2 = build_nn_data(bundle, ds, panels2, cfg)
    safe = np.where(pd.Series(data.dates).apply(lambda d: True))[0]
    # 只比较标签可得日 <= cutoff 的日期（这些日期的未来收益窗口完全在 cutoff 之前）
    ok = np.array([i >= 0 and data.dates[i] <= cutoff for i in data.label_end_idx])
    assert ok.sum() > 10
    a = data.y[ok]
    b = data2.y[ok]
    m = np.isfinite(a) & np.isfinite(b)
    assert m.sum() > 0
    assert np.allclose(a[m], b[m], atol=1e-6), "截止日前的标签不应受未来价格影响"


def test_walk_forward_fold_embargo(bundle_and_ds):
    cfg, ds, bundle = bundle_and_ds
    data = build_nn_data(bundle, ds, bundle.panels, cfg)
    folds = make_folds(data, cfg)
    assert len(folds) >= 1
    bt_start = pd.Timestamp(cfg["backtest"]["start_date"])
    for f in folds:
        # 测试期起点之前所有训练标签必须已完全可得
        assert pd.Timestamp(f.max_label_end_fit) < f.test_start
        assert pd.Timestamp(f.max_label_end_val) < f.test_start
        # 拟合标签可得日早于验证段起始日（embargo）
        assert pd.Timestamp(f.max_label_end_fit) < data.dates[f.val_idx[0]]
        assert data.dates[f.test_idx[0]] >= bt_start
        assert len(f.fit_idx) >= 20


def test_walk_forward_mlp_is_causal_to_future_labels(bundle_and_ds):
    cfg, ds, bundle = bundle_and_ds
    data = build_nn_data(bundle, ds, bundle.panels, cfg)
    score1, folds1, diag = walk_forward_predict(data, cfg, model_kind="mlp")
    assert diag["torch_used"]
    assert len(folds1) >= 1
    f0 = folds1[0]
    t0 = pd.Timestamp(f0["test_start"])
    # 只有一个 fold 时，整个测试期起点 t0 之后的标签都改掉，不应影响 fold 0 的预测（训练只用 t0 之前已可得标签）
    data2 = build_nn_data(bundle, ds, bundle.panels, cfg)
    future = np.array(data2.label_end_idx >= 0) & (pd.Series(
        [data2.dates[i] if i >= 0 else pd.NaT for i in data2.label_end_idx]).to_numpy() >= np.datetime64(t0))
    data2.y[future] = 0.5
    score2, folds2, _ = walk_forward_predict(data2, cfg, model_kind="mlp")
    test_idx = folds2[0]["test_start"] if isinstance(folds2[0], dict) else None
    # 比较首个测试区间内的预测值（同一随机种子应完全一致）
    a = score1.loc[score1.index >= t0].iloc[:5].to_numpy()
    b = score2.loc[score2.index >= t0].iloc[:5].to_numpy()
    m = np.isfinite(a) & np.isfinite(b)
    assert m.sum() > 0
    assert np.allclose(a[m], b[m], atol=1e-6), "修改测试期未来标签不应改变测试期预测"


def test_portfolio_backtest_t_plus_1_and_causal_exposure(bundle_and_ds):
    cfg, ds, bundle = bundle_and_ds
    data = build_nn_data(bundle, ds, bundle.panels, cfg)
    score, _, _ = walk_forward_predict(data, cfg, model_kind="ridge")
    res = run_portfolio_backtest(score, bundle.eligible, bundle.panels, ds, cfg)
    assert res.equity.index[0] >= pd.Timestamp(cfg["portfolio"]["start_date"])
    if len(res.trades):
        assert (res.trades["fee"] > 0).all()
        assert pd.Timestamp(res.trades["date"].iloc[0]) > res.equity.index[0]
    # 指数趋势暴露是纯因果的：扰动未来不影响历史暴露
    dates = bundle.panels["close"].index
    idx = pd.Series(np.linspace(100, 120, len(dates)), index=dates)
    pf = {"trend_filter": {"enabled": True, "ma_window": 20, "bear_exposure": 0.5}}
    e1 = compute_exposure_series(dates, idx, pf)
    idx2 = idx.copy()
    idx2.iloc[len(dates) // 2:] = 1.0
    e2 = compute_exposure_series(dates, idx2, pf)
    cut = len(dates) // 2
    assert np.allclose(e1.iloc[:cut], e2.iloc[:cut])


def test_portfolio_buffer_reduces_turnover(bundle_and_ds):
    cfg, ds, bundle = bundle_and_ds
    score = bundle.composite
    cfg1 = load_config("configs/nn.yaml")
    cfg1["data"]["source"] = "synthetic"
    cfg1.update({k: cfg[k] for k in ["data", "backtest", "factors"]})
    cfg1["portfolio"] = dict(cfg["portfolio"])
    cfg1["portfolio"]["buffer_ratio"] = 1.0
    cfg1["portfolio"]["rebalance_days"] = 5
    r1 = run_portfolio_backtest(score, bundle.eligible, bundle.panels, ds, cfg1)
    cfg2 = {**cfg1, "portfolio": {**cfg1["portfolio"], "buffer_ratio": 2.0}}
    r2 = run_portfolio_backtest(score, bundle.eligible, bundle.panels, ds, cfg2)
    assert r2.metrics["annualized_turnover"] <= r1.metrics["annualized_turnover"] + 1e-6
