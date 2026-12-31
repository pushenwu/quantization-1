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


def test_investigation_cache_coverage(tmp_path):
    from ashare_quant.data.investigation import investigation_cache_covered

    inv = tmp_path / "investigation"
    inv.mkdir(parents=True)
    assert not investigation_cache_covered(tmp_path, "2015-06-01", "2026-12-25")
    (inv / "events.meta.json").write_text('{"coverage": "2015-06-01_2026-12-25"}', encoding="utf-8")
    assert investigation_cache_covered(tmp_path, "2016-01-01", "2025-12-31")
    assert not investigation_cache_covered(tmp_path, "2015-01-01", "2026-12-25")


def test_blacklist_event_before_window_still_blocks_early_dates():
    dates = pd.bdate_range("2023-12-25", "2024-03-01")
    ann = pd.Timestamp("2022-01-15")
    events = pd.DataFrame({
        "date": [ann], "code": ["600000"], "name": ["a"], "title": ["立案告知书"],
        "category": ["立案"], "url": [""], "event_type": ["investigation"],
    })
    mask = build_blacklist_mask(events, dates, ["600000"], cooldown_months=24)
    # 公告日 2022-01-15 的 24 个月冷却期覆盖 2023-12-25 起的前段（到 2024-01-15），之后解除
    assert mask.iloc[0, 0], "数据起点前公告且仍在冷却期内应被剔除"
    i_end = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp("2024-01-16"))))
    assert not mask.iloc[i_end:, 0].any()


def test_multi_horizon_features_and_labels(bundle_and_ds):
    cfg, ds, bundle = bundle_and_ds
    cfg2 = {**cfg, "nn": {**cfg["nn"], "label_horizons": [5, 10, 20], "add_rank_features": True, "add_market_features": True}}
    data = build_nn_data(bundle, ds, bundle.panels, cfg2)
    assert set(data.ys.keys()) == {5, 10, 20}
    assert data.meta["n_features"] == len(data.feature_names)
    assert any(n.startswith("rank_") for n in data.feature_names)
    assert any(n.startswith("mkt_") for n in data.feature_names)
    # 不同 horizon 的标签可得日不同，且都在数据末端之前
    for h in (5, 10, 20):
        le = data.label_end_idxs[h]
        valid = le[le >= 0]
        assert len(valid) > 10 and valid.max() < len(data.dates)
        assert (le[le >= 0] == np.arange(len(le))[le >= 0] + h + 1).all()


def test_portfolio_missing_trend_index_raises(bundle_and_ds):
    cfg, ds, bundle = bundle_and_ds
    cfg2 = {**cfg, "portfolio": {**cfg["portfolio"], "trend_filter": {"enabled": True, "index": "sh999999", "ma_window": 20, "bear_exposure": 0.5}}}
    with pytest.raises(ValueError):
        run_portfolio_backtest(bundle.composite, bundle.eligible, bundle.panels, ds, cfg2)


def test_portfolio_zero_exposure_holds_cash(bundle_and_ds):
    cfg, ds, bundle = bundle_and_ds
    dates = bundle.panels["close"].index
    # 构造一路下跌的指数，使 close < MA 恒成立
    idx = pd.Series(np.linspace(1000, 500, len(dates)), index=dates, name="close")
    ds2 = make_synthetic_dataset(cfg)
    ds2.indices = {"sh000300": pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": idx.values})}
    cfg2 = {**cfg, "portfolio": {**cfg["portfolio"],
                                 "min_exposure": 0.0,
                                 "trend_filter": {"enabled": True, "index": "sh000300", "ma_window": 20, "bear_exposure": 0.0},
                                 "vol_target": {"enabled": False}}}
    res = run_portfolio_backtest(bundle.composite, bundle.eligible, bundle.panels, ds2, cfg2)
    assert not len(res.holdings), "零目标仓位时不应保留持仓"
    assert float(res.equity.iloc[-1]) == pytest.approx(float(cfg2["portfolio"]["initial_capital"]), rel=1e-6)


def test_st_event_title_classification():
    from ashare_quant.data.st_events import classify_st_title

    assert classify_st_title("八菱科技：关于公司股票被实行其他风险警示的公告") == "impl"
    assert classify_st_title("*ST藏格：关于公司股票撤销退市风险警示的公告") == "remove"
    assert classify_st_title("*ST荣华：关于撤销公司股票退市风险警示并实施其他风险警示的公告") == "impl"
    assert classify_st_title("ST凯利：关于申请撤销其他风险警示的进展公告") == "other"
    assert classify_st_title("关于公司股票可能被实施退市风险警示的风险提示公告") == "other"


def test_investigation_scope_and_mask():
    from ashare_quant.data.investigation import classify_scope

    assert classify_scope("关于公司收到中国证监会立案告知书的公告") == "issuer"
    assert classify_scope("关于公司控股股东收到中国证监会立案告知书的公告") == "related"
    assert classify_scope("关于公司及实际控制人收到中国证监会立案告知书的公告") == "issuer"
    assert classify_scope("关于子公司收到行政处罚决定书的公告") == "related"

    dates = pd.bdate_range("2024-01-01", "2024-06-30")
    events = pd.DataFrame({
        "date": [pd.Timestamp("2024-02-01")],
        "code": ["600000"], "name": ["x"], "title": ["关于公司控股股东收到中国证监会立案告知书的公告"],
        "category": ["立案"], "url": [""], "event_type": ["investigation"], "scope": ["related"],
    })
    m1 = build_blacklist_mask(events, dates, ["600000"], cooldown_months=24)
    assert not m1.values.any(), "默认只剔除上市公司本体"
    m2 = build_blacklist_mask(events, dates, ["600000"], cooldown_months=24, include_related=True)
    assert m2.values.any()


def test_load_cached_st_panel_only_nonempty(tmp_path):
    from ashare_quant.data.pit import load_cached_st_panel

    st = tmp_path / "st"
    st.mkdir()
    pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "code": ["600000"] * 2,
                  "is_st": [False, True], "tradestatus": [1, 1]}).to_parquet(st / "600000.parquet", index=False)
    pd.DataFrame(columns=["date", "code", "is_st", "tradestatus"]).to_parquet(st / "600001.parquet", index=False)
    dates = pd.bdate_range("2024-01-02", periods=3)
    p = load_cached_st_panel(tmp_path, dates, ["600000", "600001"])
    assert p.loc[pd.Timestamp("2024-01-02"), "600000"] == 0.0
    assert p.loc[pd.Timestamp("2024-01-03"), "600000"] == 1.0
    assert p["600001"].isna().all()
