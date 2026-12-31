"""命令行入口：python -m ashare_quant factor|backtest|report|fetch|pipeline"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ashare_quant.config import load_config
from ashare_quant.data.pipeline import build_dataset
from ashare_quant.factors.registry import compute_factors
from ashare_quant.model.backtest import run_backtest
from ashare_quant.model.ic import factor_ic, ic_summary, quintile_returns, quintile_summary
from ashare_quant.model.report import (
    md_to_html,
    render_ic_markdown,
    render_report_markdown,
)
from ashare_quant.utils import setup_logging

IC_FACTORS = [
    "event_score", "event_earnings", "event_capital", "event_attention", "event_dividend",
    "vol_20", "vol_60", "vol_anomaly", "parkinson_20", "garman_klass_20", "downside_vol_20",
    "atr_ratio_14", "skew_20", "kurt_20", "max_drawdown_60", "amplitude_20",
    "volume_price_corr_20", "turnover_20", "turnover_spike", "amount_spike", "beta_60",
    "speed_1", "speed_3", "speed_5", "speed_10", "speed_20", "speed_accel",
    "close_pos_5", "intraday_strength_5", "close_position_5", "vwap_deviation_5",
    "ind_mom_5", "ind_mom_20", "rel_strength_20", "ind_amount_growth", "ind_turnover_20",
]


def _ensure_out(out: str | Path) -> Path:
    p = Path(out)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _board_snapshot(ths: pd.DataFrame, sort_desc: bool = True) -> pd.DataFrame:
    if ths is None or not len(ths):
        return pd.DataFrame()
    df = ths.copy()
    df["date"] = df["date"].astype(str)
    rows = []
    for board, g in df.groupby("board"):
        g = g.sort_values("date")
        if len(g) < 21:
            continue
        c = g["close"].astype(float)
        a = g["amount"].astype(float)
        rows.append({
            "board": board,
            "date": g["date"].iloc[-1],
            "mom_5": c.iloc[-1] / c.iloc[-6] - 1.0,
            "mom_20": c.iloc[-1] / c.iloc[-21] - 1.0,
            "amount_growth": a.tail(5).mean() / a.iloc[-21:-1].mean() - 1.0 if a.iloc[-21:-1].mean() > 0 else np.nan,
        })
    out = pd.DataFrame(rows)
    if len(out) and sort_desc:
        out = out.sort_values("mom_20", ascending=False).reset_index(drop=True)
    return out


def _ic_for_factor(name: str, f: pd.DataFrame, close, eligible, horizon: int, weight: float) -> tuple[dict, pd.DataFrame]:
    ic = factor_ic(f, close, eligible, horizon=horizon)
    s = ic_summary(ic)
    q = quintile_returns(f, close, eligible, horizon=horizon)
    qs = quintile_summary(q, horizon=horizon)
    row = {"factor": name, "weight": weight}
    row.update(s)
    row.update({k: v for k, v in qs.items() if k != "group_mean"})
    return row, q


def compute_ic_tables(cfg, dataset, bundle) -> tuple[list[dict], list[dict], pd.DataFrame]:
    horizon = int(cfg["factors"].get("ic_forward_days", 5))
    bt_start = pd.Timestamp(cfg["backtest"]["start_date"])
    bt_end = pd.Timestamp(cfg["backtest"]["end_date"])
    close_all = bundle.panels["close"]
    eval_mask = (close_all.index >= bt_start) & (close_all.index <= bt_end)
    close = close_all.loc[eval_mask]
    eligible = bundle.eligible.reindex(index=close.index)
    weights = cfg["factors"]["weights"]
    rows: list[dict] = []
    q_composite_rows: list[dict] = []
    quints: list[pd.DataFrame] = []

    def _slice(f: pd.DataFrame) -> pd.DataFrame:
        return f.reindex(index=close.index)

    for name in IC_FACTORS:
        if name not in bundle.factors:
            continue
        row, q = _ic_for_factor(name, _slice(bundle.factors[name]), close, eligible, horizon, float(weights.get(name, 0.0)))
        rows.append(row)
        quints.append(q.assign(factor=name) if len(q) else q)

    for fam, fpanel in bundle.families.items():
        row, q = _ic_for_factor(f"family_{fam}", _slice(fpanel), close, eligible, horizon, np.nan)
        row["label"] = f"因子族：{fam}"
        rows.append(row)

    comp_row, comp_q = _ic_for_factor("composite", _slice(bundle.composite), close, eligible, horizon, 1.0)
    rows.append(comp_row)
    if len(comp_q):
        q_composite_rows.append({"name": "综合打分", **quintile_summary(comp_q, horizon=horizon)})
        quints.append(comp_q.assign(factor="composite"))
    if "event_score" in bundle.families:
        q_ev = quintile_returns(_slice(bundle.families["event_score"]), close, eligible, horizon=horizon)
        if len(q_ev):
            q_composite_rows.append({"name": "事件因子", **quintile_summary(q_ev, horizon=horizon)})
            quints.append(q_ev.assign(factor="event_score"))
    qs = [q.reset_index() for q in quints if len(q)]
    q_all = pd.concat(qs, ignore_index=True) if qs else pd.DataFrame()
    return rows, q_composite_rows, q_all


def compute_robustness(cfg, bundle) -> list[dict]:
    """前后半段稳健性检查：把回测区间平分两段，比较综合/各因子族 RankIC 方向是否一致。"""
    horizon = int(cfg["factors"].get("ic_forward_days", 5))
    bt_start = pd.Timestamp(cfg["backtest"]["start_date"])
    bt_end = pd.Timestamp(cfg["backtest"]["end_date"])
    close_all = bundle.panels["close"]
    mask = (close_all.index >= bt_start) & (close_all.index <= bt_end)
    close = close_all.loc[mask]
    eligible = bundle.eligible.reindex(index=close.index)
    mid = close.index[len(close.index) // 2]
    panels = {"composite": bundle.composite}
    for fam, fp in bundle.families.items():
        panels[f"family_{fam}"] = fp
    rows = []
    for name, panel in panels.items():
        f = panel.reindex(index=close.index)
        ic = factor_ic(f, close, eligible, horizon=horizon)
        ic1, ic2 = ic[ic.index < mid], ic[ic.index >= mid]
        s1, s2 = ic_summary(ic1), ic_summary(ic2)
        rows.append({
            "name": name,
            "mid_date": mid.strftime("%Y-%m-%d"),
            "ic_first": s1.get("rank_ic_mean"),
            "icir_first": s1.get("icir"),
            "ic_second": s2.get("rank_ic_mean"),
            "icir_second": s2.get("icir"),
            "sign_consistent": bool(
                np.isfinite(s1.get("rank_ic_mean", np.nan)) and np.isfinite(s2.get("rank_ic_mean", np.nan))
                and np.sign(s1["rank_ic_mean"]) == np.sign(s2["rank_ic_mean"])
            ),
        })
    return rows


def cmd_fetch(args) -> None:
    cfg = load_config(args.config)
    if args.source:
        cfg["data"]["source"] = args.source
    ds = build_dataset(cfg, refresh=args.refresh)
    print(f"数据已就绪: bars={ds.bars.shape}, events={ds.events.shape}, "
          f"indices={list(ds.indices)}, ths_industry={ds.ths_industry.shape}, ths_concept={ds.ths_concept.shape}")
    print(json.dumps({k: v for k, v in ds.meta.items() if k != "failures"}, ensure_ascii=False, default=str))


def cmd_factor(args) -> None:
    cfg = load_config(args.config)
    if args.source:
        cfg["data"]["source"] = args.source
    out = _ensure_out(args.out)
    ds = build_dataset(cfg)
    t = time.time()
    bundle = compute_factors(cfg, ds, keep_panels=True)
    print(f"因子计算完成 {time.time() - t:.1f}s; factors={len(bundle.factors)}")
    ic_rows, q_comp, q_all = compute_ic_tables(cfg, ds, bundle)
    horizon = int(cfg["factors"].get("ic_forward_days", 5))
    md = render_ic_markdown(ic_rows, q_comp, f"因子 IC 检验报告（持有期 {horizon} 日）")
    (out / "ic_report.md").write_text(md, encoding="utf-8")
    (out / "ic_report.html").write_text(md_to_html(md, "因子 IC 检验报告"), encoding="utf-8")
    pd.DataFrame(ic_rows).to_csv(out / "ic_table.csv", index=False, encoding="utf-8-sig")
    if len(q_all):
        q_all.to_csv(out / "quintile_returns.csv", index=False, encoding="utf-8-sig")

    last_date = bundle.composite.index[-1]
    from ashare_quant.model.composite import top_candidates

    names = dict(zip(ds.stock_list["code"], ds.stock_list["name"]))
    top = top_candidates(bundle.composite, bundle.eligible, last_date, top_n=int(args.top_n or cfg["backtest"]["top_n"]), stock_names=names)
    top.to_csv(out / "top_candidates.csv", index=False, encoding="utf-8-sig")
    print(f"IC 报告已写入 {out / 'ic_report.md'}，最新信号日 {last_date.date()}，Top 候选 {len(top)} 只")


def _compute_board_snapshots(ds, cfg, panels=None):
    from ashare_quant.factors.sector import industry_snapshot_from_panels

    board = pd.DataFrame()
    if panels is not None:
        board = industry_snapshot_from_panels(panels, ds.industry_map)
    ths_board = _board_snapshot(ds.ths_industry) if ds.ths_industry is not None and len(ds.ths_industry) else pd.DataFrame()
    if (board is None or not len(board)) and len(ths_board):
        board = ths_board
    concept = _board_snapshot(ds.ths_concept) if ds.ths_concept is not None and len(ds.ths_concept) else pd.DataFrame()
    return board, concept, ths_board


def _run_full(cfg, out: Path, top_n: int | None = None):
    ds = build_dataset(cfg)
    t = time.time()
    bundle = compute_factors(cfg, ds, keep_panels=True)
    print(f"因子计算 {time.time() - t:.1f}s")
    ic_rows, q_comp, q_all = compute_ic_tables(cfg, ds, bundle)
    robustness = compute_robustness(cfg, bundle)
    horizon = int(cfg["factors"].get("ic_forward_days", 5))
    ic_md = render_ic_markdown(ic_rows, q_comp, f"因子 IC 检验报告（持有期 {horizon} 日）")
    (out / "ic_report.md").write_text(ic_md, encoding="utf-8")
    (out / "ic_report.html").write_text(md_to_html(ic_md, "因子 IC 检验报告"), encoding="utf-8")
    pd.DataFrame(ic_rows).to_csv(out / "ic_table.csv", index=False, encoding="utf-8-sig")
    if len(q_all):
        q_all.to_csv(out / "quintile_returns.csv", index=False, encoding="utf-8-sig")

    if top_n:
        cfg["backtest"]["top_n"] = int(top_n)
    res = run_backtest(bundle.composite, bundle.eligible, bundle.panels, ds, cfg)
    res.equity.to_csv(out / "equity_curve.csv", encoding="utf-8-sig")
    res.trades.to_csv(out / "trades.csv", index=False, encoding="utf-8-sig")
    res.holdings.to_csv(out / "holdings.csv", index=False, encoding="utf-8-sig")
    res.yearly.to_csv(out / "yearly_returns.csv", encoding="utf-8-sig")
    names = dict(zip(ds.stock_list["code"], ds.stock_list["name"]))
    res.top_latest["name"] = res.top_latest["code"].map(names).fillna("")
    res.top_latest.to_csv(out / "top_candidates.csv", index=False, encoding="utf-8-sig")

    board, concept, ths_board = _compute_board_snapshots(ds, cfg, panels=bundle.panels)
    if len(board):
        board.to_csv(out / "board_industry_snapshot.csv", index=False, encoding="utf-8-sig")
    if len(ths_board):
        ths_board.to_csv(out / "board_ths_industry_snapshot.csv", index=False, encoding="utf-8-sig")
    if len(concept):
        concept.to_csv(out / "board_concept_snapshot.csv", index=False, encoding="utf-8-sig")
    breadth_snap = {}
    if bundle.breadth is not None and len(bundle.breadth):
        last = bundle.breadth.iloc[-1]
        breadth_snap = {k: float(last[k]) for k in ["advance", "decline", "advance_ratio", "limit_up", "limit_up_ratio", "total_amount"]}

    meta = dict(ds.meta)
    meta["n_bars"] = int(len(ds.bars))
    meta["events_rows"] = int(len(ds.events)) if ds.events is not None else 0
    meta["industry_rows"] = int(len(ds.industry_map)) if ds.industry_map is not None else 0
    meta["backtest_date"] = res.params["end_date"]

    payload = {
        "metrics": res.metrics,
        "benchmark_metrics": res.benchmark_metrics,
        "params": res.params,
        "yearly": {str(k): float(v) for k, v in res.yearly["return"].items()},
        "meta": meta,
        "breadth_snapshot": breadth_snap,
        "quintile_composite": q_comp[0] if q_comp else None,
        "robustness": robustness,
        "config": cfg,
    }
    (out / "run_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    ds_md = None
    ds_doc = Path("docs/data_sources.md")
    if ds_doc.exists():
        ds_md = ds_doc.read_text(encoding="utf-8")
    md = render_report_markdown(
        res, ic_rows, q_comp[0] if q_comp else None, meta, cfg,
        board_snapshot=board if len(board) else None,
        concept_snapshot=concept if len(concept) else None,
        breadth_snapshot=breadth_snap or None,
        holdings_names=names,
        data_sources_md=ds_md,
        robustness=robustness,
    )
    (out / "backtest_report.md").write_text(md, encoding="utf-8")
    (out / "backtest_report.html").write_text(md_to_html(md, "A股多因子回测报告"), encoding="utf-8")
    return res, bundle, ds, payload


def cmd_backtest(args) -> None:
    cfg = load_config(args.config)
    if args.source:
        cfg["data"]["source"] = args.source
    out = _ensure_out(args.out)
    res, _, _, _ = _run_full(cfg, out, top_n=args.top_n)
    m = res.metrics
    print(f"回测完成: 年化 {m.get('annualized_return', 0)*100:.2f}% | 回撤 {m.get('max_drawdown', 0)*100:.2f}% | "
          f"夏普 {m.get('sharpe', 0):.2f}")
    print(f"报告: {out / 'backtest_report.md'}")


def _rebuild_report_from_artifacts(cfg, out: Path) -> None:
    """用已落盘的回测/IC 产物重新渲染报告，不重算数据与回测。"""
    payload = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    ic_path = out / "ic_table.csv"
    ic_rows: list[dict] = []
    if ic_path.exists():
        ic_df = pd.read_csv(ic_path)
        ic_rows = [
            {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}
            for r in ic_df.to_dict("records")
        ]
        for r in ic_rows:
            if r.get("weight") == 0.0 and r.get("factor", "").startswith("family_"):
                r["weight"] = None
    top = pd.read_csv(out / "top_candidates.csv", dtype={"code": str}) if (out / "top_candidates.csv").exists() else pd.DataFrame()
    yearly = pd.DataFrame({"return": pd.Series(payload.get("yearly", {}), dtype=float)})
    try:
        yearly.index = yearly.index.astype(int)
    except Exception:  # noqa: BLE001
        pass
    r = argparse.Namespace(
        params=payload["params"],
        metrics=payload["metrics"],
        benchmark_metrics=payload.get("benchmark_metrics", {}),
        yearly=yearly,
        top_latest=top,
    )
    board = pd.read_csv(out / "board_industry_snapshot.csv") if (out / "board_industry_snapshot.csv").exists() else None
    concept = pd.read_csv(out / "board_concept_snapshot.csv") if (out / "board_concept_snapshot.csv").exists() else None
    ds_md = None
    ds_doc = Path("docs/data_sources.md")
    if ds_doc.exists():
        ds_md = ds_doc.read_text(encoding="utf-8")
    saved_cfg = payload.get("config") or cfg
    qc = payload.get("quintile_composite")
    if isinstance(qc, dict) and isinstance(qc.get("group_mean"), dict):
        qc = dict(qc)
        qc["group_mean"] = {int(k): v for k, v in qc["group_mean"].items()}
    md = render_report_markdown(
        r, ic_rows, qc, payload.get("meta", {}), saved_cfg,
        board_snapshot=board if board is not None and len(board) else None,
        concept_snapshot=concept if concept is not None and len(concept) else None,
        breadth_snapshot=payload.get("breadth_snapshot") or None,
        data_sources_md=ds_md,
        robustness=payload.get("robustness"),
    )
    (out / "backtest_report.md").write_text(md, encoding="utf-8")
    (out / "backtest_report.html").write_text(md_to_html(md, "A股多因子回测报告"), encoding="utf-8")
    horizon = int(saved_cfg["factors"].get("ic_forward_days", 5))
    ic_md = render_ic_markdown(ic_rows, [qc] if qc else [], f"因子 IC 检验报告（持有期 {horizon} 日）")
    (out / "ic_report.md").write_text(ic_md, encoding="utf-8")
    (out / "ic_report.html").write_text(md_to_html(ic_md, "因子 IC 检验报告"), encoding="utf-8")


def cmd_report(args) -> None:
    cfg = load_config(args.config)
    if args.source:
        cfg["data"]["source"] = args.source
    out = _ensure_out(args.out)
    existing = out / "run_summary.json"
    if not existing.exists() or args.force:
        res, _, _, _ = _run_full(cfg, out)
        print(f"已在 {out} 生成报告（年化 {res.metrics.get('annualized_return', 0)*100:.2f}%）")
        return
    _rebuild_report_from_artifacts(cfg, out)
    payload = json.loads(existing.read_text(encoding="utf-8"))
    print(f"已从保存的结果重建报告: {out / 'backtest_report.md'}（{payload['params']['start_date']} ~ {payload['params']['end_date']}）")


def cmd_pipeline(args) -> None:
    cfg = load_config(args.config)
    if args.source:
        cfg["data"]["source"] = args.source
    out = _ensure_out(args.out)
    res, _, _, _ = _run_full(cfg, out, top_n=args.top_n)
    print(f"pipeline 完成: 年化 {res.metrics.get('annualized_return', 0)*100:.2f}%, 报告 {out / 'backtest_report.md'}")


def _score_ic_summary(score: pd.DataFrame, data, start, end) -> dict:
    """测试期逐日 RankIC（score 对 T+1 开盘 → T+1+h 开盘收益）。"""
    from ashare_quant.ml.walkforward import spearman

    dates = data.dates
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    sv = score.reindex(index=dates, columns=data.codes).to_numpy(dtype="float64")
    ics = []
    for t in np.where(mask)[0]:
        m = data.elig[t] & np.isfinite(sv[t]) & np.isfinite(data.fwd_ret[t])
        if m.sum() >= 30:
            ic = spearman(sv[t][m], data.fwd_ret[t][m].astype(float))
            if np.isfinite(ic):
                ics.append(ic)
    arr = np.asarray(ics, dtype=float)
    if not len(arr):
        return {"n_days": 0, "rank_ic_mean": np.nan, "rank_ic_std": np.nan, "icir": np.nan, "t_stat": np.nan, "positive_rate": np.nan}
    mean, std = float(arr.mean()), float(arr.std(ddof=1))
    icir = mean / std if std > 0 else np.nan
    return {
        "n_days": int(len(arr)),
        "rank_ic_mean": mean,
        "rank_ic_std": std,
        "icir": icir,
        "t_stat": float(icir * np.sqrt(len(arr))) if np.isfinite(icir) else np.nan,
        "positive_rate": float((arr > 0).mean()),
    }


def cmd_fetch_investigation(args) -> None:
    cfg = load_config(args.config)
    from ashare_quant.data.investigation import fetch_investigation_events

    dc = cfg["data"]
    cache_dir = Path(dc["cache_dir"])
    # 多取 36 个月历史，保证回测起点时仍在冷却期内的公告也被纳入
    fetch_start = (pd.Timestamp(dc["start_date"]) - pd.DateOffset(months=36)).strftime("%Y-%m-%d")
    ev = fetch_investigation_events(cache_dir, fetch_start, dc["end_date"], workers=int(dc.get("workers", 8)), refresh=args.refresh)
    out = cache_dir / "investigation" / "events.parquet"
    ev.to_parquet(out, index=False)
    print(f"立案/处罚公告事件: {len(ev)} 条，写入 {out}")
    if len(ev):
        print(ev["event_type"].value_counts().to_dict())


def _build_result_analysis(res, ic_rows, ablation_rows, yearly_map) -> str:
    m = res.metrics
    ann = m.get("annualized_return", np.nan)
    mdd = m.get("max_drawdown", np.nan)
    ok_ret = np.isfinite(ann) and ann > 0.08
    ok_dd = np.isfinite(mdd) and mdd > -0.25
    nn_ic = next((r for r in ic_rows if r["score"] == "nn_ensemble"), {})
    lin_ic = next((r for r in ic_rows if r["score"] == "linear_composite"), {})
    lines = [
        f"样本外结论：最大回撤 {_fmt_pct(mdd)}（{'达到' if ok_dd else '未达到'} <25% 目标），"
        f"年化收益 {_fmt_pct(ann)}（{'达到' if ok_ret else '未达到'} >8% 目标）。",
        f"- 打分有效性：NN 集成测试期 RankIC {_fmt_num(nn_ic.get('rank_ic_mean'), 4)}"
        f"（ICIR {_fmt_num(nn_ic.get('icir'), 3)}），线性合成对照 RankIC {_fmt_num(lin_ic.get('rank_ic_mean'), 4)}"
        f"（ICIR {_fmt_num(lin_ic.get('icir'), 3)}）。",
        f"- 组合表现：年化波动 {_fmt_pct(m.get('annualized_volatility'))}，夏普 {_fmt_num(m.get('sharpe'), 3)}，"
        f"年换手 {_fmt_num(m.get('annualized_turnover'), 2)} 倍，平均仓位 {_fmt_num(m.get('avg_exposure'), 2)}；"
        f"分年收益 " + "、".join(f"{y} {v * 100:.2f}%" for y, v in yearly_map.items()) + "。",
        "- 本结果为预设配置的 walk-forward 样本外结果（迭代二：长历史 + 多尺度/多种子集成 + ST/立案 PIT 修复后重跑），"
        "未依据测试期表现调参；若未达标，需在新的独立样本或前置冻结的参数上继续研究，而不是在测试集上回退调参。",
    ]
    return "\n".join(lines)


def cmd_nn(args) -> None:
    from ashare_quant.ml.dataset import build_nn_data
    from ashare_quant.ml.walkforward import cross_section_pct_rank, walk_forward_ensemble
    from ashare_quant.model.nn_report import render_nn_report_markdown
    from ashare_quant.model.portfolio import run_portfolio_backtest

    cfg = load_config(args.config)
    if args.source:
        cfg["data"]["source"] = args.source
    out = _ensure_out(args.out)
    t0 = time.time()
    ds = build_dataset(cfg)
    bundle = compute_factors(cfg, ds, keep_panels=True)
    panels = bundle.panels
    print(f"数据与因子就绪 {time.time() - t0:.1f}s；可交易股票池 {bundle.eligible.shape}")

    data = build_nn_data(bundle, ds, panels, cfg)
    horizons = list(data.meta.get("label_horizons", [data.primary_horizon]))
    seeds = list(cfg["nn"].get("seeds", [int(cfg["nn"].get("seed", 42))]))
    print(f"NN 样本: dates={len(data.dates)} codes={len(data.codes)} features={len(data.feature_names)} "
          f"horizons={horizons} seeds={seeds} eligible/day={data.elig.sum(axis=1).mean():.0f}")

    nn_score, nn_models, nn_folds, diag = walk_forward_ensemble(data, cfg, "mlp", horizons=horizons, seeds=seeds)
    ridge_score, ridge_models, ridge_folds, _ = walk_forward_ensemble(
        data, cfg, "ridge", horizons=horizons, seeds=[seeds[0]]
    )
    folds_df = pd.DataFrame(nn_folds + ridge_folds)

    # 仅使用主 horizon（5 日）的种子平均作为单尺度消融对照
    h0 = int(data.primary_horizon)
    h0_models = [cross_section_pct_rank(sc) for k, sc in nn_models.items() if f"_h{h0}_" in k]
    if h0_models:
        h0_sum = sum(m.fillna(0.0) for m in h0_models)
        h0_valid = sum(m.notna() for m in h0_models) > 0
        nn_h0_score = (h0_sum / float(len(h0_models))).where(h0_valid, np.nan)
    else:
        nn_h0_score = nn_score

    cache_pred = Path(cfg["data"]["cache_dir"]) / "nn"
    cache_pred.mkdir(parents=True, exist_ok=True)
    nn_score.to_parquet(cache_pred / "nn_score.parquet")
    ridge_score.to_parquet(cache_pred / "ridge_score.parquet")
    nn_h0_score.astype("float32").to_parquet(cache_pred / f"nn_h{h0}_score.parquet")

    bt = cfg["backtest"]
    eval_start, eval_end = bt["start_date"], bt["end_date"]
    ic_rows = []
    for name, sc in [("nn_ensemble", nn_score), (f"nn_h{h0}", nn_h0_score),
                     ("ridge_ensemble", ridge_score), ("linear_composite", bundle.composite)]:
        row = {"score": name}
        row.update(_score_ic_summary(sc, data, eval_start, eval_end))
        ic_rows.append(row)
    ic_df = pd.DataFrame(ic_rows)

    results = {}
    ablation_rows = []
    for name, sc in [("nn_ensemble", nn_score), (f"nn_h{h0}", nn_h0_score),
                     ("ridge_ensemble", ridge_score), ("linear_composite", bundle.composite)]:
        res = run_portfolio_backtest(sc, bundle.eligible, panels, ds, cfg)
        results[name] = res
        b300 = res.benchmark_metrics.get("sh000300", {})
        ic_row = next(r for r in ic_rows if r["score"] == name)
        ablation_rows.append({
            "模型": name,
            "RankIC(h)": _fmt_num(ic_row.get("rank_ic_mean"), 4),
            "ICIR": _fmt_num(ic_row.get("icir"), 3),
            "年化收益": _fmt_pct(res.metrics.get("annualized_return")),
            "最大回撤": _fmt_pct(res.metrics.get("max_drawdown")),
            "夏普": _fmt_num(res.metrics.get("sharpe"), 3),
            "年换手": _fmt_num(res.metrics.get("annualized_turnover"), 2),
            "超额vs300": _fmt_pct(b300.get("excess_annualized_return")),
        })
    ablation_df = pd.DataFrame(ablation_rows)
    res = results["nn_ensemble"]
    res.exposures.to_csv(out / "nn_exposures.csv", index=False, encoding="utf-8-sig")
    res.equity.to_csv(out / "nn_equity.csv", encoding="utf-8-sig")
    res.trades.to_csv(out / "nn_trades.csv", index=False, encoding="utf-8-sig")
    res.holdings.to_csv(out / "nn_holdings.csv", index=False, encoding="utf-8-sig")
    res.yearly.to_csv(out / "nn_yearly_returns.csv", encoding="utf-8-sig")
    res.top_latest.to_csv(out / "nn_top_candidates.csv", index=False, encoding="utf-8-sig")
    folds_df.to_csv(out / "nn_folds.csv", index=False, encoding="utf-8-sig")
    ic_df.to_csv(out / "nn_ic_table.csv", index=False, encoding="utf-8-sig")
    ablation_df.to_csv(out / "nn_ablation.csv", index=False, encoding="utf-8-sig")

    # 成本敏感性：同一份样本外打分，只改变费率/滑点倍数
    cost_rows = []
    for mult in [0.0, 0.5, 1.0, 1.5, 2.0]:
        cfg_c = copy.deepcopy(cfg)
        pt = cfg_c.setdefault("portfolio", {})
        for k in ("commission", "stamp_tax", "slippage"):
            base = float(pt.get(k, cfg_c["backtest"].get(k, 0.0)))
            pt[k] = base * mult
        pt["min_commission"] = float(pt.get("min_commission", cfg_c["backtest"].get("min_commission", 5.0))) * mult
        rc = run_portfolio_backtest(nn_score, bundle.eligible, panels, ds, cfg_c)
        cost_rows.append({
            "成本倍数": mult,
            "年化收益": _fmt_pct(rc.metrics.get("annualized_return")),
            "最大回撤": _fmt_pct(rc.metrics.get("max_drawdown")),
            "夏普": _fmt_num(rc.metrics.get("sharpe"), 3),
            "年换手": _fmt_num(rc.metrics.get("annualized_turnover"), 2),
        })
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(out / "nn_cost_sensitivity.csv", index=False, encoding="utf-8-sig")

    names = dict(zip(ds.stock_list["code"], ds.stock_list["name"]))
    holdings = res.holdings.copy()
    if len(holdings):
        holdings["name"] = holdings["code"].map(names).fillna("")
    top_c = res.top_latest.copy()
    if len(top_c):
        top_c["name"] = top_c["code"].map(names).fillna("")

    target = {"annualized_return": 0.08, "max_drawdown": -0.25}
    achieved = {
        "return": bool(np.isfinite(res.metrics.get("annualized_return")) and res.metrics["annualized_return"] > 0.08),
        "drawdown": bool(np.isfinite(res.metrics.get("max_drawdown")) and res.metrics["max_drawdown"] > -0.25),
    }
    achieved["both"] = bool(achieved["return"] and achieved["drawdown"])

    yearly_map = {str(k): float(v) for k, v in res.yearly["return"].items()}
    from ashare_quant.data.investigation import investigation_stats

    inv_stats = investigation_stats(
        getattr(ds, "investigation_events", None), bundle.eligible.index,
        list(bundle.eligible.columns), cfg["data"].get("universe", {}),
    )
    st_daily = getattr(ds, "st_daily", None)
    universe_stats = {
        "st_mode": ds.meta.get("st_mode"),
        "st_ratio": float(st_daily.values.mean()) if st_daily is not None and st_daily.size else 0.0,
        "st_stats": ds.meta.get("st_stats", {}),
        "investigation": inv_stats,
    }
    summary = {
        "metrics": res.metrics,
        "benchmark_metrics": res.benchmark_metrics,
        "params": res.params,
        "yearly": yearly_map,
        "target": target,
        "achieved": achieved,
        "nn_meta": data.meta,
        "nn_diag": diag,
        "nn_cfg": cfg.get("nn", {}),
        "portfolio_cfg": {**cfg.get("portfolio", {}), "hidden": cfg.get("nn", {}).get("hidden", [128, 64])},
        "universe_cfg": cfg["data"].get("universe", {}),
        "universe_stats": universe_stats,
        "tuning_notes": cfg.get("nn", {}).get("tuning_notes", ""),
        "risks": cfg.get("nn", {}).get("risks", ""),
        "result_analysis": _build_result_analysis(res, ic_rows, ablation_rows, yearly_map),
        "validation_notes": cfg.get("nn", {}).get("validation_notes", ""),
        "folds": nn_folds + ridge_folds,
        "ic": ic_rows,
        "ablation": ablation_rows,
        "cost_sensitivity": cost_rows,
        "meta": {k: v for k, v in ds.meta.items() if k != "failures"},
    }
    (out / "nn_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    ds_md = None
    ds_doc = Path("docs/data_sources.md")
    if ds_doc.exists():
        ds_md = ds_doc.read_text(encoding="utf-8")
    md = render_nn_report_markdown(
        summary, folds_df, ablation_df, ic_df,
        holdings=holdings if len(holdings) else None,
        top_candidates=top_c if len(top_c) else None,
        data_sources_md=ds_md,
        cost_df=cost_df,
    )
    (out / "nn_report.md").write_text(md, encoding="utf-8")
    (out / "nn_report.html").write_text(md_to_html(md, "神经网络选股模型报告"), encoding="utf-8")
    m = res.metrics
    print(f"NN 回测完成: 年化 {m.get('annualized_return', 0)*100:.2f}% | 回撤 {m.get('max_drawdown', 0)*100:.2f}% | "
          f"夏普 {m.get('sharpe', 0):.2f} | 换手 {m.get('annualized_turnover', 0):.1f}x | 报告 {out / 'nn_report.md'}")


def _fmt_pct(v) -> str:
    try:
        f = float(v)
        if f != f:
            return "—"
        return f"{f * 100:.2f}%"
    except Exception:  # noqa: BLE001
        return "—"


def _fmt_num(v, d=3) -> str:
    try:
        f = float(v)
        if f != f:
            return "—"
        return f"{f:.{d}f}"
    except Exception:  # noqa: BLE001
        return "—"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="A 股多因子量化选股模型")
    sub = p.add_subparsers(dest="command", required=True)

    for name in ["factor", "backtest", "report", "fetch", "pipeline", "nn", "fetch-investigation"]:
        sp = sub.add_parser(name)
        sp.add_argument("--config", default="configs/default.yaml")
        sp.add_argument("--source", default=None, help="akshare | synthetic")
        if name not in ("fetch", "fetch-investigation"):
            sp.add_argument("--out", default="reports")
        if name in ("factor", "backtest", "pipeline"):
            sp.add_argument("--top-n", type=int, default=None)
        if name in ("fetch", "fetch-investigation"):
            sp.add_argument("--refresh", action="store_true")
        if name == "report":
            sp.add_argument("--force", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    setup_logging(True)
    parser = build_parser()
    args = parser.parse_args(argv)
    {"fetch": cmd_fetch, "factor": cmd_factor, "backtest": cmd_backtest,
     "report": cmd_report, "pipeline": cmd_pipeline, "nn": cmd_nn,
     "fetch-investigation": cmd_fetch_investigation}[args.command](args)


if __name__ == "__main__":
    main()
