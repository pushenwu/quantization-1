"""命令行入口：python -m ashare_quant factor|backtest|report|fetch|pipeline"""
from __future__ import annotations

import argparse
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
    close = bundle.panels["close"]
    eligible = bundle.eligible
    weights = cfg["factors"]["weights"]
    rows: list[dict] = []
    q_composite_rows: list[dict] = []
    quints: list[pd.DataFrame] = []

    for name in IC_FACTORS:
        if name not in bundle.factors:
            continue
        row, q = _ic_for_factor(name, bundle.factors[name], close, eligible, horizon, float(weights.get(name, 0.0)))
        rows.append(row)
        quints.append(q.assign(factor=name) if len(q) else q)

    for fam, fpanel in bundle.families.items():
        row, q = _ic_for_factor(f"family_{fam}", fpanel, close, eligible, horizon, np.nan)
        row["label"] = f"因子族：{fam}"
        rows.append(row)

    comp_row, comp_q = _ic_for_factor("composite", bundle.composite, close, eligible, horizon, 1.0)
    rows.append(comp_row)
    if len(comp_q):
        q_composite_rows.append({"name": "综合打分", **quintile_summary(comp_q, horizon=horizon)})
        quints.append(comp_q.assign(factor="composite"))
    if "event_score" in bundle.families:
        q_ev = quintile_returns(bundle.families["event_score"], close, eligible, horizon=horizon)
        if len(q_ev):
            q_composite_rows.append({"name": "事件因子", **quintile_summary(q_ev, horizon=horizon)})
            quints.append(q_ev.assign(factor="event_score"))
    q_all = pd.concat([q for q in quints if len(q)], ignore_index=True) if any(len(q) for q in quints) else pd.DataFrame()
    return rows, q_composite_rows, q_all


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
    payload = json.loads(existing.read_text(encoding="utf-8"))
    print(f"已存在运行结果: {out / 'backtest_report.md'}（参数: {payload['params']['start_date']} ~ {payload['params']['end_date']}）")
    print("如需重算请加 --force")


def cmd_pipeline(args) -> None:
    cfg = load_config(args.config)
    if args.source:
        cfg["data"]["source"] = args.source
    if args.source == "synthetic":
        cfg["data"]["start_date"] = "2024-01-01"
        cfg["data"]["end_date"] = "2026-12-26"
        cfg["backtest"]["start_date"] = "2025-06-01"
        cfg["backtest"]["warmup_start"] = "2024-10-01"
    out = _ensure_out(args.out)
    res, _, _, _ = _run_full(cfg, out, top_n=args.top_n)
    print(f"pipeline 完成: 年化 {res.metrics.get('annualized_return', 0)*100:.2f}%, 报告 {out / 'backtest_report.md'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="A 股多因子量化选股模型")
    sub = p.add_subparsers(dest="command", required=True)

    for name in ["factor", "backtest", "report", "fetch", "pipeline"]:
        sp = sub.add_parser(name)
        sp.add_argument("--config", default="configs/default.yaml")
        sp.add_argument("--source", default=None, help="akshare | synthetic")
        if name != "fetch":
            sp.add_argument("--out", default="reports")
        if name in ("factor", "backtest", "pipeline"):
            sp.add_argument("--top-n", type=int, default=None)
        if name == "fetch":
            sp.add_argument("--refresh", action="store_true")
        if name == "report":
            sp.add_argument("--force", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    setup_logging(True)
    parser = build_parser()
    args = parser.parse_args(argv)
    {"fetch": cmd_fetch, "factor": cmd_factor, "backtest": cmd_backtest,
     "report": cmd_report, "pipeline": cmd_pipeline}[args.command](args)


if __name__ == "__main__":
    main()
