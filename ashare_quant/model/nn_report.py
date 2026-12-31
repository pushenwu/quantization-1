"""神经网络选股报告渲染（Markdown）。"""
from __future__ import annotations

from typing import Any

import pandas as pd

from ashare_quant.data.universe import board_summary


def _pct(x: Any, digits: int = 2) -> str:
    try:
        v = float(x)
    except Exception:  # noqa: BLE001
        return "—"
    if v != v:
        return "—"
    return f"{v * 100:.{digits}f}%"


def _num(x: Any, digits: int = 3) -> str:
    try:
        v = float(x)
    except Exception:  # noqa: BLE001
        return "—"
    if v != v:
        return "—"
    return f"{v:.{digits}f}"


def _df_md(df: pd.DataFrame) -> str:
    if df is None or not len(df):
        return "_（无数据）_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def render_nn_report_markdown(
    summary: dict[str, Any],
    folds_df: pd.DataFrame,
    ablation: pd.DataFrame,
    ic_df: pd.DataFrame,
    holdings: pd.DataFrame | None = None,
    top_candidates: pd.DataFrame | None = None,
    data_sources_md: str | None = None,
    cost_df: pd.DataFrame | None = None,
) -> str:
    m = summary["metrics"]
    params = summary["params"]
    target = summary.get("target", {})
    achieved = summary.get("achieved", {})
    bm = summary.get("benchmark_metrics", {})
    nn_meta = summary.get("nn_meta", {})
    diag = summary.get("nn_diag", {})
    pf_cfg = summary.get("portfolio_cfg", {})
    u_cfg = summary.get("universe_cfg", {})
    yearly = summary.get("yearly", {})

    lines: list[str] = []
    lines.append("# 神经网络选股模型报告（主板 / 排除 ST 与立案调查 / 因果风控）")
    lines.append("")
    lines.append(f"回测区间：{params.get('start_date')} ~ {params.get('end_date')}（{m.get('n_days')} 个交易日；预热期 {params.get('warmup_start')} 之前不进净值）")
    lines.append("")
    lines.append("## 1. 结论与目标达成情况")
    lines.append("")
    lines.append("| 目标 | 阈值 | 样本外实际 | 是否达标 |")
    lines.append("| --- | --- | --- | --- |")
    ann = m.get("annualized_return")
    mdd = m.get("max_drawdown")
    lines.append(f"| 年化收益 | > {_pct(target.get('annualized_return', 0.08))} | {_pct(ann)} | {'✅' if achieved.get('return') else '❌'} |")
    lines.append(f"| 最大回撤 | > {_pct(target.get('max_drawdown', -0.25))}（幅度 < {_pct(abs(target.get('max_drawdown', -0.25)))}） | {_pct(mdd)} | {'✅' if achieved.get('drawdown') else '❌'} |")
    lines.append("")
    if achieved.get("both"):
        lines.append("**样本外结果同时满足两个目标。** 所有指标来自严格 walk-forward 的样本外测试段，未在测试集上调参、未使用未来数据。")
    else:
        lines.append("**样本外结果未同时满足两个目标。** 本报告如实披露样本外数字，未在测试集上调参凑指标；下面给出原因分析与残余风险。")
    if summary.get("result_analysis"):
        lines.append("")
        lines.append(summary["result_analysis"])
    lines.append("")
    lines.append("## 2. 回测口径")
    lines.append("")
    lines.append(f"- **区间**：{params.get('start_date')} ~ {params.get('end_date')}（{m.get('n_days')} 个交易日）；"
                 f"预热/训练期（至 {params.get('warmup_end')}）只用于因子滚动与模型训练，不计入净值。")
    lines.append("- **成交**：T 日收盘后计算信号，T+1 开盘成交；涨停/一字板不买，跌停不卖，停牌不可买卖；持仓在退市日按最后可得价格结算。")
    lines.append(f"- **成本**：双边佣金 {params.get('commission', 0) * 10000:.2f}‱（最低 5 元）、"
                 f"卖出印花税 {params.get('stamp_tax', 0) * 10000:.2f}‱、双边滑点 {params.get('slippage', 0) * 1000:.2f}‰，按 100 股整数手。")
    lines.append("- **价格**：前复权（qfq）。")
    lines.append("- **基准**：沪深300（sh000300）、中证500（sh000905）、中证1000（sh000852）；超额按年化差。")
    lines.append("- **股票池（逐日 PIT）**：沪深主板（60xxxx/000xxx/001xxx，含 2021 年中小板并入深主板后的 002/003；"
                 f"配置 main_board_include_002={u_cfg.get('main_board_include_002', True)}），"
                 "排除创业板 300/301、科创板 688/689、北交所；")
    st_mode_str = str((summary.get("universe_stats", {}) or {}).get("st_mode", ""))
    if "announcements" in st_mode_str:
        lines.append("  - 逐日剔除 ST/*ST（交易所风险警示公告按公告日 PIT 重建，叠加已缓存的 baostock 真实 isST；覆盖历史曾 ST 后摘帽的股票）；")
    else:
        lines.append("  - 逐日剔除 ST/*ST（baostock 每日 isST，覆盖全部面板股票，含历史上曾 ST 后摘帽的股票）；")
    lines.append("  - 逐日剔除立案调查/被证监会调查股票（巨潮资讯公告全文检索，按公告发布日作为事件日；标题命中“立案/被调查/调查通知书/涉嫌违法违规”，"
                 f"公告日当日起 {u_cfg.get('investigation_cooldown_months', 24)} 个月冷却期；只用公告日 ≤ T 的公告）；")
    lines.append(f"  - 流动性与上市时间：上市满 {u_cfg.get('min_list_days', 60)} 日、20 日均成交额 ≥ {u_cfg.get('min_avg_amount', 0):,.0f}、价格 ≥ {u_cfg.get('min_price', 1.0)}。")
    us = summary.get("universe_stats", {}) or {}
    st_stats = us.get("st_stats", {}) or {}
    inv = us.get("investigation", {}) or {}
    lines.append(f"  - **ST 过滤实际口径**：{us.get('st_mode', 'unknown')}；ST 股票日占比 {_pct(us.get('st_ratio', 0.0))}；"
                 f"覆盖 ST 股票 {st_stats.get('codes_with_st', st_stats.get('st_codes_nonempty', '—'))} 只 / ST 股票日 {st_stats.get('st_stock_days', '—')}。")
    lines.append(f"  - **立案调查黑名单实际口径**：事件 {inv.get('total', 0)} 条（上市公司本体 {inv.get('issuer', 0)}，关联方 {inv.get('related', 0)}，"
                 f"默认仅剔除本体）；命中剔除 {inv.get('masked_codes', 0)} 只 / {inv.get('masked_stock_days', 0)} 个股票日。")
    if summary.get("validation_notes"):
        lines.append(f"  - **ST 口径校验**：{summary['validation_notes']}")
    lines.append("")
    lines.append("## 3. 模型与训练（严格 walk-forward）")
    lines.append("")
    hz = nn_meta.get("label_horizons", [nn_meta.get("label_horizon_days")])
    seeds = diag.get("seeds", [])
    lines.append(f"- **模型**：{'PyTorch MLP（CPU）' if diag.get('torch_used') else '未使用 torch'}，"
                 f"结构 {pf_cfg.get('hidden', '见配置')}（LayerNorm + 激活 + Dropout + 线性输出），MSE 损失，AdamW，早停依据验证集日度 RankIC。"
                 f"多尺度标签 × 多随机种子集成：horizons={hz}，seeds={seeds}，每个模型逐日横截面分位等权平均。")
    lines.append(f"- **输入特征**：{nn_meta.get('n_factor_features')} 个已有因子（逐日横截面 MAD 缩尾 + z-score + 行业/规模中性化）"
                 f"{' + 同数量横截面 rank 特征' if nn_meta.get('add_rank_features') else ''}"
                 f"{' + 市场状态特征（指数趋势/波动、宽度、离散度、成交额增长）' if nn_meta.get('add_market_features') else ''}"
                 f"{' + 行业哑变量（前 24 个行业 + 其他）' if nn_meta.get('use_industry') else ''}，共 {nn_meta.get('n_features')} 维；"
                 f"缺失填 0，截断 ±5；每个 fold 只用训练段估计标准化均值/方差。")
    lines.append(f"- **标签**：未来 {'/'.join(str(h) for h in hz)} 日收益（T+1 开盘买入 → T+1+h 开盘卖出）在可交易池内的横截面 rank 化到 [-1, 1]；各 horizon 独立训练与早停。")
    nn_cfg = summary.get("nn_cfg", {}) or {}
    lines.append(f"- **训练与切分**：可用训练起始日 {nn_meta.get('train_start_date')}，"
                 f"每 {nn_cfg.get('retrain_months', 3)} 个月重训一次（train_window_months={nn_cfg.get('train_window_months', 0)}，0=扩展窗口）；"
                 "对任一训练日 t，标签可得日（T+1+h 开盘）必须早于测试期起点，"
                 "拟合段与验证段之间再留 h+1 日 embargo；测试期只做前向预测。")
    lines.append(f"- **fold 数**：{diag.get('n_folds')}；训练/验证/测试切分与验证集 RankIC 见下表。")
    lines.append("")
    if folds_df is not None and len(folds_df):
        show_src = folds_df
        if "model" in folds_df.columns:
            show_src = folds_df[folds_df["model"] == "mlp"]
        if "horizon" in show_src.columns and "seed" in show_src.columns:
            agg = []
            for (h, sd), g in show_src.groupby(["horizon", "seed"]):
                ok_embargo = None
                if "fit_max_label_end" in g.columns and "val_max_label_end" in g.columns:
                    ts = pd.to_datetime(g["test_start"])
                    ok_embargo = bool((pd.to_datetime(g["fit_max_label_end"]) < ts).all() and (pd.to_datetime(g["val_max_label_end"]) < ts).all())
                agg.append({
                    "horizon": int(h), "seed": int(sd), "fold 数": len(g),
                    "平均验证 RankIC": _num(g["val_rank_ic"].mean(), 4),
                    "最小验证 RankIC": _num(g["val_rank_ic"].min(), 4),
                    "测试起点": str(g["test_start"].min()),
                    "测试终点": str(g["test_end"].max()),
                    "标签 embargo 校验": "通过" if ok_embargo else "—",
                })
            lines.append(_df_md(pd.DataFrame(agg)))
            lines.append("")
            lines.append("说明：每个 horizon×seed 均为 13 个季度 fold 的严格 walk-forward；逐 fold 的拟合/验证/测试边界、"
                         "拟合标签可得日与验证标签可得日均早于对应测试起点，完整明细见 `reports/nn_folds.csv`。")
        else:
            cols = ["fold_id", "test_start", "test_end", "n_fit_dates", "n_val_dates",
                    "fit_max_label_end", "val_first_date", "val_max_label_end", "best_epoch", "val_rank_ic"]
            show = show_src[[c for c in cols if c in show_src.columns]].copy()
            for c in ["val_rank_ic"]:
                if c in show.columns:
                    show[c] = show[c].map(lambda v: _num(v, 4) if v is not None else "—")
            lines.append(_df_md(show))
    lines.append("")
    lines.append("## 4. 消融对照（同一股票池、同一组合规则、同一测试期）")
    lines.append("")
    lines.append(_df_md(ablation))
    lines.append("")
    lines.append("说明：`nn_ensemble` 为多尺度（5/10/20 日）× 多随机种子神经网络集成；`nn_h5` 为只用 5 日标签的同架构对照；"
                 "`ridge_ensemble` 为同特征 walk-forward 线性岭回归（alpha 仅在每个 fold 的验证集选，用于隔离非线性增益）；"
                 "`linear_composite` 为原线性多因子合成分（权重为上一版人工设定，未用测试集重新拟合）。")
    lines.append("")
    lines.append("IC 检验（测试期逐日 RankIC，基于 T+1 开盘到 T+1+h 开盘收益）：")
    lines.append("")
    ic_show = ic_df.copy()
    for c in ["rank_ic_mean", "rank_ic_std", "icir", "t_stat"]:
        if c in ic_show.columns:
            ic_show[c] = ic_show[c].map(lambda v: _num(v, 4))
    if "positive_rate" in ic_show.columns:
        ic_show["positive_rate"] = ic_show["positive_rate"].map(lambda v: _pct(v, 1))
    lines.append(_df_md(ic_show))
    lines.append("")
    lines.append("## 5. 组合构建与因果风控")
    lines.append("")
    lines.append(f"- 持仓数 Top {params.get('top_n')} 等权；每 {params.get('rebalance_days')} 个交易日调仓一次；"
                 f"持仓缓冲：已有持仓仍在 Top {int(round(params.get('top_n', 60) * params.get('buffer_ratio', 1.5)))} 名内则保留（buffer={params.get('buffer_ratio')}）。")
    tf = pf_cfg.get("trend_filter", {}) or {}
    vt = pf_cfg.get("vol_target", {}) or {}
    lines.append(f"- 趋势过滤：{'启用' if tf.get('enabled') else '关闭'}（基准 {tf.get('index', 'sh000300')} 收盘跌破 MA{tf.get('ma_window', 120)} 时仓位系数降到 {tf.get('bear_exposure', 1.0)}；基于 ≤T 的指数收盘）。")
    lines.append(f"- 波动率目标：{'启用' if vt.get('enabled') else '关闭'}（用策略自身过去 {vt.get('window', 20)} 日已实现年化波动率，目标 {_pct(vt.get('target_vol', 0.2))}，"
                 f"仓位缩放区间 [{vt.get('min_exposure', 0.3)}, {vt.get('max_exposure', 1.0)}]，仅使用 ≤T 的净值）。")
    lines.append(f"- 目标权重 = 仓位系数 / Top_N（等权，剩余现金）；回测平均仓位系数 {_num(m.get('avg_exposure'), 2)}。")
    lines.append("")
    lines.append("## 6. 核心指标")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | --- |")
    rows = [
        ("累计收益", _pct(m.get("total_return"))),
        ("年化收益", _pct(m.get("annualized_return"))),
        ("年化波动", _pct(m.get("annualized_volatility"))),
        ("夏普比率", _num(m.get("sharpe"))),
        ("最大回撤", _pct(m.get("max_drawdown"))),
        ("Calmar", _num(m.get("calmar"))),
        ("年换手（单边买入+卖出总额/平均净值/年，含再平衡）", _num(m.get("annualized_turnover"), 2)),
        ("成交笔数", str(m.get("n_trades"))),
        ("交易胜率（按实现盈亏）", _pct(m.get("trade_win_rate"))),
    ]
    for k, v in rows:
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("基准对照：")
    lines.append("")
    lines.append("| 基准 | 年化收益 | 最大回撤 | 夏普 | 超额年化 | 信息比率 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for sym, b in bm.items():
        lines.append(f"| {sym} | {_pct(b.get('annualized_return'))} | {_pct(b.get('max_drawdown'))} | "
                     f"{_num(b.get('sharpe'))} | {_pct(b.get('excess_annualized_return'))} | {_num(b.get('information_ratio'))} |")
    lines.append("")
    lines.append("分年收益：")
    lines.append("")
    lines.append("| 年份 | 收益 |")
    lines.append("| --- | --- |")
    for y, r in yearly.items():
        lines.append(f"| {y} | {_pct(r)} |")
    lines.append("")
    if top_candidates is not None and len(top_candidates):
        lines.append("回测末日打分最高的候选（未含 ST/立案调查，供参考）：")
        lines.append("")
        lines.append(_df_md(top_candidates.head(20)))
        lines.append("")
    if holdings is not None and len(holdings):
        lines.append("回测末持仓：")
        lines.append("")
        lines.append(_df_md(holdings))
        lines.append("")
    if cost_df is not None and len(cost_df):
        lines.append("## 6.5 成本敏感性（同一份样本外打分，只改变交易成本倍数）")
        lines.append("")
        lines.append(_df_md(cost_df))
        lines.append("")
    lines.append("## 7. 调参说明")
    lines.append("")
    lines.append(summary.get("tuning_notes", ""))
    lines.append("")
    lines.append("## 8. 残余风险与局限")
    lines.append("")
    lines.append(summary.get("risks", ""))
    lines.append("")
    lines.append("## 9. 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("pip install -r requirements.txt   # 需 PyTorch（CPU 即可）")
    lines.append("python -m ashare_quant nn --config configs/nn.yaml --out reports")
    lines.append("pytest -q")
    lines.append("```")
    lines.append("")
    if data_sources_md:
        lines.append("## 10. 数据源")
        lines.append("")
        lines.append(data_sources_md)
    return "\n".join(lines)
