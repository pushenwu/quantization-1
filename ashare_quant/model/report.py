"""Markdown / HTML 回测与因子 IC 报告生成。"""
from __future__ import annotations

import html
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def pct(x: Any, d: int = 2) -> str:
    try:
        if x is None or not np.isfinite(float(x)):
            return "—"
        return f"{float(x) * 100:.{d}f}%"
    except Exception:  # noqa: BLE001
        return "—"


def num(x: Any, d: int = 3) -> str:
    try:
        if x is None or not np.isfinite(float(x)):
            return "—"
        return f"{float(x):.{d}f}"
    except Exception:  # noqa: BLE001
        return "—"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


FACTOR_LABELS = {
    "event_score": "事件综合冲击分（方向×强度×衰减）",
    "event_earnings": "事件-业绩类（预告/快报）",
    "event_capital": "事件-资本类（回购/解禁/高管增减持）",
    "event_attention": "事件-关注类（龙虎榜）",
    "event_dividend": "事件-分红送转",
    "vol_20": "20日历史波动率",
    "vol_60": "60日历史波动率",
    "vol_anomaly": "波动率异常（20日/250日）",
    "parkinson_20": "Parkinson 波动率(20日)",
    "garman_klass_20": "Garman-Klass 波动率(20日)",
    "downside_vol_20": "下行波动率(20日)",
    "atr_ratio_14": "ATR14/Close(%)",
    "skew_20": "收益偏度(20日)",
    "kurt_20": "收益峰度(20日)",
    "max_drawdown_60": "60日最大回撤",
    "amplitude_20": "20日振幅(%)",
    "volume_price_corr_20": "量价相关性(20日)",
    "turnover_20": "20日平均换手率",
    "turnover_spike": "换手率异动(3/20日)",
    "amount_spike": "成交额放量倍数",
    "beta_60": "60日 Beta",
    "speed_1": "1日涨速",
    "speed_3": "3日涨速",
    "speed_5": "5日涨速",
    "speed_10": "10日涨速",
    "speed_20": "20日涨速",
    "speed_accel": "涨速加速度(近5日-前5日)",
    "close_pos_5": "5日收盘位置(区间位置)",
    "intraday_strength_5": "5日日内强度均值(收/开-1)",
    "close_position_5": "5日收盘位置均值((收-低)/(高-低))",
    "vwap_deviation_5": "5日 VWAP 偏离度",
    "ind_mom_5": "行业5日动量",
    "ind_mom_20": "行业20日动量",
    "rel_strength_20": "相对行业强度(20日)",
    "ind_amount_growth": "行业资金流(5/20日成交额)",
    "ind_turnover_20": "行业20日平均换手率",
    "family_event": "因子族：事件驱动",
    "family_volatility": "因子族：波动率",
    "family_speed": "因子族：涨速",
    "family_sector": "因子族：行业/板块",
    "composite": "综合打分（多因子加权）",
}


def render_ic_markdown(ic_rows: list[dict[str, Any]], quintile_rows: list[dict[str, Any]], title: str) -> str:
    lines = [f"# {title}", "", f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    lines.append("## 单因子 IC 与多空检验")
    lines.append("")
    headers = ["因子", "中文含义", "权重", "IC均值(Rank)", "ICIR", "t值", "IC>0占比", "多空年化", "多空胜率", "样本天数"]
    rows = []
    for r in ic_rows:
        rows.append([
            f"`{r['factor']}`",
            FACTOR_LABELS.get(r["factor"], r.get("label", "")),
            num(r.get("weight", np.nan), 2),
            num(r.get("rank_ic_mean"), 4),
            num(r.get("icir"), 2),
            num(r.get("t_stat"), 2),
            pct(r.get("positive_rate"), 1),
            pct(r.get("long_short_annualized"), 1),
            pct(r.get("long_short_win_rate"), 1),
            int(r.get("n_days", 0)),
        ])
    lines.append(md_table(headers, rows))
    lines.append("")
    if quintile_rows:
        lines.append("## 综合打分五分位分层收益（按 ic_forward_days 持有期）")
        lines.append("")
        q_headers = ["口径", "Q1(最低)", "Q2", "Q3", "Q4", "Q5(最高)", "Q5-Q1 均值", "Q5-Q1 年化", "多空胜率", "多空夏普"]
        q_rows = []
        for r in quintile_rows:
            q_rows.append([
                r["name"],
                pct(r.get("group_mean", {}).get(1)),
                pct(r.get("group_mean", {}).get(2)),
                pct(r.get("group_mean", {}).get(3)),
                pct(r.get("group_mean", {}).get(4)),
                pct(r.get("group_mean", {}).get(5)),
                pct(r.get("long_short_mean")),
                pct(r.get("long_short_annualized")),
                pct(r.get("long_short_win_rate"), 1),
                num(r.get("long_short_sharpe"), 2),
            ])
        lines.append(md_table(q_headers, q_rows))
        lines.append("")
    lines.append("说明：IC 为因子值（T 日收盘可得）与 T→T+h 收盘远期收益的横截面 Spearman 秩相关；"
                 "仅用于因子有效性检验，不参与选股打分。因子值已按日做 MAD 去极值、标准化与行业+成交额中性化。")
    lines.append("")
    return "\n".join(lines)


def _adjust_label(adjust: str) -> str:
    return {"qfq": "前复权", "hfq": "后复权", "none": "不复权", "": "不复权"}.get(str(adjust), str(adjust))


def _universe_desc(cfg: dict[str, Any], mean_size: Any = None) -> str:
    u = cfg["data"].get("universe", {})
    parts = ["沪深 A 股"]
    if u.get("exclude_bj", True):
        parts.append("剔除北交所")
    if u.get("exclude_st", True):
        parts.append("剔除 ST/*ST 快照名单")
    parts.append(f"上市不足 {int(u.get('min_list_days', 60))} 日剔除")
    parts.append(f"20 日均成交额 < {float(u.get('min_avg_amount', 0.0)) / 1e4:.0f} 万剔除")
    parts.append(f"价格 < {float(u.get('min_price', 0.0)):.1f} 元剔除")
    desc = "（" + "、".join(parts[1:]) + "）"
    if mean_size is not None:
        desc += f"；日均可选股票数 {mean_size:.0f}"
    return parts[0] + desc


def render_report_markdown(
    bt_result,
    ic_rows: list[dict[str, Any]],
    quintile_composite: dict[str, Any] | None,
    dataset_meta: dict[str, Any],
    cfg: dict[str, Any],
    board_snapshot: pd.DataFrame | None = None,
    concept_snapshot: pd.DataFrame | None = None,
    breadth_snapshot: dict[str, Any] | None = None,
    holdings_names: dict[str, str] | None = None,
    data_sources_md: str | None = None,
    robustness: list[dict[str, Any]] | None = None,
) -> str:
    p = bt_result.params
    m = bt_result.metrics
    lines: list[str] = []
    lines.append("# A 股多因子选股模型 · 回测报告")
    lines.append("")
    lines.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## 1. 结论摘要")
    lines.append("")
    bm = bt_result.benchmark_metrics
    hs300 = bm.get(cfg["data"].get("benchmark", "sh000300"), {})
    zz500 = bm.get(cfg["data"].get("benchmark2", "sh000905"), {})
    zz1000 = bm.get("sh000852", {})
    lines.append(
        f"- 策略在 **{p['start_date']} ~ {p['end_date']}**（{p['n_days']} 个交易日，预热期 {p['warmup_start']} ~ {p['warmup_end']}）"
        f"实现年化收益 **{pct(m.get('annualized_return'))}**，最大回撤 **{pct(m.get('max_drawdown'))}**，"
        f"夏普 **{num(m.get('sharpe'))}**。"
    )
    if hs300:
        lines.append(
            f"- 相对沪深300：超额年化 **{pct(hs300.get('excess_annualized_return'))}**，"
            f"信息比率 **{num(hs300.get('information_ratio'))}**；沪深300 年化 {pct(hs300.get('annualized_return'))}。"
        )
    if zz500:
        lines.append(
            f"- 相对中证500：超额年化 **{pct(zz500.get('excess_annualized_return'))}**，"
            f"信息比率 **{num(zz500.get('information_ratio'))}**；中证500 年化 {pct(zz500.get('annualized_return'))}。"
        )
    if zz1000:
        lines.append(
            f"- 相对中证1000：超额年化 **{pct(zz1000.get('excess_annualized_return'))}**，"
            f"信息比率 **{num(zz1000.get('information_ratio'))}**；中证1000 年化 {pct(zz1000.get('annualized_return'))}。"
        )
    lines.append("- 基准说明：沪深300/中证500/中证1000 均为**价格指数**（不含成分股分红），而策略收益基于前复权价（近似含分红再投资），"
                 "因此相对价格指数的超额收益被高估约 1.5~2.5%/年（沪深300 股息率约 2%，中证500 约 1.5~2%），解读超额时需扣除该量级。")
    src = str(dataset_meta.get("source", "unknown"))
    if src == "synthetic":
        src_desc = "离线合成数据（synthetic，仅用于流程验证，不代表真实市场）"
    elif src == "akshare":
        src_desc = "线上公开数据（akshare；行情主源东财/新浪自动降级，同花顺板块指数，baostock 行业分类）"
    else:
        src_desc = f"数据源 {src}"
    lines.append(f"- 本报告基于{src_desc}生成；所有数值均来自实际运行结果。")
    lines.append("")

    lines.append("## 2. 回测设置与口径")
    lines.append("")
    setup_rows = [
        ["回测区间", f"{p['start_date']} ~ {p['end_date']}"],
        ["预热期（不计入净值）", f"{p['warmup_start']} ~ {p['warmup_end']}"],
        ["股票池", _universe_desc(cfg, p.get("universe_size_mean"))],
        ["样本数量", f"全市场 {dataset_meta.get('n_stocks_fetched', '—')} 只股票，{dataset_meta.get('n_bars', '—')} 条日线记录"],
        ["复权口径", f"{p['price_adjust']}（{_adjust_label(p['price_adjust'])}）；回测信号与成交价统一使用该复权口径价格"],
        ["调仓方式", f"每 {p['rebalance_days']} 个交易日调仓，等权持有综合打分 Top {p['top_n']}"],
        ["执行时点", "T 日收盘后计算因子与信号，T+1 开盘成交（涨跌停/停牌限制见下）"],
        ["交易约束", "涨停开盘不买入；跌停开盘不卖出；停牌不可交易；整手 100 股"],
        ["交易成本", f"佣金 {p['commission']*1e4:.1f}‱ 双边、印花税 {p['stamp_tax']*1e4:.1f}‱ 卖出、滑点 {p['slippage']*1e4:.1f}‱ 单边"],
        ["初始资金", f"{p['initial_capital']:,.0f} 元"],
        ["信号生成日", f"共 {p['n_signals']} 次调仓信号；最新信号日 {p['latest_signal_date']}"],
    ]
    lines.append(md_table(["项目", "设置"], setup_rows))
    lines.append("")

    lines.append("## 3. 绩效指标")
    lines.append("")
    perf_headers = ["指标", "策略", "沪深300", "中证500", "中证1000"]
    keys = [
        ("累计收益", "total_return", pct),
        ("年化收益", "annualized_return", pct),
        ("年化波动", "annualized_volatility", pct),
        ("夏普比率", "sharpe", num),
        ("最大回撤", "max_drawdown", pct),
        ("Calmar", "calmar", num),
        ("日胜率", "daily_win_rate", pct),
    ]
    prow = []
    for label, k, f in keys:
        prow.append([label, f(m.get(k)), f(hs300.get(k)), f(zz500.get(k)), f(zz1000.get(k))])
    if hs300:
        prow.append(["超额年化(vs 沪深300)", pct(hs300.get("excess_annualized_return")), "—", "—", "—"])
        prow.append(["信息比率(vs 沪深300)", num(hs300.get("information_ratio")), "—", "—", "—"])
    if zz500:
        prow.append(["超额年化(vs 中证500)", pct(zz500.get("excess_annualized_return")), "—", "—", "—"])
        prow.append(["信息比率(vs 中证500)", num(zz500.get("information_ratio")), "—", "—", "—"])
    if zz1000:
        prow.append(["超额年化(vs 中证1000)", pct(zz1000.get("excess_annualized_return")), "—", "—", "—"])
        prow.append(["信息比率(vs 中证1000)", num(zz1000.get("information_ratio")), "—", "—", "—"])
    prow.append(["交易胜率（逐笔已实现）", pct(m.get("trade_win_rate")), "—", "—", "—"])
    prow.append(["成交笔数", str(m.get("n_trades", 0)), "—", "—", "—"])
    lines.append(md_table(perf_headers, prow))
    lines.append("")
    lines.append("基准为价格指数（不含股息）；策略为前复权收益（近似含分红再投资），超额被高估约 1.5~2.5%/年。")
    lines.append("")

    lines.append("## 4. 年度收益")
    lines.append("")
    if bt_result.yearly is not None and len(bt_result.yearly):
        yrows = [[int(y), pct(r)] for y, r in bt_result.yearly["return"].items()]
        lines.append(md_table(["年份", "策略收益"], yrows))
    lines.append("")

    lines.append("## 5. 因子定义与权重")
    lines.append("")
    frows = []
    for f, w in cfg["factors"]["weights"].items():
        frows.append([f"`{f}`", FACTOR_LABELS.get(f, ""), num(w, 2), "正=因子越大越好；负=越小越好"])
    lines.append(md_table(["因子", "含义", "权重", "方向"], frows))
    lines.append("")
    lines.append("因子族：" + "；".join(f"{k} = {', '.join(v)}" for k, v in cfg["factors"].get("families", {}).items()))
    lines.append("")

    lines.append("## 6. 单因子 IC 检验（按权重排序）")
    lines.append("")
    ic_rows_sorted = sorted(ic_rows, key=lambda r: abs(r.get("rank_ic_mean") or 0), reverse=True)
    iheaders = ["因子", "中文含义", "权重", "RankIC均值", "ICIR", "t值", "IC>0占比", "多空年化", "多空胜率"]
    irows = []
    for r in ic_rows_sorted:
        irows.append([
            f"`{r['factor']}`", FACTOR_LABELS.get(r["factor"], ""), num(r.get("weight"), 2),
            num(r.get("rank_ic_mean"), 4), num(r.get("icir"), 2), num(r.get("t_stat"), 2),
            pct(r.get("positive_rate"), 1), pct(r.get("long_short_annualized"), 1), pct(r.get("long_short_win_rate"), 1),
        ])
    lines.append(md_table(iheaders, irows))
    lines.append("")
    if quintile_composite:
        lines.append("### 综合打分五分位分层")
        lines.append("")
        qc = quintile_composite
        lines.append(
            f"Q1~Q5 平均 {cfg['factors'].get('ic_forward_days', 5)} 日远期收益："
            + "，".join(f"Q{k}={pct(v)}" for k, v in qc.get("group_mean", {}).items())
            + f"；Q5-Q1 多空年化 {pct(qc.get('long_short_annualized'))}，多空胜率 {pct(qc.get('long_short_win_rate'), 1)}，"
            f"多空夏普 {num(qc.get('long_short_sharpe'))}。"
        )
        lines.append("")

    if robustness:
        lines.append("### 前后半段稳健性检查（样本内方向选择披露）")
        lines.append("")
        r_rows = []
        for r in robustness:
            r_rows.append([
                r["name"], num(r.get("ic_first"), 4), num(r.get("icir_first"), 2),
                num(r.get("ic_second"), 4), num(r.get("icir_second"), 2),
                "一致" if r.get("sign_consistent") else "不一致",
            ])
        lines.append(md_table(["因子/综合", "前半段 RankIC", "前半段 ICIR", "后半段 RankIC", "后半段 ICIR", "方向一致"], r_rows))
        lines.append("")
        lines.append("说明：因子方向（涨速/行业动量取反转、波动率取低波动、事件取正向）是在观察过本样本初版动量方向大幅亏损后翻定的，"
                     "属于**样本内方向选择**，不是事先冻结的先验；上表仅检验前后半段方向是否一致，不能替代真正样本外验证。")
        lines.append("")

    lines.append("## 7. 最新 Top-{} 候选股清单（信号日 {} 收盘）".format(p["top_n"], p["latest_signal_date"]))
    lines.append("")
    tl = bt_result.top_latest.copy()
    if holdings_names and len(tl):
        tl["name"] = tl["code"].map(holdings_names).fillna("")
    trows = []
    for _, r in tl.iterrows():
        trows.append([int(r["rank"]), r["code"], r.get("name", ""), num(r["score"], 4)])
    lines.append(md_table(["排名", "代码", "名称", "综合得分"], trows))
    lines.append("")
    lines.append("行业板块动量快照（自算：按行业分类对成分股等权聚合，同花顺板块指数仅作对照）：" if board_snapshot is not None else "")
    if board_snapshot is not None and len(board_snapshot):
        lines.append("")
        brows = [[r["board"], pct(r["mom_5"]), pct(r["mom_20"]), pct(r.get("amount_growth", np.nan))] for _, r in board_snapshot.head(10).iterrows()]
        lines.append(md_table(["行业板块(THS)", "5日动量", "20日动量", "5/20日成交额变化"], brows))
        lines.append("")
    if concept_snapshot is not None and len(concept_snapshot):
        lines.append("同花顺概念板块动量快照：")
        lines.append("")
        crows = [[r["board"], pct(r["mom_5"]), pct(r["mom_20"])] for _, r in concept_snapshot.head(10).iterrows()]
        lines.append(md_table(["概念板块(THS)", "5日动量", "20日动量"], crows))
        lines.append("")
    if breadth_snapshot:
        lines.append(
            f"市场情绪/宽度（最新交易日）：上涨 {breadth_snapshot.get('advance', 0):.0f} 家，下跌 {breadth_snapshot.get('decline', 0):.0f} 家，"
            f"上涨占比 {pct(breadth_snapshot.get('advance_ratio'))}，涨停 {breadth_snapshot.get('limit_up', 0):.0f} 家"
            f"（占比 {pct(breadth_snapshot.get('limit_up_ratio'))}），全市场成交额 {breadth_snapshot.get('total_amount', 0)/1e8:.0f} 亿元。"
        )
        lines.append("")

    lines.append("## 8. 未来函数（point-in-time）约束清单")
    lines.append("")
    lines.append("- 行情/技术指标：所有滚动窗口右端为 T，仅使用 T 日及之前的开高低收、成交额、换手率；不使用 bfill，不使用 T 日之后的任何数据。")
    lines.append("- 事件因子：事件日期取公告日期/上榜日/解禁日/变动日期（公开可得日），不使用报告期；T 日信号只汇总 date ≤ T 的事件，按半衰期衰减；公告日次日起计分。")
    lines.append("- 信号与成交：T 日收盘后计算信号，T+1 开盘成交；T+1 涨跌停或停牌则无法成交（涨停不买、跌停不卖、停牌不动）。")
    lines.append("- 股票池过滤：停牌用当日是否有 bar 判断；上市天数用截至 T 日的 bar 计数；成交额用至 T 日的 20 日均值；随机抽查无未来函数（见 tests/test_no_lookahead.py）。")
    lines.append("- 标准化与中性化：逐日横截面 MAD 去极值 + z-score + 行业哑变量与 log(20日均成交额) 回归取残差，不跨日期。")
    lines.append("- 已知局限（需审查关注）：(1) 股票池已改为 point-in-time（含样本期退市股，ST 按 baostock 每日 isST 判断），但股票→行业映射仍为最新快照口径，非历史逐日成分；"
                 "(2) 行业分类来自 baostock 证监会行业（一次调用全市场）而非概念成分；(3) 涨速用日频开高低收近似（未接入分钟线）；"
                 "(4) 公告日为 T 的事件计入 T 日收盘信号并在 T+1 开盘成交：即使公告在 T 日盘后发布，到 T+1 开盘时也已公开，无前视。")
    lines.append("")

    if data_sources_md:
        lines.append("## 9. 数据源可用性")
        lines.append("")
        lines.append(data_sources_md)
        lines.append("")

    lines.append("## 10. 复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("python -m ashare_quant fetch --config configs/default.yaml")
    lines.append("python -m ashare_quant factor --config configs/default.yaml --out reports")
    lines.append("python -m ashare_quant backtest --config configs/default.yaml --out reports")
    lines.append("python -m ashare_quant report --config configs/default.yaml --out reports")
    lines.append("# 离线合成数据 smoke test（不联网）")
    lines.append("python -m ashare_quant pipeline --config configs/default.yaml --source synthetic --out reports/synthetic_smoke")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def _inline(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    return s


def md_to_html(md: str, title: str = "Report") -> str:
    out: list[str] = []
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            j = i + 1
            code = []
            while j < len(lines) and not lines[j].startswith("```"):
                code.append(html.escape(lines[j]))
                j += 1
            out.append("<pre><code>" + "\n".join(code) + "</code></pre>")
            i = j + 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1]):
            j = i
            rows = []
            while j < len(lines) and lines[j].startswith("|"):
                rows.append(lines[j])
                j += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            tbl = ['<table><thead><tr>' + "".join(f"<th>{_inline(c)}</th>" for c in cells[0]) + "</tr></thead><tbody>"]
            for r in cells[2:]:
                tbl.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>")
            tbl.append("</tbody></table>")
            out.append("".join(tbl))
            i = j
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>")
            i += 1
            continue
        if line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        if line.strip() == "":
            i += 1
            continue
        out.append(f"<p>{_inline(line)}</p>")
        i += 1
    css = """
body{font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;max-width:1180px;margin:32px auto;padding:0 24px;color:#1f2937;line-height:1.6}
h1{border-bottom:2px solid #0f766e;padding-bottom:8px}
h2{margin-top:32px;color:#0f766e}
table{border-collapse:collapse;margin:12px 0;font-size:13px;width:100%}
th,td{border:1px solid #d1d5db;padding:6px 8px;text-align:left}
th{background:#f0fdfa}
tr:nth-child(even){background:#f9fafb}
code{background:#f3f4f6;padding:1px 4px;border-radius:3px}
pre{background:#111827;color:#e5e7eb;padding:12px;border-radius:6px;overflow:auto}
"""
    return f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{css}</style></head><body>{''.join(out)}</body></html>"
