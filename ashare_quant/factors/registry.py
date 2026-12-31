"""因子注册表：计算全部原始因子 → 预处理 → 合成综合打分。"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ashare_quant.data.pipeline import Dataset
from ashare_quant.factors import sector, speed, volatility
from ashare_quant.factors.event_factor import compute_event_factors
from ashare_quant.factors.panels import build_panels, market_returns
from ashare_quant.factors.preprocess import preprocess_factor

logger = logging.getLogger("ashare_quant.factors")

# 纯行业/板块层面因子不做行业中性化（否则行业哑变量会把它们完全吸收成 0）
NO_NEUTRALIZE = {"ind_mom_5", "ind_mom_20", "ind_amount_growth", "ind_turnover_20"}


@dataclass
class FactorBundle:
    factors: dict[str, pd.DataFrame]  # 预处理后的标准化因子（越大越好/按权重符号使用）
    raw_sign: dict[str, float] = field(default_factory=dict)
    composite: pd.DataFrame | None = None
    families: dict[str, pd.DataFrame] = field(default_factory=dict)
    eligible: pd.DataFrame | None = None
    breadth: pd.DataFrame | None = None
    panels: dict[str, pd.DataFrame] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


def _static_exclusions(dataset: Dataset, cfg: dict[str, Any], codes: list[str]) -> set:
    """静态剔除（北交所）。ST 状态改为按日 point-in-time 判断，见 compute_eligible。"""
    ex = set()
    u = cfg["data"].get("universe", {})
    if u.get("exclude_bj", True):
        ex |= {c for c in codes if c.startswith(("4", "8")) or c.startswith("92")}
    return ex


def compute_eligible(dataset: Dataset, panels: dict[str, pd.DataFrame], cfg: dict[str, Any]) -> pd.DataFrame:
    """逐日可交易股票池（PIT）：主板限制、非 ST（逐日 isST）、非立案调查冷却期、上市满 N 日、T 日有成交、价格/流动性达标。"""
    u = cfg["data"].get("universe", {})
    close = panels["close"]
    amount = panels["amount"]
    codes = list(close.columns)
    excl = _static_exclusions(dataset, cfg, codes)

    listed_days = close.notna().cumsum()
    traded = close.notna() & (panels["volume"].fillna(0) > 0)
    amt20 = amount.rolling(20, min_periods=5).mean()
    ok = (
        traded
        & (listed_days >= int(u.get("min_list_days", 60)))
        & (amt20 >= float(u.get("min_avg_amount", 0.0)))
        & (close >= float(u.get("min_price", 0.0)))
    )
    # 板块限制：只保留沪深主板（可按配置决定是否含原中小板 002/003）
    if bool(u.get("main_board_only", False)):
        from ashare_quant.data.universe import is_main_board

        include_002 = bool(u.get("main_board_include_002", True))
        allow = pd.Series({c: is_main_board(c, include_002=include_002) for c in codes})
        ok = ok.loc[:, allow.reindex(ok.columns).fillna(False).values]
    # ST 状态按日判断（PIT）：当日被实施风险警示的股票不可买入；无每日状态时退回静态快照黑名单
    st_daily = getattr(dataset, "st_daily", None)
    if u.get("exclude_st", True):
        if st_daily is not None and len(st_daily):
            stm = st_daily.reindex(index=close.index, columns=ok.columns).fillna(False).astype(bool)
            ok = ok & (~stm)
        elif getattr(dataset, "st_codes", None):
            ok = ok & (~ok.columns.isin(dataset.st_codes))
    # 立案调查/处罚公告 PIT 黑名单：公告日 d 起 cooldown 个月内不可买（只用 d<=T 的公告）
    if bool(u.get("exclude_investigation", False)):
        from ashare_quant.data.investigation import build_blacklist_mask

        inv_events = getattr(dataset, "investigation_events", None)
        inv_mask = build_blacklist_mask(
            inv_events,
            pd.DatetimeIndex(close.index),
            list(ok.columns),
            cooldown_months=int(u.get("investigation_cooldown_months", 24)),
            include_penalty=bool(u.get("exclude_penalty", False)),
            penalty_cooldown_months=int(u.get("penalty_cooldown_months", 12)),
            include_related=bool(u.get("investigation_include_related", False)),
        )
        ok = ok & (~inv_mask)
    keep = [c for c in codes if c not in excl]
    keep = [c for c in keep if c in ok.columns]
    return ok[keep]


def compute_factors(
    cfg: dict[str, Any], dataset: Dataset, keep_panels: bool = False
) -> FactorBundle:
    panels = build_panels(dataset.bars, dataset.calendar)
    codes = list(panels["close"].columns)
    dates = panels["close"].index
    logger.info("面板构建完成: %d 交易日 × %d 股票", len(dates), len(codes))

    raw: dict[str, pd.DataFrame] = {}
    raw.update(volatility.compute_volatility_factors(panels))
    mkt_ret = market_returns(panels)
    raw["beta_60"] = volatility.add_beta(panels, mkt_ret, window=60)
    raw.update(speed.compute_speed_factors(panels))
    raw.update(sector.compute_sector_factors(panels, dataset.industry_map))

    ev = compute_event_factors(
        dataset.events,
        dates,
        codes,
        half_life_days=float(cfg["factors"].get("event", {}).get("half_life_days", 10)),
    )
    raw.update(ev)

    breadth = sector.market_breadth(panels, dataset.calendar)

    # 行业映射（列对齐）
    ind_series = None
    if dataset.industry_map is not None and len(dataset.industry_map):
        ind_series = dataset.industry_map.set_index("code")["industry"].astype(str)
        ind_series = ind_series[~ind_series.index.duplicated()]
    # 市值代理：log(20 日均成交额)，纯历史行情衍生，不引入前视
    size = np.log(panels["amount"].rolling(20, min_periods=5).mean().replace(0, np.nan))

    z_factors: dict[str, pd.DataFrame] = {}
    for name, raw_df in raw.items():
        # 事件类因子本身已经是 0 附近的冲击分，同样做 MAD 缩尾后标准化+中性化
        z_factors[name] = preprocess_factor(
            raw_df, industry=ind_series, size=size, do_neutralize=(name not in NO_NEUTRALIZE)
        )

    eligible = compute_eligible(dataset, panels, cfg)

    weights: dict[str, float] = cfg["factors"]["weights"]
    available = [f for f in weights if f in z_factors]
    missing = [f for f in weights if f not in z_factors]
    if missing:
        logger.warning("以下配置因子不存在，已忽略: %s", missing)

    # 综合打分：Σ w * z，权重符号即因子方向；缺失因子的权重从分母中扣除
    comp_num = None
    comp_den = None
    coverage_num = None
    for f in available:
        w = float(weights[f])
        z = z_factors[f].reindex(index=dates, columns=codes)
        valid = z.notna().astype("float32")
        contrib = z.fillna(0.0) * w
        cov = valid * abs(w)
        comp_num = contrib if comp_num is None else comp_num + contrib
        coverage_num = cov if coverage_num is None else coverage_num + cov
        comp_den = abs(w) if comp_den is None else comp_den + abs(w)
    if comp_num is None or comp_den is None or coverage_num is None:
        raise ValueError("没有可用的加权因子")
    coverage = coverage_num / max(comp_den, 1e-9)
    # 逐股归一化：除以该股票实际可用的权重之和（与文档“缺失因子从分母扣除”一致）
    composite = (comp_num / coverage_num.replace(0, np.nan)).where(coverage >= 0.6)
    composite = composite.astype("float32")

    families: dict[str, pd.DataFrame] = {}
    for fam, members in cfg["factors"].get("families", {}).items():
        num = None
        den = None
        for f in members:
            if f not in z_factors:
                continue
            w = float(weights.get(f, 1.0))
            z = z_factors[f].reindex(index=dates, columns=codes)
            valid_w = z.notna().astype("float32") * abs(w)
            contrib = z.fillna(0.0) * w
            num = contrib if num is None else num + contrib
            den = valid_w if den is None else den + valid_w
        if num is not None and den is not None:
            families[fam] = (num / den.replace(0, np.nan)).astype("float32")

    bundle = FactorBundle(
        factors=z_factors,
        composite=composite,
        families=families,
        eligible=eligible,
        breadth=breadth,
        panels=panels if keep_panels else {},
        meta={"n_dates": len(dates), "n_codes": len(codes), "weights": weights},
    )
    return bundle
