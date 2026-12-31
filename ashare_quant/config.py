"""YAML 配置加载与合并。"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "data": {
        "source": "akshare",
        "start_date": "2022-09-01",
        "end_date": "2026-12-25",
        "adjust": "qfq",
        "cache_dir": "data/cache",
        "workers": 8,
        "bar_source": "auto",
        "max_retries": 3,
        "retry_wait": 1.5,
        "benchmark": "sh000300",
        "benchmark2": "sh000905",
        "synthetic_seed": 42,
        "ths_industry": True,
        "ths_concepts": [
            "人工智能",
            "芯片概念",
            "新能源汽车",
            "机器人概念",
            "低空经济",
            "算力租赁",
            "光伏概念",
            "军工",
            "创新药",
            "数据要素",
        ],
        "universe": {
            "exclude_st": True,
            "exclude_bj": True,
            "min_list_days": 60,
            "min_avg_amount": 20_000_000.0,
            "min_price": 1.0,
            "st_all_codes": True,
            "main_board_only": False,
            "main_board_include_002": True,
            "exclude_investigation": False,
            "investigation_cooldown_months": 24,
            "exclude_penalty": False,
            "penalty_cooldown_months": 12,
        },
    },
    "backtest": {
        "start_date": "2023-12-25",
        "end_date": "2026-12-25",
        "warmup_start": "2022-12-01",
        "top_n": 30,
        "rebalance_days": 5,
        "initial_capital": 1_000_000.0,
        "commission": 0.00025,
        "stamp_tax": 0.0005,
        "slippage": 0.001,
        "limit_buffer": 0.005,
    },
    "factors": {
        "event": {
            "half_life_days": 10,
            "earnings_lookback_days": 90,
        },
        "weights": {
            "event_score": 0.2,
            "vol_20": -0.05,
            "vol_anomaly": -0.05,
            "atr_ratio_14": -0.05,
            "max_drawdown_60": 0.05,
            "downside_vol_20": -0.05,
            "speed_5": -0.1,
            "speed_accel": -0.08,
            "close_pos_5": -0.07,
            "intraday_strength_5": -0.05,
            "ind_mom_20": -0.08,
            "rel_strength_20": -0.12,
            "ind_amount_growth": -0.05,
        },
        "families": {
            "event": ["event_score"],
            "volatility": [
                "vol_20",
                "vol_anomaly",
                "atr_ratio_14",
                "max_drawdown_60",
                "downside_vol_20",
            ],
            "speed": ["speed_5", "speed_accel", "close_pos_5", "intraday_strength_5"],
            "sector": ["ind_mom_20", "rel_strength_20", "ind_amount_growth"],
        },
        "ic_forward_days": 5,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        p = Path(path)
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                user = yaml.safe_load(f) or {}
            cfg = deep_merge(cfg, user)
    return cfg
