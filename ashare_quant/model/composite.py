"""多因子合成结果 → 每日 Top-N 候选清单。"""
from __future__ import annotations

import pandas as pd


def top_candidates(
    composite: pd.DataFrame,
    eligible: pd.DataFrame,
    date: str | pd.Timestamp,
    top_n: int = 30,
    stock_names: dict[str, str] | None = None,
) -> pd.DataFrame:
    dt = pd.Timestamp(date)
    idx = composite.index.get_indexer([dt])[0]
    if idx < 0:
        raise KeyError(f"日期 {date} 不在交易日历中")
    dt = composite.index[idx]
    score = composite.loc[dt]
    el = eligible.loc[dt] if eligible is not None else pd.Series(True, index=score.index)
    s = score.where(el.fillna(False)).dropna().sort_values(ascending=False)
    out = pd.DataFrame({"code": s.index[:top_n], "score": s.values[:top_n]})
    out.insert(0, "rank", range(1, len(out) + 1))
    out.insert(0, "date", dt.strftime("%Y-%m-%d"))
    if stock_names:
        out["name"] = out["code"].map(stock_names).fillna("")
    return out.reset_index(drop=True)


def candidates_table(
    composite: pd.DataFrame,
    eligible: pd.DataFrame,
    dates: list[pd.Timestamp],
    top_n: int = 30,
) -> pd.DataFrame:
    frames = []
    for d in dates:
        try:
            frames.append(top_candidates(composite, eligible, d, top_n=top_n))
        except KeyError:
            continue
    if not frames:
        return pd.DataFrame(columns=["date", "rank", "code", "score"])
    return pd.concat(frames, ignore_index=True)
