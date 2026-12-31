"""立案调查/处罚公告数据的抓取与 point-in-time 黑名单。

数据来源：巨潮资讯网（cninfo）公告全文检索接口
`http://www.cninfo.com.cn/new/fulltextSearch/full`，按关键词（立案 / 行政处罚 / 事先告知书）
在指定日期区间内检索，按公告披露日作为事件日，缓存到 `data/cache/investigation/events.parquet`。

时点口径（PIT）：
  - 公告日 d = 公告发布时间（北京时间）所在日期。股票在 d 日的公告在 d 日盘前/盘中/盘后发布，
    黑名单从 d 日开始生效（当日及之后不可买入）；信号日 T 只使用 announcement_date <= T 的公告。
  - 冷却期：自公告日起 N 个月（默认 24 个月）内禁止买入；公告之后即使股票被 ST、退市，
    也由原有 PIT 股票池逻辑处理。
  - 覆盖范围：仅沪深京 A 股（6 位代码）；港股等非 A 股公告在解析时剔除。
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("ashare_quant.investigation")

INVESTIGATION_PATTERN = r"立案|被调查|调查通知书|涉嫌.{0,8}违法违规"
PENALTY_PATTERN = r"行政处罚|事先告知书|监管函|警示函|纪律处分|公开谴责"
KEYWORDS = INVESTIGATION_PATTERN + "|" + PENALTY_PATTERN
SEARCH_TERMS = ["立案", "调查通知书", "涉嫌违法违规", "行政处罚", "事先告知书"]
RAW_COLUMNS = ["date", "code", "name", "title", "category", "url", "scope"]


def classify_title(title: str) -> str:
    if re.search(INVESTIGATION_PATTERN, title or ""):
        return "investigation"
    if re.search(PENALTY_PATTERN, title or ""):
        return "penalty"
    return "other"


_RELATED_ACTOR = re.compile(r"控股股东|实际控制人|股东|董事|监事|高级管理人员|高管|子公司|参股公司")
_ISSUER_DIRECT = re.compile(r"(?<!子)(?<!参股)(?<!控股子)公司(?:及.{0,6})?(?:收到|被|涉嫌|于|股票|拟|将|向)")
_ISSUER_WITH_OTHER = re.compile(r"(?:公司|本公司)(?:及|与|和).{0,10}(?:控股股东|实际控制人|股东|子公司|董事|监事|高管)")


def classify_scope(title: str) -> str:
    """区分“上市公司本体被立案/处罚”与“股东/实控人/高管/子公司等关联方”。
    返回 'issuer'（含公司本体）或 'related'（仅关联方）。"""
    t = title or ""
    if not _RELATED_ACTOR.search(t):
        return "issuer"
    if _ISSUER_WITH_OTHER.search(t):
        return "issuer"
    if _ISSUER_DIRECT.search(t) and "子公司" not in _ISSUER_DIRECT.search(t).group(0):
        # 标题同时包含“子公司收到……”且没有公司本体表述时按关联方处理
        if "子公司收到" in t and not re.search(r"(?<!子)公司(收到|被|涉嫌|及)", t):
            return "related"
        return "issuer"
    return "related"


def _strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


def normalize_scope(ev: pd.DataFrame) -> pd.DataFrame:
    """为旧缓存补全 scope 列（无 scope 或空值按标题规则重建）。"""
    if ev is None or not len(ev):
        return ev
    out = ev.copy()
    if "scope" not in out.columns:
        out["scope"] = out["title"].map(classify_scope)
    else:
        scope = out["scope"].astype("string")
        miss = scope.isna() | (scope.str.strip() == "")
        if miss.any():
            out["scope"] = scope.mask(miss, out.loc[miss, "title"].map(classify_scope))
        else:
            out["scope"] = scope
    return out


def _cninfo_search(keyword: str, start: str, end: str, page_size: int = 30, max_pages: int | None = None) -> list[dict]:
    import requests

    url = "http://www.cninfo.com.cn/new/fulltextSearch/full"
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "http://www.cninfo.com.cn/"})
    rows: list[dict] = []
    page = 1
    total_pages = 1
    while page <= total_pages:
        params = {
            "searchkey": keyword,
            "sdate": start,
            "edate": end,
            "isfulltext": "false",
            "sortName": "pubdate",
            "sortType": "desc",
            "pageNum": page,
            "pageSize": page_size,
        }
        data = None
        last_exc = None
        for attempt in range(4):
            try:
                r = sess.get(url, params=params, timeout=25)
                data = r.json()
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        if data is None:
            raise RuntimeError(f"cninfo 检索失败 keyword={keyword} page={page}: {last_exc}")
        if page == 1:
            total_pages = int(data.get("totalpages") or 0) or 1
            if max_pages:
                total_pages = min(total_pages, int(max_pages))
            logger.info("cninfo 关键词「%s」%s~%s 共 %s 条 / %d 页", keyword, start, end, data.get("totalRecordNum"), total_pages)
        anns = data.get("announcements") or []
        if not anns:
            break
        for a in anns:
            code = str(a.get("secCode") or "")
            ts = a.get("announcementTime")
            if not re.fullmatch(r"\d{6}", code) or ts is None:
                continue
            dt = pd.to_datetime(int(ts), unit="ms", utc=True).tz_convert("Asia/Shanghai")
            rows.append({
                "date": dt.strftime("%Y-%m-%d"),
                "code": code,
                "name": str(a.get("secName") or ""),
                "title": _strip_tags(str(a.get("announcementTitle") or "")),
                "category": keyword,
                "url": str(a.get("adjunctUrl") or ""),
                "scope": classify_scope(_strip_tags(str(a.get("announcementTitle") or ""))),
            })
        page += 1
        time.sleep(0.15)
    return rows


def fetch_investigation_events(
    cache_dir: Path,
    start: str,
    end: str,
    workers: int = 8,
    refresh: bool = False,
    max_pages: int | None = None,
) -> pd.DataFrame:
    """抓取立案/处罚公告事件并按公告日缓存（不逐日循环，按关键词全文检索分页）。"""
    inv_dir = Path(cache_dir) / "investigation"
    inv_dir.mkdir(parents=True, exist_ok=True)
    out_path = inv_dir / "events.parquet"
    meta_path = inv_dir / "events.meta.json"
    coverage = f"{start}_{end}"
    if not refresh and out_path.exists() and meta_path.exists():
        try:
            cov = str(json.loads(meta_path.read_text(encoding="utf-8")).get("coverage", ""))
            lo, hi = cov.split("_", 1)
            if lo <= start and hi >= end:
                df = pd.read_parquet(out_path)
                df["date"] = pd.to_datetime(df["date"])
                return normalize_scope(df)
        except Exception:  # noqa: BLE001
            pass
    rows: list[dict] = []
    for kw in SEARCH_TERMS:
        rows += _cninfo_search(kw, start, end, max_pages=max_pages)
    ev = pd.DataFrame(rows, columns=RAW_COLUMNS)
    if len(ev):
        ev["title"] = ev["title"].str.strip()
        ev["event_type"] = ev["title"].map(classify_title)
        ev = ev[ev["event_type"] != "other"].copy()
        ev["date"] = pd.to_datetime(ev["date"])
        ev = ev.sort_values(["date", "code", "title"]).drop_duplicates(["date", "code", "event_type", "title"]).reset_index(drop=True)
    else:
        ev["event_type"] = []
    ev.to_parquet(out_path, index=False)
    meta_path.write_text(json.dumps({"coverage": coverage, "rows": int(len(ev))}, ensure_ascii=False), encoding="utf-8")
    return ev


def investigation_stats(events: pd.DataFrame, dates: pd.DatetimeIndex, codes: list[str], u: dict) -> dict:
    """黑名单事件的量化统计（用于报告披露命中/排除数量）。"""
    if events is None or not len(events):
        return {"total": 0, "issuer": 0, "related": 0, "masked_stock_days": 0, "masked_codes": 0}
    ev = normalize_scope(events)
    stats = {
        "total": int(len(ev)),
        "issuer": int((ev["scope"] == "issuer").sum()),
        "related": int((ev["scope"] != "issuer").sum()),
        "investigation": int((ev["event_type"] == "investigation").sum()),
        "penalty": int((ev["event_type"] == "penalty").sum()),
    }
    mask = build_blacklist_mask(
        ev, dates, codes,
        cooldown_months=int(u.get("investigation_cooldown_months", 24)),
        include_penalty=bool(u.get("exclude_penalty", False)),
        penalty_cooldown_months=int(u.get("penalty_cooldown_months", 12)),
        include_related=bool(u.get("investigation_include_related", False)),
    )
    stats["masked_stock_days"] = int(mask.values.sum())
    stats["masked_codes"] = int(mask.any(axis=0).sum())
    return stats


def investigation_cache_covered(cache_dir: Path, start: str, end: str) -> bool:
    """检查本地公告缓存是否覆盖 [start, end] 区间（读取 events.meta.json）。"""
    meta_path = Path(cache_dir) / "investigation" / "events.meta.json"
    if not meta_path.exists():
        return False
    try:
        cov = json.loads(meta_path.read_text(encoding="utf-8")).get("coverage", "")
        if "_" not in cov:
            return False
        lo, hi = cov.split("_", 1)
        return lo <= start and hi >= end
    except Exception:  # noqa: BLE001
        return False


def load_investigation_events(cache_dir: Path, start: str, end: str) -> pd.DataFrame:
    """读取本地缓存的立案/处罚公告事件（不联网）。"""
    p = Path(cache_dir) / "investigation" / "events.parquet"
    if not p.exists():
        return pd.DataFrame(columns=RAW_COLUMNS + ["event_type"])
    ev = pd.read_parquet(p)
    if not len(ev):
        return ev
    ev = normalize_scope(ev)
    ev["date"] = pd.to_datetime(ev["date"])
    ev = ev[(ev["date"] >= pd.Timestamp(start)) & (ev["date"] <= pd.Timestamp(end))].reset_index(drop=True)
    return ev


def build_blacklist_mask(
    events: pd.DataFrame,
    dates: pd.DatetimeIndex,
    codes: list[str],
    cooldown_months: int = 24,
    include_penalty: bool = False,
    penalty_cooldown_months: int = 12,
    include_related: bool = False,
) -> pd.DataFrame:
    """把公告事件展开成 date × code 的 PIT 黑名单面板。

    - event_type == "investigation": 从公告日起 cooldown_months 个月内不可买；
    - event_type == "penalty" 且 include_penalty=True: 从公告日起 penalty_cooldown_months 个月不可买；
    - 只从 announcement_date <= T 开始生效（窗口起点是公告日）。
    """
    dates = pd.DatetimeIndex(dates)
    mask = pd.DataFrame(False, index=dates, columns=codes)
    if events is None or not len(events):
        return mask
    ev = normalize_scope(events)
    ev["date"] = pd.to_datetime(ev["date"])
    allowed = {"investigation"}
    if include_penalty:
        allowed.add("penalty")
    ev = ev[ev["event_type"].isin(allowed)]
    if not include_related:
        ev = ev[ev["scope"].astype(str) == "issuer"]
    if not len(ev):
        return mask
    code_pos = {str(c): i for i, c in enumerate(codes)}
    vals = np.zeros((len(dates), len(codes)), dtype=bool)
    for row in ev.itertuples(index=False):
        j = code_pos.get(str(row.code))
        if j is None:
            continue
        months = cooldown_months if row.event_type == "investigation" else penalty_cooldown_months
        start_dt = pd.Timestamp(row.date)
        end_dt = start_dt + pd.DateOffset(months=int(months))
        i0 = int(np.searchsorted(dates.values, np.datetime64(start_dt), side="left"))
        i1 = int(np.searchsorted(dates.values, np.datetime64(end_dt), side="left"))
        if i1 > i0:
            vals[i0:i1, j] = True
    return pd.DataFrame(vals, index=dates, columns=codes)
