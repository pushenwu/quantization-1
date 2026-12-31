"""数据源适配器：akshare 主源 + baostock 兜底 + 磁盘缓存。

所有对外数据都带统一列名和统一日期格式（YYYY-MM-DD）。
缓存按标的/类别落盘为 parquet（不可用时退回 csv），默认路径为线上数据，
合成数据生成器见 ashare_quant/synth.py（用于离线 CI smoke test）。
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from ashare_quant.utils import normalize_code, retry_call

logger = logging.getLogger("ashare_quant.data")

BAR_COLUMNS = [
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "amplitude",
    "pct_chg",
    "turnover",
]

EVENT_COLUMNS = ["date", "code", "category", "sub_type", "direction", "strength", "source"]

_POPULARITY_SKIP = False


class DataSourceError(RuntimeError):
    pass


def _read_table(path: Path) -> pd.DataFrame | None:
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception:  # noqa: BLE001
            pass
    csv_path = path.with_suffix(".csv")
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None


def _empty_marker_covers(path: Path, start: str, end: str) -> bool:
    """判断 .empty 负缓存是否覆盖请求区间；旧的无内容标记按全区间处理。"""
    mp = path.with_suffix(".empty")
    if not mp.exists():
        return False
    try:
        txt = mp.read_text(encoding="utf-8").strip()
        if not txt:
            return False
        m = __import__("json").loads(txt)
        lo, hi = str(m.get("start", "")), str(m.get("end", ""))
        return bool(lo and hi and lo <= start and hi >= end)
    except Exception:  # noqa: BLE001
        return False


def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except Exception:  # noqa: BLE001
        df.to_csv(path.with_suffix(".csv"), index=False, encoding="utf-8-sig")


class AkshareSource:
    """akshare 线上数据适配器。任何接口失败都会重试，失败后返回空并记录日志。"""

    def __init__(self, cfg: dict[str, Any]):
        dc = cfg["data"]
        self.cache_dir = Path(dc["cache_dir"])
        self.max_retries = int(dc.get("max_retries", 3))
        self.retry_wait = float(dc.get("retry_wait", 1.5))
        self.workers = int(dc.get("workers", 6))
        self.bar_source = str(dc.get("bar_source", "auto"))
        self._ak = None

    @property
    def ak(self):
        if self._ak is None:
            import akshare as ak

            self._ak = ak
        return self._ak

    def _call(self, fn: Callable, *args, what: str = "", **kwargs):
        return retry_call(
            fn,
            *args,
            max_retries=self.max_retries,
            wait=self.retry_wait,
            what=what,
            **kwargs,
        )

    def _call_once(self, fn: Callable, *args, what: str = "", **kwargs):
        """THS 板块指数接口不稳定，单次尝试并快速跳过，避免阻塞主流程。"""
        return retry_call(fn, *args, max_retries=1, wait=0.5, what=what, **kwargs)

    # ---------------- 基础元数据 ----------------
    def stock_list(self, refresh: bool = False) -> pd.DataFrame:
        path = self.cache_dir / "meta" / "stock_list.parquet"
        if not refresh:
            cached = _read_table(path)
            if cached is not None and len(cached):
                cached["code"] = cached["code"].astype(str).str.zfill(6)
                return cached
        df = self._call(self.ak.stock_info_a_code_name, what="stock_info_a_code_name")
        df = df.rename(columns={"code": "code", "name": "name"})
        df["code"] = df["code"].astype(str).str.zfill(6)
        _write_table(df, path)
        return df

    def trade_calendar(
        self, start: str | None = None, end: str | None = None, refresh: bool = False
    ) -> pd.DatetimeIndex:
        path = self.cache_dir / "meta" / "trade_calendar.parquet"
        cal = None
        if not refresh:
            cached = _read_table(path)
            if cached is not None and len(cached):
                cal = pd.DatetimeIndex(pd.to_datetime(cached["trade_date"]))
                lo, hi = cal.min(), cal.max()
                if (start and lo > pd.Timestamp(start)) or (end and hi < pd.Timestamp(end)):
                    cal = None
        if cal is None:
            df = self._call(self.ak.tool_trade_date_hist_sina, what="tool_trade_date_hist_sina")
            df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
            _write_table(df, path)
            cal = pd.DatetimeIndex(pd.to_datetime(df["trade_date"]))
        if start:
            cal = cal[cal >= pd.Timestamp(start)]
        if end:
            cal = cal[cal <= pd.Timestamp(end)]
        return cal

    # ---------------- 日线行情 ----------------
    def _normalize_bars(self, df: pd.DataFrame, code: str) -> pd.DataFrame:
        colmap = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "振幅": "amplitude",
            "涨跌幅": "pct_chg",
            "换手率": "turnover",
            "date": "date",
            "open": "open",
            "close": "close",
            "high": "high",
            "low": "low",
            "volume": "volume",
            "amount": "amount",
            "amplitude": "amplitude",
            "pct_chg": "pct_chg",
            "turnover": "turnover",
        }
        out = df.rename(columns=colmap)
        out["code"] = str(code).zfill(6)
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        for c in ["open", "high", "low", "close", "volume", "amount", "amplitude", "pct_chg", "turnover"]:
            if c not in out.columns:
                out[c] = float("nan")
            out[c] = pd.to_numeric(out[c], errors="coerce")
        out = out[BAR_COLUMNS].dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
        # 补算 sina 源没有的 pct_chg / amplitude
        if out["pct_chg"].isna().all():
            out["pct_chg"] = out["close"].pct_change(fill_method=None) * 100.0
        if out["amplitude"].isna().all():
            prev = out["close"].shift(1)
            out["amplitude"] = (out["high"] - out["low"]) / prev * 100.0
        return out

    def _bars_em(self, code: str, start: str, end: str, adj: str, tries: int | None = None) -> pd.DataFrame:
        call = self._call if tries is None else (lambda fn, **kw: retry_call(fn, max_retries=tries, wait=self.retry_wait, **kw))
        df = call(
            self.ak.stock_zh_a_hist,
            symbol=code,
            period="daily",
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust=adj,
            what=f"stock_zh_a_hist {code}",
        )
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=BAR_COLUMNS)
        return self._normalize_bars(df, code)

    def _bars_sina(self, code: str, start: str, end: str, adj: str) -> pd.DataFrame:
        sym = ("sh" if code.startswith(("6", "9")) else "sz") + code
        df = self._call(
            self.ak.stock_zh_a_daily,
            symbol=sym,
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust=adj if adj in ("qfq", "hfq") else "",
            what=f"stock_zh_a_daily {code}",
        )
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=BAR_COLUMNS)
        out = self._normalize_bars(df, code)
        if "turnover" in df.columns:
            t = pd.to_numeric(df["turnover"], errors="coerce").values
            # sina 换手率为小数，统一成百分数（与东财 换手率% 口径一致）
            out["turnover"] = t * 100.0 if pd.Series(t).dropna().max() < 1.0 else t
        return out

    def _bars_tx(self, code: str, start: str, end: str, adj: str) -> pd.DataFrame:
        sym = ("sh" if code.startswith(("6", "9")) else "sz") + code
        df = self._call(
            self.ak.stock_zh_a_hist_tx,
            symbol=sym,
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust=adj if adj in ("qfq", "hfq") else "",
            what=f"stock_zh_a_hist_tx {code}",
        )
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=BAR_COLUMNS)
        return self._normalize_bars(df, code)

    def daily_bar(
        self,
        code: str,
        start: str,
        end: str,
        adjust: str = "qfq",
        refresh: bool = False,
    ) -> pd.DataFrame:
        code = normalize_code(code)
        adj = {"qfq": "qfq", "hfq": "hfq", "none": "", "": ""}.get(adjust, adjust)
        path = self.cache_dir / "bars" / (adj or "raw") / f"{code}.parquet"
        if not refresh:
            cached = _read_table(path)
            if cached is not None and len(cached):
                cached["date"] = cached["date"].astype(str)
                lo, hi = cached["date"].min(), cached["date"].max()
                # 缓存覆盖判断：优先读取 sidecar coverage（记录了当初请求的区间，适配上市晚于起点的股票）；
                # 无 sidecar 时退回按实际首末日期严格覆盖。
                meta_path = path.with_suffix(".meta.json")
                has_meta = False
                cov_start, cov_end = lo, hi
                if meta_path.exists():
                    try:
                        import json as _json
                        m = _json.loads(meta_path.read_text(encoding="utf-8"))
                        cov_start = str(m.get("start", lo))
                        cov_end = str(m.get("end", hi))
                        has_meta = True
                    except Exception:  # noqa: BLE001
                        has_meta = False
                if has_meta:
                    end_ok = cov_end >= end
                    start_ok = cov_start <= start
                else:
                    end_ok = hi >= end
                    start_ok = lo <= start
                if start_ok and end_ok:
                    m = cached[(cached["date"] >= start) & (cached["date"] <= end)]
                    return m.reset_index(drop=True)
            if _empty_marker_covers(path, start, end):
                return pd.DataFrame(columns=BAR_COLUMNS)
        chain = self.bar_source
        if chain == "auto":
            order = ["em", "sina", "tx"]
        elif chain == "sina":
            order = ["sina", "em", "tx"]
        else:
            order = [chain]
        out = None
        last_err: Exception | None = None
        for src_name in order:
            try:
                if src_name == "em":
                    out = self._bars_em(code, start, end, adj, tries=1 if order.index("em") < len(order) - 1 else None)
                elif src_name == "sina":
                    out = self._bars_sina(code, start, end, adj)
                elif src_name == "tx":
                    out = self._bars_tx(code, start, end, adj)
                else:
                    raise ValueError(f"未知行情源: {src_name}")
                if out is not None and len(out):
                    break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning("行情源 %s 拉取 %s 失败: %s", src_name, code, exc)
        if (out is None or not len(out)) and last_err is not None:
            raise last_err
        if out is None or not len(out):
            return pd.DataFrame(columns=BAR_COLUMNS)
        prev = _read_table(path)
        if prev is not None and len(prev):
            merged = pd.concat([prev, out], ignore_index=True)
            merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date")
            out = merged
        _write_table(out, path)
        empty_marker = path.with_suffix(".empty")
        if empty_marker.exists():
            try:
                empty_marker.unlink()
            except Exception:  # noqa: BLE001
                pass
        try:
            import json as _json
            meta_path = path.with_suffix(".meta.json")
            old_m = {}
            if meta_path.exists():
                old_m = _json.loads(meta_path.read_text(encoding="utf-8"))
            old_start = str(old_m.get("start", start))
            old_end = str(old_m.get("end", end))
            meta_path.write_text(_json.dumps({"start": min(old_start, start), "end": max(old_end, end)}), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        return out[(out["date"] >= start) & (out["date"] <= end)].reset_index(drop=True)

    def fetch_all_bars(
        self,
        codes: list[str],
        start: str,
        end: str,
        adjust: str = "qfq",
        force: bool = False,
    ) -> tuple[pd.DataFrame, list[dict]]:
        frames: list[pd.DataFrame] = []
        failures: list[dict] = []

        adj_dir = self.cache_dir / "bars" / ({"qfq": "qfq", "hfq": "hfq", "none": "", "": ""}.get(adjust, adjust) or "raw")

        def _one(code: str):
            try:
                df = self.daily_bar(code, start, end, adjust=adjust, refresh=force)
                if df is None or not len(df):
                    # 无行情（未上市/长期停牌等）写带覆盖区间的空标记，避免每次重试
                    mp = adj_dir / f"{normalize_code(code)}.empty"
                    mp.parent.mkdir(parents=True, exist_ok=True)
                    mp.write_text(__import__("json").dumps({"start": start, "end": end}), encoding="utf-8")
                return code, df, None
            except Exception as exc:  # noqa: BLE001
                return code, None, f"{type(exc).__name__}: {exc}"

        if force:
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                futs = [ex.submit(_one, c) for c in codes]
                for fut in as_completed(futs):
                    code, df, err = fut.result()
                    if err:
                        failures.append({"code": code, "error": err})
                    elif df is not None and len(df):
                        frames.append(df)
        else:
            # 缓存命中就走本地（几乎瞬时），只对缺缓存的并发拉取
            missing = []
            for c in codes:
                adj = {"qfq": "qfq", "hfq": "hfq", "none": "", "": ""}.get(adjust, adjust)
                p = self.cache_dir / "bars" / (adj or "raw") / f"{normalize_code(c)}.parquet"
                if _read_table(p) is None and not _empty_marker_covers(p, start, end):
                    missing.append(c)
                else:
                    try:
                        df = self.daily_bar(c, start, end, adjust=adjust)
                        if len(df):
                            frames.append(df)
                    except Exception as exc:  # noqa: BLE001
                        failures.append({"code": c, "error": str(exc)})
            if missing:
                logger.info("缓存未命中 %d 只，开始并发拉取", len(missing))
                with ThreadPoolExecutor(max_workers=self.workers) as ex:
                    futs = [ex.submit(_one, c) for c in missing]
                    for fut in as_completed(futs):
                        code, df, err = fut.result()
                        if err:
                            failures.append({"code": code, "error": err})
                        elif df is not None and len(df):
                            frames.append(df)

        if not frames:
            return pd.DataFrame(columns=BAR_COLUMNS), failures
        all_df = pd.concat(frames, ignore_index=True)
        all_df = all_df.drop_duplicates(subset=["date", "code"], keep="last")
        return all_df.reset_index(drop=True), failures

    # ---------------- 指数 ----------------
    def index_daily(
        self, symbol: str = "sh000300", start: str | None = None, end: str | None = None, refresh: bool = False
    ) -> pd.DataFrame:
        path = self.cache_dir / "index" / f"{symbol}.parquet"
        cached = None if refresh else _read_table(path)
        need_fetch = cached is None or not len(cached)
        if not need_fetch:
            cached["date"] = cached["date"].astype(str)
            lo, hi = cached["date"].min(), cached["date"].max()
            if start and lo > start:
                need_fetch = True
            if end and hi < end:
                need_fetch = True
        if not need_fetch:
            m = cached
            if start:
                m = m[m["date"] >= start]
            if end:
                m = m[m["date"] <= end]
            return m.reset_index(drop=True)
        df = self._call(self.ak.stock_zh_index_daily, symbol=symbol, what=f"stock_zh_index_daily {symbol}")
        out = df.rename(columns={"date": "date"}).copy()
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        for c in ["open", "high", "low", "close", "volume"]:
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce")
        out = out[["date", "open", "high", "low", "close", "volume"]].sort_values("date")
        _write_table(out, path)
        return out.reset_index(drop=True)

    # ---------------- 行业分类 ----------------
    def industry_map(self, refresh: bool = False) -> pd.DataFrame:
        """股票 → 行业映射（当前快照口径）。

        数据源顺序：baostock 证监会行业分类（一次调用拿全市场）→ THS 行业名（无成分）
        → 兜底为“未分类”。akshare 的东财行业成分接口（stock_board_industry_cons_em）
        在本机探测中因 push2 域名 SSL 不稳定频繁失败，故不作为主源。
        """
        path = self.cache_dir / "meta" / "industry_map.parquet"
        if not refresh:
            cached = _read_table(path)
            if cached is not None and len(cached):
                cached["code"] = cached["code"].astype(str).str.zfill(6)
                return cached
        df = None
        try:
            df = self._industry_from_baostock()
        except Exception as exc:  # noqa: BLE001
            logger.warning("baostock 行业分类失败: %s", exc)
        if df is None or not len(df):
            logger.warning("行业分类全部失败，使用“未分类”兜底")
            sl = self.stock_list()
            df = pd.DataFrame({"code": sl["code"], "industry": "未分类"})
        df["industry"] = df["industry"].fillna("未分类").replace("", "未分类")
        _write_table(df[["code", "industry"]], path)
        return df[["code", "industry"]]

    def _industry_from_baostock(self) -> pd.DataFrame:
        import baostock as bs

        lg = bs.login()
        if lg.error_code != "0":
            raise DataSourceError(f"baostock login failed: {lg.error_msg}")
        try:
            rs = bs.query_stock_industry()
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            raw = pd.DataFrame(rows, columns=rs.fields)
        finally:
            bs.logout()
        if raw is None or raw.empty:
            raise DataSourceError("baostock query_stock_industry empty")
        raw["code"] = raw["code"].map(normalize_code)
        raw["industry"] = raw["industry"].astype(str).str.strip()
        raw["industry"] = raw["industry"].replace("", "未分类")
        return raw[["code", "industry"]].drop_duplicates("code")

    # ---------------- THS 板块指数 ----------------
    def _covered_by_meta(self, meta_path: Path, start: str, end: str) -> bool:
        import json

        if not meta_path.exists():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False
        return meta.get("start", "9999") <= start and meta.get("end", "0000") >= end

    def _write_meta(self, meta_path: Path, start: str, end: str, extra: dict | None = None) -> None:
        import json

        meta = {"start": start, "end": end}
        if extra:
            meta.update(extra)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    def ths_industry_indices(self, start: str, end: str, refresh: bool = False) -> pd.DataFrame:
        """同花顺行业板块指数日线（板块动量与资金流）。"""
        path = self.cache_dir / "ths" / "industry_indices.parquet"
        if not refresh and self._covered_by_meta(path.with_suffix(".meta.json"), start, end):
            cached = _read_table(path)
            if cached is not None and len(cached):
                cached["date"] = cached["date"].astype(str)
                return cached[(cached["date"] >= start) & (cached["date"] <= end)]
        names = self._call(self.ak.stock_board_industry_name_ths, what="ths industry name")
        frame_list = names["name"].tolist()

        def _one_board(name: str):
            try:
                df = self._call_once(
                    self.ak.stock_board_industry_index_ths,
                    symbol=name,
                    start_date=start.replace("-", ""),
                    end_date=end.replace("-", ""),
                    what=f"ths industry index {name}",
                )
                df = df.rename(
                    columns={
                        "日期": "date",
                        "开盘价": "open",
                        "最高价": "high",
                        "最低价": "low",
                        "收盘价": "close",
                        "成交量": "volume",
                        "成交额": "amount",
                    }
                )
                df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                df["board"] = name
                return df[["date", "board", "close", "volume", "amount"]]
            except Exception as exc:  # noqa: BLE001
                logger.warning("THS 行业指数 %s 失败: %s", name, exc)
                return None

        frames = []
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            for res in ex.map(_one_board, frame_list):
                if res is not None and len(res):
                    frames.append(res)
        if not frames:
            return pd.DataFrame(columns=["date", "board", "close", "volume", "amount"])
        out = pd.concat(frames, ignore_index=True)
        _write_table(out, path)
        self._write_meta(path.with_suffix(".meta.json"), start, end)
        return out

    def ths_concept_indices(
        self, concepts: list[str], start: str, end: str, refresh: bool = False
    ) -> pd.DataFrame:
        import hashlib

        key = hashlib.md5("|".join(concepts).encode("utf-8")).hexdigest()[:8]
        path = self.cache_dir / "ths" / f"concept_indices_{key}.parquet"
        if not refresh and self._covered_by_meta(path.with_suffix(".meta.json"), start, end):
            cached = _read_table(path)
            if cached is not None and len(cached):
                cached["date"] = cached["date"].astype(str)
                return cached[(cached["date"] >= start) & (cached["date"] <= end)]
        frames = []
        for name in concepts:
            try:
                df = self._call_once(
                    self.ak.stock_board_concept_index_ths,
                    symbol=name,
                    start_date=start.replace("-", ""),
                    end_date=end.replace("-", ""),
                    what=f"ths concept index {name}",
                )
                df = df.rename(
                    columns={
                        "日期": "date",
                        "开盘价": "open",
                        "最高价": "high",
                        "最低价": "low",
                        "收盘价": "close",
                        "成交量": "volume",
                        "成交额": "amount",
                    }
                )
                df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                df["board"] = name
                frames.append(df[["date", "board", "close", "volume", "amount"]])
            except Exception as exc:  # noqa: BLE001
                logger.warning("THS 概念指数 %s 失败: %s", name, exc)
        if not frames:
            return pd.DataFrame(columns=["date", "board", "close", "volume", "amount"])
        out = pd.concat(frames, ignore_index=True)
        _write_table(out, path)
        self._write_meta(path.with_suffix(".meta.json"), start, end, {"concepts": list(concepts)})
        return out


def _today_str() -> str:
    return time.strftime("%Y-%m-%d")
