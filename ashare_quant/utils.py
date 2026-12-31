"""通用工具：重试、日期、日志。"""
from __future__ import annotations

import logging
import time
from typing import Callable, Iterable, TypeVar

import pandas as pd

T = TypeVar("T")

logger = logging.getLogger("ashare_quant")


def setup_logging(verbose: bool = True) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def retry_call(
    fn: Callable[..., T],
    *args,
    max_retries: int = 3,
    wait: float = 1.5,
    what: str = "",
    **kwargs,
) -> T:
    """带指数退避的重试包装。最后一次失败时抛出原始异常。"""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(wait * (2 ** attempt))
                logger.warning("%s 第 %d 次失败: %s，重试中", what, attempt + 1, exc)
    assert last_exc is not None
    raise last_exc


def normalize_code(code: str) -> str:
    """把 sh.600000 / 600000.SH / 600000 统一为 6 位数字代码。"""
    s = str(code).strip().lower()
    for prefix in ("sh.", "sz.", "bj.", "sh", "sz", "bj"):
        if s.startswith(prefix) and len(s) > 6:
            s = s[len(prefix):]
    s = s.replace(".sh", "").replace(".sz", "").replace(".bj", "")
    s = s.replace(".", "")
    return s.zfill(6) if s.isdigit() else s


def to_sina_symbol(code: str) -> str:
    c = normalize_code(code)
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("4", "8")) or c.startswith("92"):
        return f"bj{c}"
    return f"sz{c}"


def trade_dates_between(calendar: Iterable, start: str, end: str) -> list[pd.Timestamp]:
    cal = pd.DatetimeIndex(pd.to_datetime(list(calendar)))
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return list(cal[(cal >= s) & (cal <= e)])
