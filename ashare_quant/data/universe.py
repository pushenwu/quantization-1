"""股票池板块规则（静态、按代码前缀判断）。

主板口径：
  - 沪市主板：600/601/603/605（60xxxx）
  - 深市主板：000/001（以及 2021 年中小板并入深主板后的 002/003）
  - 排除：创业板 300/301、科创板 688/689、北交所（4/8/92 开头）、B 股（900/200）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SH_MAIN_PREFIX = ("600", "601", "603", "605")
SZ_MAIN_PREFIX = ("000", "001")
SZ_MAIN_MERGED_PREFIX = ("002", "003")
EXCLUDED_PREFIX = ("300", "301", "688", "689", "4", "8", "92", "900", "200")


def board_label(code: str) -> str:
    c = str(code).zfill(6)
    if c.startswith(SH_MAIN_PREFIX):
        return "沪主板"
    if c.startswith(SZ_MAIN_PREFIX):
        return "深主板"
    if c.startswith(SZ_MAIN_MERGED_PREFIX):
        return "深主板(原中小板)"
    if c.startswith(("300", "301")):
        return "创业板"
    if c.startswith(("688", "689")):
        return "科创板"
    if c.startswith(("4", "8", "92")):
        return "北交所"
    if c.startswith(("900", "200")):
        return "B股"
    return "其他"


def is_main_board(code: str, include_002: bool = True) -> bool:
    c = str(code).zfill(6)
    if c.startswith(SH_MAIN_PREFIX) or c.startswith(SZ_MAIN_PREFIX):
        return True
    if include_002 and c.startswith(SZ_MAIN_MERGED_PREFIX):
        return True
    return False


def main_board_mask(codes, include_002: bool = True) -> np.ndarray:
    return np.array([is_main_board(c, include_002=include_002) for c in codes], dtype=bool)


def main_board_columns(columns, include_002: bool = True) -> list[str]:
    return [c for c in columns if is_main_board(c, include_002=include_002)]


def board_summary(codes) -> pd.Series:
    return pd.Series([board_label(c) for c in codes]).value_counts()
