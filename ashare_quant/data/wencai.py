"""可选的问财（pywencai）适配器：默认关闭，需要额外依赖且接口稳定性一般。

启用方式：pip install pywencai，并在配置里设置 data.wencai_enabled: true。
"""
from __future__ import annotations

from typing import Any

import pandas as pd


def is_available() -> bool:
    try:
        import pywencai  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def query_wencai(query: str, enabled: bool = False, **kwargs: Any) -> pd.DataFrame:
    if not enabled:
        raise RuntimeError("pywencai 适配器默认关闭；请设置 data.wencai_enabled: true 并安装 pywencai 后重试")
    try:
        import pywencai
    except ImportError as exc:
        raise RuntimeError("未安装 pywencai，请先 pip install pywencai") from exc
    df = pywencai.get(query=query, loop=True, **kwargs)
    if df is None:
        return pd.DataFrame()
    return df
