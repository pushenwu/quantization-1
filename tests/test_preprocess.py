import numpy as np
import pandas as pd

from ashare_quant.factors.preprocess import neutralize, preprocess_factor, winsorize_mad, zscore


def test_winsorize_mad_clips_extremes():
    df = pd.DataFrame([[1, 2, 3, 4, 5, 1000.0]], columns=list("abcdef"))
    out = winsorize_mad(df, k=5.0)
    assert out.iloc[0, -1] < 1000.0
    assert out.iloc[0, 0] == 1.0


def test_zscore_zero_mean_unit_std():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(5, 200)))
    z = zscore(df)
    assert np.allclose(z.mean(axis=1).abs().values, 0, atol=1e-6)
    assert np.allclose(z.std(axis=1).values, 1, atol=1e-6)


def test_neutralize_removes_industry_and_size():
    rng = np.random.default_rng(1)
    n = 600
    codes = [f"{i:06d}" for i in range(n)]
    industry = pd.Series(rng.choice(["A", "B", "C", "D"], size=n), index=codes)
    size = pd.DataFrame([rng.normal(10, 1, size=n)], columns=codes, index=pd.DatetimeIndex(["2024-01-02"]))
    raw = pd.DataFrame([rng.normal(0, 1, size=n) + size.iloc[0].values * 0.5 +
                        industry.map({"A": 1.0, "B": -1.0, "C": 0.5, "D": 0.0}).values],
                       columns=codes, index=size.index)
    out = neutralize(raw, industry=industry, size=size)
    row = out.iloc[0]
    for ind, g in row.groupby(industry):
        assert abs(g.mean()) < 1e-6
    x = size.iloc[0] - size.iloc[0].mean()
    assert abs((row * x).sum()) < 1e-6


def test_preprocess_factor_preserves_nan():
    rng = np.random.default_rng(2)
    raw = pd.DataFrame(rng.normal(size=(3, 100)))
    raw.iloc[0, 0] = np.nan
    z = preprocess_factor(raw, do_neutralize=False)
    assert np.isnan(z.iloc[0, 0])
