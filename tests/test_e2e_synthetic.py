import json
from pathlib import Path

import pandas as pd

from ashare_quant.cli import main


def test_pipeline_synthetic_end_to_end(tmp_path, monkeypatch):
    out = tmp_path / "out"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        """
data:
  source: synthetic
  end_date: "2026-12-26"
  synthetic_n_stocks: 60
  synthetic_n_days: 420
backtest:
  start_date: "2025-10-01"
  end_date: "2026-12-26"
  warmup_start: "2025-01-01"
  top_n: 10
  rebalance_days: 10
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(Path(__file__).resolve().parent.parent)
    main(["pipeline", "--config", str(cfg_path), "--source", "synthetic", "--out", str(out)])
    assert (out / "backtest_report.md").exists()
    assert (out / "backtest_report.html").exists()
    assert (out / "ic_report.md").exists()
    assert (out / "equity_curve.csv").exists()
    assert (out / "top_candidates.csv").exists()
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["params"]["top_n"] == 10
    assert summary["metrics"]["n_days"] > 20
    top = pd.read_csv(out / "top_candidates.csv")
    assert len(top) == 10
    md = (out / "backtest_report.md").read_text(encoding="utf-8")
    assert "回测区间" in md and "预热期" in md and "前复权" in md
