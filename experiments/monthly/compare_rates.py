"""修正短率前後的月頻結果對照（需先跑 run_monthly.py 的三種 --rates）。

輸出 results_monthly/rate_fix_comparison.csv：用到利差的模型，各期間、各視野的 RMSE 比與單尾 p 值。
用法：python experiments/monthly/compare_rates.py
"""
from pathlib import Path

import pandas as pd

import rate_sources

OUT = Path(__file__).resolve().parents[1] / "results_monthly"
MODELS = ["uip_theory", "uip_each", "taylor_panel", "taylor_each", "ppp_taylor_panel", "combo"]


def main():
    parts = []
    for v in rate_sources.VARIANTS:
        d = OUT if v == rate_sources.DEFAULT else OUT / f"rates_{v}"
        p = pd.concat([pd.read_csv(d / "panel_main.csv").assign(period="all"),
                       pd.read_csv(d / "panel_subperiod.csv")])
        p = p[p.model.isin(MODELS)].set_index(["period", "model", "h"])[["rmse_ratio", "dm_p", "cw_p"]]
        parts.append(p.add_suffix(f"_{v}"))
    c = pd.concat(parts, axis=1)
    c.to_csv(OUT / "rate_fix_comparison.csv", float_format="%.6g")
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.max_columns", 20):
        print(c.round(3).to_string())


if __name__ == "__main__":
    main()
