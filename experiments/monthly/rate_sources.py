"""月頻短率的替代序列：修正 data/monthly/rate.csv 中停滯的加拿大與挪威。

原始檔 data/monthly/rate.csv 不改動。替代序列放在 data/monthly/rate_substitutes/，
每個序列一個 CSV（欄位 month,value，年化 %），由 VARIANTS 決定怎麼接：
    file    替代序列檔名
    start   從哪個月份開始用替代序列；之前沿用 rate.csv
    adjust  True：替代序列加上重疊期（start 以前）的平均水準差，只用 start 以前的資料

換資料來源（例如之後從 Datastream 匯出 CNTBB3M）：把同格式的 CSV 放進該資料夾，改 VARIANTS 的 file 即可。

重建替代序列與重疊期比對（overlap.csv）：
    python experiments/monthly/rate_sources.py [--src D:/Code/FX-predect-v2-main/fx/data]
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / "data" / "monthly" / "rate_substitutes"

CAD = {"file": "canada_tbill3m_prev_month_end.csv", "start": "2021-10", "adjust": False}
NOK = "norway_interbank3m_month_start.csv"
VARIANTS = {
    "original": {},
    "substitute": {"canada": CAD, "norway": {"file": NOK, "start": "1995-01", "adjust": False}},
    # 穩健性檢查：挪威只換停滯的部分，並校正 deposit 與 interbank 的水準差
    "substitute_splice": {"canada": CAD, "norway": {"file": NOK, "start": "2014-01", "adjust": True}},
}
DEFAULT = "substitute"


def apply(rate, variant=DEFAULT, folder=SUB):
    """rate：index 為 'YYYY-MM' 的短率寬表。回傳換好序列的副本。"""
    out = rate.copy()
    for c, v in VARIANTS[variant].items():
        s = pd.read_csv(Path(folder) / v["file"], index_col="month")["value"].reindex(out.index)
        use = out.index >= v["start"]
        if v["adjust"]:
            s = s + (rate[c] - s)[~use].mean()
        missing = use & rate[c].notna() & s.isna()
        if missing.any():
            raise ValueError(f"{v['file']} 在 {list(out.index[missing])} 缺值")
        out.loc[use, c] = s[use].where(rate.loc[use, c].notna())     # 不改變各月是否有值，樣本才可比
    return out


def build(src):
    from build_panel import _read
    feat = _read(Path(src) / "organized_data/raw_data/feature.csv", "Date")
    cad = feat["CN INTEREST RATE: 3 MONTH TREASURY BILLS (END MONTH) NADJ"].astype(float).shift(1)
    d = pd.read_csv(ROOT / "data" / "interest_rate.csv", na_values=["NA"])
    nok = pd.Series(d["NORWAY INTERBANK 3 MONTH DELAYED - OFFERED RATE"].astype(float).to_numpy(),
                    index=pd.PeriodIndex(pd.to_datetime(d["Date"]), freq="M")).dropna()
    out = {CAD["file"]: cad, NOK: nok.groupby(level=0).first()}
    SUB.mkdir(parents=True, exist_ok=True)
    for f, s in out.items():
        s = s.dropna().loc["1990-01":"2023-10"]
        s.index = s.index.astype(str)
        s.rename_axis("month").rename("value").to_csv(SUB / f, float_format="%.6g")


def overlap(rate):
    """原序列停滯以前，替代序列和原序列的差異。"""
    rows = []
    for c, f, last in (("canada", CAD["file"], "2021-09"), ("norway", NOK, "2013-12")):
        s = pd.read_csv(SUB / f, index_col="month")["value"]
        x = pd.concat([rate[c], s], axis=1, keys=["o", "s"])
        n_missing = int((x.o.notna() & x.s.isna())[s.index[0]:].sum())
        x = x.dropna().loc[:last]
        e = x.s - x.o
        rows.append({"currency": c, "file": f, "series_start": s.index[0], "series_end": s.index[-1],
                     "missing_after_start": n_missing, "overlap_start": x.index[0], "overlap_end": x.index[-1],
                     "n": len(x), "mean_diff": e.mean(), "median_diff": e.median(),
                     "max_abs_diff": e.abs().max(), "max_abs_diff_month": e.abs().idxmax(),
                     "corr_level": x.corr().iloc[0, 1], "corr_monthly_change": x.diff().corr().iloc[0, 1]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="D:/Code/FX-predect-v2-main/fx/data")
    build(ap.parse_args().src)
    rate = pd.read_csv(ROOT / "data" / "monthly" / "rate.csv", index_col="month")
    o = overlap(rate)
    o.to_csv(SUB / "overlap.csv", index=False, float_format="%.6g")
    print(o.T.to_string())


if __name__ == "__main__":
    main()
