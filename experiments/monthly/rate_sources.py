"""月頻短率的替代序列：修正 data/monthly/rate.csv 中停滯的加拿大與挪威。

原始檔 data/monthly/rate.csv 不改動。替代序列放在 data/monthly/rate_substitutes/，
每個序列一個 CSV（欄位 month,value，年化 %），由 VARIANTS 決定怎麼接：
    file    替代序列檔名
    start   從哪個月份開始用替代序列；之前沿用 rate.csv
    adjust  True：替代序列加上重疊期（start 以前）的平均水準差，只用 start 以前的資料

換資料來源（例如之後從 Datastream 匯出 CNTBB3M）：
    1. 把 CSV 放進該資料夾，用新檔名。month 為 YYYY-MM，value 為年化 %，每月一筆、取月初值
       （日頻資料先自行轉換），需涵蓋 start～2023-09。
    2. 改 VARIANTS 的 file（CAD 或 NOK 的 "file"）。
    3. 執行本腳本重做重疊期比對（overlap.csv），再重跑 run_monthly.py。

用法：
    python experiments/monthly/rate_sources.py            只比對目前 VARIANTS 使用的檔案，不改動任何序列
    python experiments/monthly/rate_sources.py --build    從 Datastream 原始檔重建 BUILT 的兩個檔（只寫這兩個檔）
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / "data" / "monthly" / "rate_substitutes"

# --build 的輸出檔名，固定不變；和 VARIANTS 要讀的檔名分開，換來源時才不會被覆寫
BUILT = {"canada": "canada_tbill3m_prev_month_end.csv", "norway": "norway_interbank3m_month_start.csv"}
STALE_FROM = {"canada": "2021-10", "norway": "2014-01"}      # rate.csv 停滯的起始月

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


def build(src, folder=SUB):
    from build_panel import _read
    feat = _read(Path(src) / "organized_data/raw_data/feature.csv", "Date")
    cad = feat["CN INTEREST RATE: 3 MONTH TREASURY BILLS (END MONTH) NADJ"].astype(float).shift(1)
    d = pd.read_csv(ROOT / "data" / "interest_rate.csv", na_values=["NA"])
    nok = pd.Series(d["NORWAY INTERBANK 3 MONTH DELAYED - OFFERED RATE"].astype(float).to_numpy(),
                    index=pd.PeriodIndex(pd.to_datetime(d["Date"]), freq="M")).dropna()
    out = {BUILT["canada"]: cad, BUILT["norway"]: nok.groupby(level=0).first()}
    Path(folder).mkdir(parents=True, exist_ok=True)
    for f, s in out.items():
        s = s.dropna().loc["1990-01":"2023-10"]
        s.index = s.index.astype(str)
        s.rename_axis("month").rename("value").to_csv(Path(folder) / f, float_format="%.6g")


def overlap(rate, variant=DEFAULT, folder=SUB):
    """原序列停滯以前，目前使用的替代序列和原序列的差異。"""
    rows = []
    for c, v in VARIANTS[variant].items():
        f = v["file"]
        s = pd.read_csv(Path(folder) / f, index_col="month")["value"]
        x = pd.concat([rate[c], s], axis=1, keys=["o", "s"])
        n_missing = int((x.o.notna() & x.s.isna())[s.index[0]:].sum())
        x = x.dropna()
        x = x[x.index < STALE_FROM[c]]
        e = x.s - x.o
        rows.append({"currency": c, "file": f, "series_start": s.index[0], "series_end": s.index[-1],
                     "missing_after_start": n_missing, "overlap_start": x.index[0], "overlap_end": x.index[-1],
                     "n": len(x), "mean_diff": e.mean(), "median_diff": e.median(),
                     "max_abs_diff": e.abs().max(), "max_abs_diff_month": e.abs().idxmax(),
                     "corr_level": x.corr().iloc[0, 1], "corr_monthly_change": x.diff().corr().iloc[0, 1]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="從原始檔重建 BUILT 的兩個檔")
    ap.add_argument("--src", default="D:/Code/FX-predect-v2-main/fx/data")
    args = ap.parse_args()
    if args.build:
        build(args.src)
    rate = pd.read_csv(ROOT / "data" / "monthly" / "rate.csv", index_col="month")
    o = overlap(rate)
    o.to_csv(SUB / "overlap.csv", index=False, float_format="%.6g")
    print(o.T.to_string())


if __name__ == "__main__":
    main()
