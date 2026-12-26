"""日頻：每個起點都重新估計的樣本外回測（fxlib/rolling.py）。

用法：
    python experiments/run_rolling.py --smoke                 # 40 個起點、roll252
    python experiments/run_rolling.py                         # 主設計：roll252，2018-03 起
    python experiments/run_rolling.py --arms roll252 roll756 roll1260 expanding decay252 decay756

輸出（results_rolling/）：
    forecasts_<arm>.csv.gz   每個 (模型, h, 貨幣, 起點) 一列：y、yhat（不進 git，可重新產生）
    summary_panel.csv        面板：RMSE 比、MAE 比、DM、CW（依 arm、模型、h）
    summary_nation.csv       各貨幣
    summary_year.csv         各年度（以起點所在曆年分組）的面板 RMSE 比
    meta.json                設定與耗時
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fxlib.data import load_panel
from fxlib.rolling import ALL_LINEAR, ARMS, build_arrays, build_models, build_torch_models, nw_tstat
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
FEAT_LAG = 1
N_LAGS = 20
NATION_SHORT = {"australia": "AUD", "canada": "CAD", "denmark": "DKK", "eurozone": "EUR",
                "japan": "JPY", "norway": "NOK", "south_korea": "KRW", "sweden": "SEK",
                "switzerland": "CHF", "taiwan": "TWD", "united_kingdom": "GBP", "uk": "GBP"}


DEV_START = "2015-03-02"


def get_origins(dates, T, horizons, period="oos", oos_start="2018-03-01", stride=1):
    """oos：oos_start 起到所有視野都能實現的最後一天。
    dev（調參期）：DEV_START 起，到「最長視野的目標日仍在 oos_start 之前」的最後一天，
    所以調參完全不會用到樣本外期間的任何報酬。"""
    first_oos = int(np.searchsorted(dates, np.datetime64(oos_start)))
    if period == "oos":
        lo, hi = first_oos, T - 1 - max(horizons)
    else:
        lo = int(np.searchsorted(dates, np.datetime64(DEV_START)))
        hi = first_oos - 1 - max(horizons)
    return np.arange(lo, hi + 1)[::stride]


def run_arm(arm, D, origins, horizons, models, label="", refit_every=1):
    """refit_every（只適用線性模型）：1＝每個起點重估；k＝每 k 個起點重估；0＝只在第一個起點估一次。
    沒有重估的起點沿用上次的參數，輸入仍是該起點已知的資料。"""
    N = D["logfx"].shape[0]
    recs = []
    t0 = time.time()
    states = {}
    for i, t in enumerate(origins):
        refit = i == 0 or (refit_every > 0 and i % refit_every == 0)
        for h in horizons:
            lo, hi, w = arm.sample(t, h, D["s_min"])
            y = D["y"][h][:, t]
            for j, m in enumerate(models):
                if refit_every == 1:
                    yhat = m.forecast(D, t, h, lo, hi, w)
                else:
                    if refit:
                        states[j, h] = m.fit(D, t, h, lo, hi, w)
                    yhat = m.predict(D, t, h, states[j, h])
                for n in range(N):
                    recs.append((m.name, h, n, t, y[n], yhat[n]))
        if (i + 1) % 250 == 0:
            print(f"  [{arm.name}{label}] {i + 1}/{len(origins)} 起點  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(recs, columns=["model", "h", "nation_id", "origin", "y", "yhat"])
    miss = df[df.yhat.isna()].groupby("model").size()
    if len(miss):
        print(f"  [{arm.name}{label}] 警告：有缺值：{miss.to_dict()}", flush=True)
    return df, time.time() - t0


def summarize(df, names, dates, arm_name):
    df = df.dropna(subset=["y"])
    rw = df[df.model == "random_walk"].set_index(["h", "nation_id", "origin"])
    panel, nation, year = [], [], []
    for (model, h), g in df.groupby(["model", "h"]):
        if model == "random_walk":
            continue
        g = g.set_index(["h", "nation_id", "origin"])
        y, yh = g.y, g.yhat.fillna(0.0)          # 缺值以 RW 代替，與 analyze_rolling.py 一致
        e_rw, e_m = y ** 2, (y - yh) ** 2
        a_rw, a_m = y.abs(), (y - yh).abs()
        cw = y ** 2 - ((y - yh) ** 2 - yh ** 2)
        tmp = pd.DataFrame({"e_rw": e_rw, "e_m": e_m, "a_rw": a_rw, "a_m": a_m, "cw": cw})
        by_t = tmp.groupby(level="origin").mean().sort_index()
        dt = nw_tstat(by_t.e_rw - by_t.e_m, h)
        ct = nw_tstat(by_t.cw, h)
        panel.append({"arm": arm_name, "model": model, "h": h,
                      "rmse_ratio": np.sqrt(tmp.e_m.sum() / tmp.e_rw.sum()),
                      "mae_ratio": tmp.a_m.sum() / tmp.a_rw.sum(),
                      "dm_t": dt, "dm_p": float(stats.norm.sf(dt)),
                      "cw_t": ct, "cw_p": float(stats.norm.sf(ct)),
                      "n_origins": len(by_t), "n_obs": len(tmp)})
        for n, gn in tmp.groupby(level="nation_id"):
            gn = gn.sort_index(level="origin")
            dt = nw_tstat((gn.e_rw - gn.e_m).values, h)
            ct = nw_tstat(gn.cw.values, h)
            nation.append({"arm": arm_name, "model": model, "h": h,
                           "nation": NATION_SHORT.get(names[n], names[n]),
                           "rmse_ratio": np.sqrt(gn.e_m.sum() / gn.e_rw.sum()),
                           "mae_ratio": gn.a_m.sum() / gn.a_rw.sum(),
                           "dm_t": dt, "dm_p": float(stats.norm.sf(dt)),
                           "cw_t": ct, "cw_p": float(stats.norm.sf(ct)), "n": len(gn)})
        yr = pd.to_datetime(dates[tmp.index.get_level_values("origin")]).year
        for y_, gy in tmp.groupby(yr):
            year.append({"arm": arm_name, "model": model, "h": h, "year": int(y_),
                         "rmse_ratio": np.sqrt(gy.e_m.sum() / gy.e_rw.sum()),
                         "n_origins": gy.index.get_level_values("origin").nunique()})
    return pd.DataFrame(panel), pd.DataFrame(nation), pd.DataFrame(year)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["roll252"], choices=list(ARMS))
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 10, 22])
    ap.add_argument("--oos-start", default="2018-03-01")
    ap.add_argument("--period", default="oos", choices=["oos", "dev"])
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--models", nargs="*", default=None, choices=ALL_LINEAR,
                    help="線性／計量模型；省略＝第一批 6 個；給空清單＝只跑 RW")
    ap.add_argument("--config", default=None, help="調參期選出的超參數（tune_rolling.py 產生的 chosen.json）")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-origins", type=int, default=0, help="只跑前 n 個起點（量測耗時用）")
    ap.add_argument("--torch", nargs="*", default=[], choices=["nlinear", "dlinear", "patchtst"])
    ap.add_argument("--torch-mode", default="refit", choices=["refit", "online"])
    ap.add_argument("--refit-every", type=int, default=5)
    ap.add_argument("--online-epochs", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results_rolling"))
    args = ap.parse_args()

    names, dates, fx, feats = load_panel(ROOT / "nations", feat_lag=FEAT_LAG)
    horizons = sorted(args.horizons)
    D = build_arrays(fx, feats, n_lags=N_LAGS, horizons=horizons)
    T = fx.shape[1]
    origins = get_origins(dates, T, horizons, args.period, args.oos_start, args.stride)
    if args.smoke:
        origins = origins[:40]
    if args.n_origins:
        origins = origins[:args.n_origins]
    print(f"起點 {len(origins)} 個：{str(dates[origins[0]])[:10]} ~ {str(dates[origins[-1]])[:10]}",
          flush=True)
    config = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = ("_smoke" if args.smoke else "") + (f"_{args.tag}" if args.tag else "")
    # 有 tag 時同一 tag 常拆成多個程序（每個視窗一個），彙總檔加上視窗名稱避免互相覆蓋
    stag = tag + ("_" + "_".join(args.arms) if args.tag else "")
    lin = args.models if args.models is not None else ALL_LINEAR[:6]
    if "random_walk" not in lin:
        lin = ["random_walk"] + lin
    panels, nations, years, timing = [], [], [], {}
    for a in args.arms:
        arm = ARMS[a]
        models = build_models(arm, lin, config)
        if args.torch:
            models += build_torch_models(arm, args.torch, config, mode=args.torch_mode,
                                         refit_every=args.refit_every,
                                         online_epochs=args.online_epochs)
        df, sec = run_arm(arm, D, origins, horizons, models, tag)
        timing[a] = round(sec, 1)
        print(f"[{a}] 完成，{sec:.0f}s", flush=True)
        df.to_csv(out / f"forecasts_{a}{tag}.csv.gz", index=False, compression="gzip")
        p, n, y = summarize(df, names, dates, a)
        panels.append(p), nations.append(n), years.append(y)
        with pd.option_context("display.width", 200):
            print(p.round(4).to_string(index=False), flush=True)

    pd.concat(panels).to_csv(out / f"summary_panel{stag}.csv", index=False)
    pd.concat(nations).to_csv(out / f"summary_nation{stag}.csv", index=False)
    pd.concat(years).to_csv(out / f"summary_year{stag}.csv", index=False)
    meta = {"arms": args.arms, "horizons": horizons, "period": args.period,
            "oos_start": args.oos_start, "stride": args.stride,
            "first_origin": str(dates[origins[0]])[:10], "last_origin": str(dates[origins[-1]])[:10],
            "n_origins": int(len(origins)), "n_lags": N_LAGS, "feat_lag": FEAT_LAG,
            "nations": names, "seconds": timing, "linear": lin, "config": config,
            "torch": {"names": args.torch, "mode": args.torch_mode,
                      "refit_every": args.refit_every, "online_epochs": args.online_epochs},
            "loss": "log 報酬誤差；DM（MSE）與 CW 單尾、NW lag = h；面板損失先對貨幣取平均"}
    (out / f"meta{stag}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
