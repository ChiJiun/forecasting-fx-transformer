"""參數更新頻率的對照實驗：估一次就凍結、每年重估、每天重估（只用線性模型）。

問題：樣本外期間不更新參數，預測會不會變差？

設計（執行前定案）
- 模型、超參數、估計視窗、樣本外起點（2018-03-01 起 1,570 個）都和 §10 調參後的線性模型相同，只改重估頻率：
    frozen   只在第一個樣本外起點估計一次，之後沿用
    yearly   每 252 個起點重估一次（共 7 次）
    daily    每個起點重估（直接讀 results_rolling/forecasts_<arm>_tuned.csv.gz）
  所有頻率的預測變數都用該起點當下已知的資料；沿用的只有係數、標準化參數與 PCA 載荷。
- 比較：損失差 d_t = 11 國平均（較少重估的平方誤差 − 每天重估的平方誤差），正值表示少重估較差。
  DM 雙尾檢定，Newey–West lag = h；另列 lag = 60 當穩健性檢查（參數過時造成的損失差可能有持續性）。
- 主要檢定：h = 1、frozen 對 daily、固定 252（主設計）與擴張（最接近長期間訓練）兩種視窗 × 7 個模型，
  共 14 個，Holm 校正。其餘組合都是補充，在同一（頻率, 視野）內做 Holm 校正。
- 限制：frozen 只有一個估計時點，結果可能取決於那個時點。

第一次執行後才加入（設計與主要檢定不變）
- 發現 nations/canada.csv 的 INTEREST 自 2021-10-01 起固定為 0.12（來源序列已停用，欄名註明 USE CNTBB3M），
  加拿大的利差因此錯誤。每個組合另外算排除加拿大的版本（panel.csv 的 ex_cad_*）；
  逐國 OLS 等於完全排除，ridge_returns_feat 的係數是 11 國共用，仍含加拿大的資料。
- 各頻率對 RW 的 DM、Clark–West 單尾檢定（rw_*），同一（頻率, 視野）內 Holm 校正。

輸出（results_rolling/refit_policy/）
    panel.csv    面板：各頻率對 RW、對 daily 的 RMSE 比與 DM
    nation.csv   各貨幣
    year.csv     依起點曆年，看凍結越久是否越差
    meta.json

用法：python experiments/refit_policy.py（需先有 daily 的預測檔，見設計文件 §10.7）
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from analyze_rolling import holm
from fxlib.data import load_panel
from fxlib.rolling import ALL_LINEAR, ARMS, build_arrays, build_models, nw_tstat
from run_rolling import FEAT_LAG, N_LAGS, NATION_SHORT, ROOT, get_origins, run_arm

RES = Path(__file__).parent / "results_rolling"
OUT = RES / "refit_policy"
HORIZONS = [1, 5, 10, 22]
POLICIES = {"frozen": 0, "yearly": 252}
MODELS = [m for m in ALL_LINEAR if m != "random_walk"]
KEY = ["model", "h", "nation_id", "origin"]
LONG_LAG = 60
BAD_RATE = "canada"      # INTEREST 自 2021-10-01 起停滯


def two_sided(d, lag):
    t = nw_tstat(d, lag)
    return t, float(2 * stats.norm.sf(abs(t)))


def compare(g, h):
    """g：欄 e（較少重估）、e0（每天重估）、erw 的平方誤差，已依起點排序。"""
    by_t = g.groupby("origin")[["e", "e0"]].mean()
    d = (by_t.e - by_t.e0).to_numpy()
    t, p = two_sided(d, h)
    tl, pl = two_sided(d, LONG_LAG)
    return {"ratio_vs_daily": np.sqrt(g.e.sum() / g.e0.sum()), "dm_t": t, "dm_p": p,
            "dm_t_lag60": tl, "dm_p_lag60": pl,
            "rmse_ratio_rw": np.sqrt(g.e.sum() / g.erw.sum()),
            "daily_rmse_ratio_rw": np.sqrt(g.e0.sum() / g.erw.sum()), "n_origins": len(d)}


def vs_rw(g, h):
    """對 RW 的單尾 DM 與 Clark–West p 值（H1：模型較好）。"""
    d = (g.erw - g.e).groupby(g.origin).mean().to_numpy()
    cw = (g.erw - g.e + g.yhat ** 2).groupby(g.origin).mean().to_numpy()
    return {"rw_dm_p": float(stats.norm.sf(nw_tstat(d, h))), "rw_cw_p": float(stats.norm.sf(nw_tstat(cw, h)))}


def run_one(a):
    names, dates, fx, feats = load_panel(ROOT / "nations", feat_lag=FEAT_LAG)
    D = build_arrays(fx, feats, n_lags=N_LAGS, horizons=HORIZONS)
    origins = get_origins(dates, fx.shape[1], HORIZONS)
    config = json.loads((RES / "tuning" / "chosen.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(RES / f"forecasts_{a}_tuned.csv.gz")
    daily = daily[daily.model.isin(MODELS)].rename(columns={"yhat": "yhat0", "y": "y0"})
    panel, nation, year = [], [], []
    for pol, every in POLICIES.items():
        df, _ = run_arm(ARMS[a], D, origins, HORIZONS, build_models(ARMS[a], MODELS, config),
                        f"_{pol}", refit_every=every)
        m = df.merge(daily, on=KEY, validate="one_to_one")
        if len(m) != len(df) or len(m) != len(daily) or not np.allclose(m.y, m.y0, rtol=0, atol=1e-12):
            raise ValueError(f"{a}：每天重估的預測檔與目前的起點或目標值不一致")
        if m[["yhat", "yhat0"]].isna().any().any():
            raise ValueError(f"{a}：預測有缺值")
        first = m[m.origin == origins[0]]
        if not np.allclose(first.yhat, first.yhat0, rtol=0, atol=1e-12):
            raise ValueError(f"{a}：第一個起點應與每天重估相同")
        m["e"], m["e0"], m["erw"] = (m.y - m.yhat) ** 2, (m.y - m.yhat0) ** 2, m.y ** 2
        m["year"] = pd.to_datetime(dates[m.origin]).year
        m = m.sort_values("origin")
        for (model, h), g in m.groupby(["model", "h"]):
            base = {"policy": pol, "arm": a, "model": model, "h": h}
            ex = compare(g[g.nation_id != names.index(BAD_RATE)], h)
            panel.append({**base, **compare(g, h), **vs_rw(g, h),
                          **{f"ex_cad_{k}": ex[k] for k in ("ratio_vs_daily", "dm_t", "dm_p", "dm_p_lag60",
                                                            "rmse_ratio_rw", "daily_rmse_ratio_rw")}})
            nation += [{**base, "nation": NATION_SHORT.get(names[n], names[n]), **compare(gn, h)}
                       for n, gn in g.groupby("nation_id")]
            year += [{**base, "year": int(y), "ratio_vs_daily": np.sqrt(gy.e.sum() / gy.e0.sum()),
                      "rmse_ratio_rw": np.sqrt(gy.e.sum() / gy.erw.sum()),
                      "n_origins": gy.origin.nunique()} for y, gy in g.groupby("year")]
    return panel, nation, year


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(run_one, ARMS))
    panel, nation, year = (pd.DataFrame(sum((r[i] for r in res), [])) for i in range(3))

    panel["primary"] = (panel.policy == "frozen") & (panel.h == 1) & panel.arm.isin(["roll252", "expanding"])
    pr = panel.index[panel.primary]
    for c in ["dm_p", "ex_cad_dm_p", "rw_dm_p", "rw_cw_p"]:      # 同一（頻率, 視野）內 42 個組合
        panel[f"{c}_holm"] = np.nan
        for _, g in panel.groupby(["policy", "h"]):
            panel.loc[g.index, f"{c}_holm"] = holm(g[c].values)
    for c in ["dm_p", "ex_cad_dm_p"]:                            # 主要檢定 14 個
        panel[f"{c}_holm_primary"] = np.nan
        panel.loc[pr, f"{c}_holm_primary"] = holm(panel.loc[pr, c].values)
    panel.to_csv(out / "panel.csv", index=False)
    nation.to_csv(out / "nation.csv", index=False)
    year.to_csv(out / "year.csv", index=False)
    (out / "meta.json").write_text(json.dumps(
        {"policies": {**POLICIES, "daily": 1}, "models": MODELS, "arms": list(ARMS), "horizons": HORIZONS,
         "primary": "h=1、frozen 對 daily、roll252 與 expanding × 7 個模型，DM 雙尾、NW lag=h、Holm（14 個）",
         "n_origins": int(panel.n_origins.iloc[0]), "seconds": round(time.time() - t0, 1)},
        indent=2, ensure_ascii=False), encoding="utf-8")
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(panel.loc[pr, ["arm", "model", "ratio_vs_daily", "dm_p_holm_primary", "ex_cad_ratio_vs_daily",
                             "ex_cad_dm_t", "ex_cad_dm_p_lag60", "ex_cad_dm_p_holm_primary"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
