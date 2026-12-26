"""彙整 results_rolling/ 的所有樣本外預測，做多重比較與分波動狀態的分析。

讀入 forecasts_<arm>[_<tag>].csv.gz（不含 smoke），每個（tag, 模型, 估計視窗）視為一個候選模型。

輸出（results_rolling/analysis/）：
    panel_all.csv   每個候選模型 × 視野：RMSE 比、MAE 比、DM、CW（單一檢定 p 值）與兩者各自 Holm 校正後的 p 值
                    （dm_p_holm、cw_p_holm）
    spa.csv         每個視野一列：Hansen (2005) SPA 檢定，H0「所有候選模型都不優於 RW」
    regime.csv      依起點當下的事前波動（每日 11 國日報酬的跨國均方根，取過去 22 個交易日平均）分高／低兩組的 RMSE 比；
                    門檻 = 樣本外期間之前所有交易日的波動中位數（事前可知）
    ex_ante.csv     各模型「在調參期選出的估計視窗」在樣本外的結果（見 tune_rolling.py）
    meta.json       設定、候選數（含／不含重複）與分波動狀態的組合計數

檢定
- 損失差 d_t = 11 國平均 [y² − (y − ŷ)²]，正值表示模型優於 RW。
- DM：NW lag = h，單尾；Holm 校正在同一視野的所有候選模型之間做（含重複）。
- SPA：stationary bootstrap，平均區塊長度 max(10, 2h)，B = 2000，consistent 版本（SPA_c）。
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from fxlib.data import load_panel
from fxlib.rolling import nw_tstat
from run_rolling import FEAT_LAG, ROOT

RES = Path(__file__).parent / "results_rolling"
OUT = RES / "analysis"
PAT = re.compile(r"forecasts_(roll252|roll756|roll1260|expanding|decay252|decay756)(?:_(.+))?\.csv\.gz$")


def load_all(tags=None):
    frames = []
    for f in sorted(RES.glob("forecasts_*.csv.gz")):
        m = PAT.match(f.name)
        if not m or (m.group(2) or "").startswith("smoke") or "smoke" in f.name:
            continue
        tag = m.group(2) or "base"
        if tags and tag not in tags:
            continue
        df = pd.read_csv(f)
        df["arm"], df["tag"] = m.group(1), tag
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def loss_diff(df):
    """回傳 dict[(tag, model, arm, h)] -> pd.Series（index=origin，值=d_t）。"""
    df = df.dropna(subset=["y"])
    out = {}
    for (tag, model, arm, h), g in df.groupby(["tag", "model", "arm", "h"]):
        if model == "random_walk":
            continue
        yh = g.yhat.fillna(0.0)                     # 缺值以 RW 代替（損失差 0）
        d = g.y ** 2 - (g.y - yh) ** 2
        cw = g.y ** 2 - ((g.y - yh) ** 2 - yh ** 2)
        out[(tag, model, arm, int(h))] = (pd.DataFrame({"d": d.values, "cw": cw.values,
                                                         "e_m": ((g.y - yh) ** 2).values,
                                                         "e_rw": (g.y ** 2).values,
                                                         "a_m": (g.y - yh).abs().values,
                                                         "a_rw": g.y.abs().values,
                                                         "origin": g.origin.values}))
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def unique_candidates(panel):
    """四個視野的 RMSE 比與 DM 統計量都相同的候選視為重複（例：不需調參的模型在 base 與 tuned
    各出現一次），每組只留一個。回傳 set[(tag, model, arm)]。"""
    key = panel.rmse_ratio.round(12).astype(str) + "/" + panel.dm_t.round(9).astype(str)
    wide = panel.assign(key=key).pivot(index=["tag", "model", "arm"], columns="h", values="key")
    return set(wide.drop_duplicates().index)


def regime_counts(reg):
    w = reg.pivot(index=["tag", "model", "arm", "h"], columns="regime", values="rmse_ratio")
    hi, lo = w["高波動"], w["低波動"]
    return {"n": len(w), "high_below_1": int((hi < 1).sum()), "low_below_1": int((lo < 1).sum()),
            "worse_in_high": int((hi > lo).sum())}


def stationary_bootstrap_idx(T, B, block, rng):
    p = 1.0 / block
    idx = np.empty((B, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, B)
    jump = rng.random((B, T)) < p
    fresh = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(jump[:, t], fresh[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def spa_test(d, block, B=2000, seed=0):
    """Hansen (2005) SPA_c。d [T, K]：損失差（正值＝候選模型優於基準）。回傳 (統計量, p 值)。"""
    T, K = d.shape
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_idx(T, B, block, rng)
    dbar = d.mean(0)
    boot = np.stack([d[i].mean(0) for i in idx])          # [B, K]
    omega = np.sqrt(T) * boot.std(0) + 1e-18
    stat = max(0.0, float(np.max(np.sqrt(T) * dbar / omega)))
    # 重新中心化（Hansen 2005 的 μ̂^c）：明顯比基準差的模型保留其平均（不影響最大值），
    # 其餘模型放在虛無假設的邊界 0
    thr = -np.sqrt(2 * np.log(np.log(T)))
    g = dbar * ((np.sqrt(T) * dbar / omega) <= thr)
    tb = np.maximum(0.0, np.max(np.sqrt(T) * (boot - dbar + g) / omega, axis=1))
    return stat, float((tb >= stat).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None, help="只納入這些 tag（預設全部）")
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    names, dates, fx, feats = load_panel(ROOT / "nations", feat_lag=FEAT_LAG)
    df = load_all(args.tags)

    # ---- 各 tag 的彙總表（合併所有視窗；分視窗平行跑時 run_rolling 的彙總檔只含單一視窗）
    from run_rolling import summarize
    for tag, gt in df.groupby("tag"):
        if tag == "base":
            continue
        parts = [summarize(ga.drop(columns=["arm", "tag"]), names, dates, arm)
                 for arm, ga in gt.groupby("arm")]
        for i, kind in enumerate(["panel", "nation", "year"]):
            pd.concat([x[i] for x in parts]).to_csv(RES / f"summary_{kind}_{tag}.csv", index=False)
    L = loss_diff(df)

    # ---- 單一檢定 + Holm
    rows = []
    for (tag, model, arm, h), g in L.items():
        by_t = g.groupby("origin").mean().sort_index()
        dt, ct = nw_tstat(by_t.d.values, h), nw_tstat(by_t.cw.values, h)
        rows.append({"tag": tag, "model": model, "arm": arm, "h": h,
                     "rmse_ratio": np.sqrt(g.e_m.sum() / g.e_rw.sum()),
                     "mae_ratio": g.a_m.sum() / g.a_rw.sum(),
                     "dm_t": dt, "dm_p": float(stats.norm.sf(dt)),
                     "cw_t": ct, "cw_p": float(stats.norm.sf(ct)), "n_origins": len(by_t)})
    panel = pd.DataFrame(rows)
    panel["dm_p_holm"] = np.nan
    panel["cw_p_holm"] = np.nan
    for h, g in panel.groupby("h"):
        panel.loc[g.index, "dm_p_holm"] = holm(g.dm_p.values)
        panel.loc[g.index, "cw_p_holm"] = holm(g.cw_p.values)
    panel = panel.sort_values(["h", "rmse_ratio"])
    panel.to_csv(OUT / "panel_all.csv", index=False)

    # ---- SPA
    spa_rows = []
    for h in sorted(panel.h.unique()):
        # 全部候選；以及排除「同日 PCA 因子」（ridge_pca，含定盤時間差效果）的候選集合
        for scope, keep in [("all", lambda k: True), ("excl_sync_pca", lambda k: k[1] != "ridge_pca")]:
            keys = [k for k in L if k[3] == h and keep(k)]
            mats = [L[k].groupby("origin").d.mean().sort_index() for k in keys]
            common = mats[0].index
            for s in mats[1:]:
                common = common.intersection(s.index)
            dmat = np.column_stack([s.loc[common].values for s in mats])
            stat, p = spa_test(dmat, block=max(10, 2 * h), B=args.B)
            best = int(np.argmax(dmat.mean(0)))
            sub = panel[(panel.h == h) & panel.apply(lambda r: keep((r.tag, r.model, r.arm, r.h)), axis=1)]
            spa_rows.append({"h": h, "scope": scope, "n_models": len(keys), "n_origins": len(common),
                             "spa_stat": stat, "spa_p": p,
                             "best_model": "/".join(map(str, keys[best][:3])),
                             "best_rmse_ratio": float(sub.rmse_ratio.min())})
            print(f"SPA h={h} [{scope}]: K={len(keys)}  stat={stat:.3f}  p={p:.3f}  best={keys[best][:3]}", flush=True)
    pd.DataFrame(spa_rows).to_csv(OUT / "spa.csv", index=False)

    # ---- 分波動狀態
    r = np.diff(np.log(fx), axis=1)
    r = np.concatenate([np.full((r.shape[0], 1), np.nan), r], axis=1)
    vol = pd.Series(np.sqrt(np.nanmean(r ** 2, axis=0))).rolling(22).mean().values  # t 當下已知
    first_oos = int(df.origin.min())
    thr = np.nanmedian(vol[:first_oos])
    regime = {t: ("高波動" if vol[t] > thr else "低波動") for t in df.origin.unique()}
    reg_rows = []
    for (tag, model, arm, h), g in L.items():
        g = g.assign(reg=g.origin.map(regime))
        for reg, gr in g.groupby("reg"):
            reg_rows.append({"tag": tag, "model": model, "arm": arm, "h": h, "regime": reg,
                             "rmse_ratio": np.sqrt(gr.e_m.sum() / gr.e_rw.sum()),
                             "n_origins": gr.origin.nunique()})
    reg = pd.DataFrame(reg_rows)
    reg.to_csv(OUT / "regime.csv", index=False)
    uniq = unique_candidates(panel)
    is_uniq = pd.MultiIndex.from_frame(reg[["tag", "model", "arm"]]).isin(uniq)
    n_hi = sum(v == "高波動" for v in regime.values())
    print(f"分波動：門檻 {thr:.5f}；高波動起點 {n_hi}／{len(regime)}", flush=True)

    # ---- 事前選定的估計視窗
    ca = RES / "tuning" / "chosen_arm.csv"
    if ca.exists():
        c = pd.read_csv(ca)
        sel = panel[panel.tag != "base"].merge(c[["model", "arm"]], on=["model", "arm"])  # 只列調參後的設定
        sel.to_csv(OUT / "ex_ante.csv", index=False)

    meta = {"tags": sorted(df.tag.unique().tolist()), "n_candidates": int(len(panel) / 4),
            "n_missing_forecasts": int(df.yhat.isna().sum()),
            "n_unique": len(uniq),
            "n_unique_excl_sync_pca": sum(m != "ridge_pca" for _, m, _ in uniq),
            "spa": {"B": args.B, "block": "max(10, 2h)"}, "regime_threshold": float(thr),
            "regime_high_origins": int(n_hi), "regime_total_origins": len(regime),
            "regime_counts": {"all": regime_counts(reg), "unique": regime_counts(reg[is_uniq])}}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
