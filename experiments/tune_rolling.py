"""調參期（樣本外期間之前）選超參數，選完凍結，樣本外回測只用選出的設定。

調參期起點：2015-03-02 起，到「最長視野 22 天的目標日仍早於 2018-03-01」為止，
所以調參不會用到樣本外期間的任何報酬。評估方式與樣本外完全相同（每個起點重估、
同一種估計視窗），只是起點較稀疏（--stride）以節省時間。

選擇準則：四個視野 log(面板 RMSE 比) 的平均，越小越好；每個（模型, 估計視窗）各選一組。

用法（可平行開多個 group）：
    python tune_rolling.py --group linear
    python tune_rolling.py --group nlinear
    python tune_rolling.py --group dlinear
    python tune_rolling.py --group patchtst
    python tune_rolling.py --collect          # 合併成 results_rolling/tuning/chosen.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fxlib.data import load_panel
from fxlib.rolling import ARMS, build_arrays, build_torch_models, make_linear
from run_rolling import FEAT_LAG, N_LAGS, ROOT, get_origins, run_arm

OUT = Path(__file__).parent / "results_rolling" / "tuning"
HORIZONS = [1, 5, 10, 22]

LINEAR_GRID = {
    # 報酬不標準化（日報酬尺度約 0.005），X'X 很小，α = 1 已是強收縮，所以網格往下延伸
    "ridge_returns": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], "n_lags": [5, 20]},
    "ridge_returns_feat": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], "n_lags": [5, 20]},
    # 預測變數已標準化；α 越大越接近 RW
    "ridge_pca": {"alpha": [10.0, 100.0, 1000.0, 10000.0, 100000.0], "n_lags": [5, 20]},
    "ridge_pca_lag1": {"alpha": [10.0, 100.0, 1000.0, 10000.0, 100000.0], "n_lags": [5, 20]},
}
TORCH_GRID = {
    "nlinear": {"epochs": [3, 10, 30], "lr": [1e-3]},
    "dlinear": {"epochs": [3, 10, 30], "lr": [1e-3]},
    "patchtst": {"epochs": [3, 10], "lr": [3e-4]},
}
LINEAR_ARMS = ["roll252", "roll756", "roll1260", "expanding", "decay252", "decay756"]
TORCH_ARMS = {"nlinear": ["roll252", "roll756", "roll1260", "expanding", "decay756"],
              "dlinear": ["roll252", "roll756", "roll1260", "expanding", "decay756"],
              # PatchTST 每次重估在 1260 天視窗約 100 秒，只跑兩種視窗
              "patchtst": ["roll252", "roll1260"]}


def grid(spec):
    keys = list(spec)
    for vals in itertools.product(*(spec[k] for k in keys)):
        yield dict(zip(keys, vals))


def score(df):
    """回傳 (各視野面板 RMSE 比 dict, 準則值)。

    有缺值（估計失敗）的設定準則為 inf，不會被選中；若以 RW 代替，失敗的設定會得到 0 而勝出。"""
    df = df.dropna(subset=["y"])
    rw = df[df.model == "random_walk"].set_index(["h", "nation_id", "origin"]).y
    m = df[df.model != "random_walk"].set_index(["h", "nation_id", "origin"])
    if m.yhat.isna().any():
        return {int(h): float("nan") for h in sorted(m.index.unique("h"))}, float("inf")
    e = ((m.y - m.yhat) ** 2).groupby(level="h").sum()
    e0 = (rw.loc[m.index] ** 2).groupby(level="h").sum()
    ratio = np.sqrt(e / e0)
    return {int(h): float(v) for h, v in ratio.items()}, float(np.log(ratio).mean())


def run_group(group, stride, only=None):
    names, dates, fx, feats = load_panel(ROOT / "nations", feat_lag=FEAT_LAG)
    D = build_arrays(fx, feats, n_lags=N_LAGS, horizons=HORIZONS)
    origins = get_origins(dates, fx.shape[1], HORIZONS, "dev", stride=stride)
    print(f"[{group}] 調參期起點 {len(origins)} 個：{str(dates[origins[0]])[:10]} ~ "
          f"{str(dates[origins[-1]])[:10]}", flush=True)
    rows = []
    fname = f"tuning_{group}" + (f"_{only}" if only else "")
    if group == "linear":
        todo = [(m, a, p) for m, spec in LINEAR_GRID.items() if not only or m == only
                for a in LINEAR_ARMS for p in grid(spec)]
    else:
        todo = [(group, a, p) for a in TORCH_ARMS[group] for p in grid(TORCH_GRID[group])]
    prev = OUT / f"{fname}.csv"
    if prev.exists():                       # 續跑：已有的設定不重算
        old = pd.read_csv(prev)
        rows = old.to_dict("records")
        done = set(zip(old.model, old.arm, old.params))
        todo = [x for x in todo if (x[0], x[1], json.dumps(x[2])) not in done]
        print(f"[{group}] 既有 {len(done)} 組，補跑 {len(todo)} 組", flush=True)
    for i, (mname, a, p) in enumerate(todo):
        arm = ARMS[a]
        if group == "linear":
            model = make_linear(mname, arm, p)
        else:
            # 調參時每個起點都重估（起點已用 stride 稀疏化）
            model = build_torch_models(arm, [mname], {mname: {a: p}}, mode="refit", refit_every=1)[0]
        df, sec = run_arm(arm, D, origins, HORIZONS, [make_linear("random_walk", arm), model])
        ratios, crit = score(df)
        rows.append({"model": mname, "arm": a, "params": json.dumps(p), "criterion": crit,
                     **{f"rmse_ratio_h{h}": r for h, r in ratios.items()}, "seconds": round(sec, 1)})
        print(f"  [{group}] {i + 1}/{len(todo)} {mname} {a} {p} 準則 {crit:+.5f}  {sec:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(OUT / f"{fname}.csv", index=False)
    meta = {"group": group, "stride": stride, "n_origins": int(len(origins)),
            "first_origin": str(dates[origins[0]])[:10], "last_origin": str(dates[origins[-1]])[:10]}
    (OUT / f"{fname}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")


def drop_failed(df):
    """去掉估計失敗（準則非有限值）的設定；某個（模型, 視窗）全部失敗就報錯。"""
    ok = df[np.isfinite(df.criterion)]
    lost = set(zip(df.model, df.arm)) - set(zip(ok.model, ok.arm))
    if lost:
        raise ValueError(f"以下（模型, 視窗）的所有設定都估計失敗，無法選超參數：{sorted(lost)}")
    return ok


def collect():
    df = drop_failed(pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("tuning_*.csv"))], ignore_index=True))
    best = df.loc[df.groupby(["model", "arm"]).criterion.idxmin()]
    chosen = {}
    for _, r in best.iterrows():
        chosen.setdefault(r.model, {})[r.arm] = json.loads(r.params)
    (OUT / "chosen.json").write_text(json.dumps(chosen, indent=2, ensure_ascii=False), encoding="utf-8")
    # 每個模型在調參期最好的估計視窗（供「事前選定視窗」的比較）
    arm_best = df.loc[df.groupby("model").criterion.idxmin(), ["model", "arm", "params", "criterion"]]
    arm_best.to_csv(OUT / "chosen_arm.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(best[["model", "arm", "params", "criterion"]].to_string(index=False))
        print(arm_best.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["linear", "nlinear", "dlinear", "patchtst"])
    ap.add_argument("--stride", type=int, default=None, help="預設：linear 5、NLinear／DLinear 20、PatchTST 40")
    ap.add_argument("--only", default=None, help="linear group 只跑這個模型（平行用）")
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.collect:
        collect()
        return
    stride = args.stride or {"linear": 5, "nlinear": 20, "dlinear": 20, "patchtst": 40}[args.group]
    run_group(args.group, stride, args.only)


if __name__ == "__main__":
    main()
