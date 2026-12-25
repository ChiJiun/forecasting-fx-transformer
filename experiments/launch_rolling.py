"""正式樣本外回測的工作清單：用調參期選出的超參數（results_rolling/tuning/chosen.json），
把所有（模型組, 估計視窗）拆成獨立程序平行跑，每個程序單執行緒。

    python launch_rolling.py --workers 9          # 全部
    python launch_rolling.py --only tuned          # 只跑某一組（tuned / nn / online / patchtst）
    python launch_rolling.py --dry-run             # 只列出指令

每個工作的輸出：results_rolling/forecasts_<arm>_<tag>.csv.gz、summary_*_<tag>.csv、
log 在 results_rolling/logs/<tag>_<arm>.txt。跑完再執行 analyze_rolling.py。
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
PY = sys.executable
CHOSEN = HERE / "results_rolling" / "tuning" / "chosen.json"
LINEAR = ["rw_drift", "ridge_returns", "ridge_returns_feat", "uip_ols_each", "fwdp_ols_each",
          "ridge_pca", "ridge_pca_lag1"]
NN_ARMS = ["roll252", "roll756", "roll1260", "expanding", "decay756"]


def jobs():
    out = []
    # 計量與線性模型，調參後的設定
    for a in ["roll252", "roll756", "roll1260", "expanding", "decay252", "decay756"]:
        out.append(("tuned", a, ["--models", *LINEAR, "--config", str(CHOSEN)]))
    # 神經網路：每週（5 個起點）從頭重估
    for m in ["nlinear", "dlinear"]:
        for a in NN_ARMS:
            out.append((f"nn_{m}", a, ["--models", "--torch", m, "--config", str(CHOSEN),
                                       "--refit-every", "5"]))
    # 神經網路：線上更新（每天從前一天的權重再訓練 1 個 epoch）
    for m in ["nlinear", "dlinear"]:
        for a in ["roll252", "roll1260"]:
            out.append((f"online_{m}", a, ["--models", "--torch", m, "--config", str(CHOSEN),
                                           "--torch-mode", "online", "--online-epochs", "1"]))
    # PatchTST：計算量大，只跑兩種視窗，每週重估
    for a in ["roll252", "roll1260"]:
        out.append(("nn_patchtst", a, ["--models", "--torch", "patchtst", "--config", str(CHOSEN),
                                       "--refit-every", "5"]))
    return out


def group_of(tag):
    return "nn" if tag.startswith("nn_") and tag != "nn_patchtst" else \
        "patchtst" if tag == "nn_patchtst" else "online" if tag.startswith("online_") else tag


def run(job, dry):
    tag, arm, extra = job
    cmd = [PY, str(HERE / "run_rolling.py"), "--arms", arm, "--tag", tag, *extra]
    log = HERE / "results_rolling" / "logs" / f"{tag}_{arm}.txt"
    if dry:
        print(" ".join(cmd))
        return 0
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"[{'OK' if rc == 0 else f'失敗 rc={rc}'}] {tag} {arm}  {time.time() - t0:.0f}s", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--only", nargs="*", default=None, choices=["tuned", "nn", "online", "patchtst"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not CHOSEN.exists() and not args.dry_run:
        sys.exit("找不到 chosen.json：先跑 tune_rolling.py 與 tune_rolling.py --collect")
    (HERE / "results_rolling" / "logs").mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs() if not args.only or group_of(j[0]) in args.only]
    # 慢的先排，縮短總時間
    order = {"nn_patchtst": 0, "online_nlinear": 1, "online_dlinear": 1}
    todo.sort(key=lambda j: (order.get(j[0], 2), j[1] not in ("expanding", "decay756")))
    print(f"{len(todo)} 個工作，{args.workers} 個平行", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        rcs = list(ex.map(lambda j: run(j, args.dry_run), todo))
    if any(rcs):
        sys.exit(1)


if __name__ == "__main__":
    main()
