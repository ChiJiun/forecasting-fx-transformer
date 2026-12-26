"""日頻滾動重估框架（fxlib/rolling.py、run_rolling.py）的防洩漏與一致性測試。

用法：python -m pytest experiments/tests/test_rolling_noleak.py -q
     （或直接 python experiments/tests/test_rolling_noleak.py，約 1 分鐘）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxlib.data import load_panel  # noqa: E402
from fxlib.rolling import ALL_LINEAR, ARMS, build_arrays, build_models, build_torch_models  # noqa: E402
from run_rolling import FEAT_LAG, N_LAGS, ROOT, get_origins, run_arm, summarize  # noqa: E402
from tune_rolling import score  # noqa: E402

H = [1, 5, 10, 22]
NAMES, DATES, FX, FEATS = load_panel(ROOT / "nations", feat_lag=FEAT_LAG)
T0 = int(np.searchsorted(DATES, np.datetime64("2019-06-03")))


def _arrays(fx, feats):
    return build_arrays(fx, feats, n_lags=N_LAGS, horizons=H)


def _perturbed(t, seed=0):
    """t 之後的匯率與特徵全部換成亂數。"""
    rng = np.random.default_rng(seed)
    fx, feats = FX.copy(), FEATS.copy()
    fx[:, t + 1:] *= np.exp(rng.normal(0, 0.1, fx[:, t + 1:].shape))
    feats[:, t + 1:] = rng.normal(size=feats[:, t + 1:].shape)
    return fx, feats


def _path(model, arm, D, origins):
    """用正式回測的 run_arm 產生預測，取樣迴圈也一併測到。"""
    df, _ = run_arm(arm, D, origins, H, [model])
    assert df.yhat.notna().all(), model.name
    return df.yhat.to_numpy()


def test_linear_ignores_future():
    a, b = _arrays(FX, FEATS), _arrays(*_perturbed(T0))
    for arm in ARMS.values():
        for m1, m2 in zip(build_models(arm, ALL_LINEAR), build_models(arm, ALL_LINEAR)):
            assert np.array_equal(_path(m1, arm, a, [T0]), _path(m2, arm, b, [T0])), (arm.name, m1.name)


def test_torch_ignores_future():
    """連續 3 個起點（含沿用上次估計與線上續訓），t 之後的資料不影響預測。"""
    origins = [T0 - 2, T0 - 1, T0]
    a, b = _arrays(FX, FEATS), _arrays(*_perturbed(T0))
    for an, names in [("roll252", ["nlinear", "dlinear", "patchtst"]), ("decay756", ["nlinear"])]:
        arm = ARMS[an]
        cfg = {n: {an: {"epochs": 1}} for n in names}
        for mode in ("refit", "online"):
            ms = [build_torch_models(arm, names, cfg, mode=mode, refit_every=2) for _ in range(2)]
            for m1, m2 in zip(*ms):
                assert np.array_equal(_path(m1, arm, a, origins), _path(m2, arm, b, origins)), (an, m1.name)


def test_perturbation_is_detectable():
    """確認上面的測試抓得到洩漏：把訓練樣本往後多取 1 天，亂數化未來資料就會改變預測。"""
    a, b = _arrays(FX, FEATS), _arrays(*_perturbed(T0))
    arm = ARMS["roll252"]
    lo, hi, _ = arm.sample(T0, 1, a["s_min"])
    for m in build_models(arm, [n for n in ALL_LINEAR if n not in ("random_walk", "rw_drift")]):
        assert not np.allclose(m.forecast(a, T0, 1, lo, hi + 1, None),
                               m.forecast(b, T0, 1, lo, hi + 1, None), rtol=1e-6, atol=0), m.name


def test_training_targets_realized():
    for arm in ARMS.values():
        for h in H:
            lo, hi, w = arm.sample(T0, h, N_LAGS)
            assert hi + h == T0                              # 最新目標日就是 t
            assert w is None or w.argmax() == len(w) - 1
            if arm.kind == "rolling":
                assert hi - lo + 1 == arm.window


def test_dev_targets_before_oos():
    T = FX.shape[1]
    dev, oos = get_origins(DATES, T, H, "dev"), get_origins(DATES, T, H, "oos")
    assert dev[-1] + max(H) < oos[0]
    assert oos[-1] + max(H) == T - 1


def test_model_cache_follows_data():
    """同一個模型物件換一份資料，結果必須和全新的模型相同（不沿用舊資料的快取）。"""
    fx, feats = _perturbed(T0 - 100, seed=1)
    a, b = _arrays(FX, FEATS), _arrays(fx, feats)
    # expanding 的各視野共用同一個快取鍵，才測得到 RidgePCA 的因子快取
    for an, torch_names in [("roll252", ["nlinear"]), ("expanding", [])]:
        arm = ARMS[an]

        def fresh():
            return build_models(arm, ALL_LINEAR) + build_torch_models(
                arm, torch_names, {"nlinear": {an: {"epochs": 1}}})
        for used, new in zip(fresh(), fresh()):
            _path(used, arm, a, [T0])
            assert np.array_equal(_path(used, arm, b, [T0]), _path(new, arm, b, [T0])), (an, used.name)


def test_missing_forecast_handling():
    """樣本外彙總（summarize、loss_diff）以 RW 代替缺值；調參時有缺值的設定不會被選中。"""
    D, arm = _arrays(FX, FEATS), ARMS["roll252"]
    df, _ = run_arm(arm, D, np.arange(T0, T0 + 30), H, build_models(arm, ["random_walk", "rw_drift"]))
    miss = (df.model == "rw_drift") & (df.nation_id == 3)
    a, b = df.copy(), df.copy()
    a.loc[miss, "yhat"], b.loc[miss, "yhat"] = np.nan, 0.0
    for x, y in zip(summarize(a, NAMES, DATES, "roll252"), summarize(b, NAMES, DATES, "roll252")):
        pd.testing.assert_frame_equal(x, y)
    assert score(a)[1] == np.inf and np.isfinite(score(b)[1])
    from analyze_rolling import loss_diff
    la, lb = (loss_diff(z.assign(tag="x", arm="roll252")) for z in (a, b))
    for k in la:
        pd.testing.assert_frame_equal(la[k], lb[k])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
