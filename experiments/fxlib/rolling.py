"""日頻：每個預測起點都重新估計的樣本外回測（2026-12-16 與指導老師討論後的主設計）。

設計
- 預測起點 t（最後一個已知交易日）逐日前進，每個起點、每個預測視野 h 都重新估計一次。
- 預測目標 y_{s,h} = log FX_{s+h} - log FX_s（h 日累積 log 報酬），直接法（direct）預測。
- 訓練樣本只用「目標值在 t 以前已實現」的配對 (X_s, y_{s,h})，即 s + h <= t。
- 預測變數 X_s 只含 s 當下已知的資訊：過去 n_lags 個日報酬，以及延後 feat_lag 日的
  利差、遠期溢價、利差 5 日變化（見 data.load_panel）。
- 估計視窗（以目標日 s+h 計）：
    rolling W     目標日落在 (t-W, t]，每個視野都是 W 筆／貨幣（老師的主設計，W=252）
    expanding     從資料開頭到 t
    decay HL      同 expanding，但樣本權重 0.5^{(t - (s+h)) / HL}，越舊權重越低
- 損失與檢定沿用月頻實驗（monthly/mfx.py）：誤差是 log 點，跨貨幣不需再換算尺度；
  DM（MSE 損失）與 Clark-West 皆為單尾（H1：模型較好），Newey-West lag = h。
"""
from dataclasses import dataclass

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- 資料
def build_arrays(fx, feats, n_lags=20, horizons=(1, 5, 10, 22)):
    """回傳 dict：
    logfx [N,T]；lagret [N,T,n_lags]（第 k 欄 = s-(n_lags-1-k) 日的報酬，最後一欄是 s 當天）；
    feat [N,T,3]（rate_diff, fwd_premium, rate_diff_chg5）；y[h] [N,T]（無法實現處為 nan）；
    s_min：第一個所有預測變數都有值的 s。
    """
    logfx = np.log(fx)
    N, T = fx.shape
    r = np.full_like(logfx, np.nan)
    r[:, 1:] = np.diff(logfx, axis=1)
    lag = np.full((N, T, n_lags), np.nan)
    for k in range(n_lags):
        shift = n_lags - 1 - k
        lag[:, shift:, k] = r[:, :T - shift]
    y = {}
    for h in horizons:
        yh = np.full_like(logfx, np.nan)
        yh[:, :T - h] = logfx[:, h:] - logfx[:, :T - h]
        y[h] = yh
    return {"logfx": logfx, "lagret": lag, "feat": feats[:, :, 1:].astype(float),
            "r": r, "y": y, "s_min": n_lags}


@dataclass(frozen=True)
class Arm:
    """估計視窗設定。kind: rolling / expanding / decay。"""
    name: str
    kind: str
    window: int = 0       # rolling 的 W（交易日）
    halflife: int = 0     # decay 的半衰期（交易日）

    def sample(self, t, h, s_min):
        """回傳 (lo, hi, weights or None)：訓練樣本 s ∈ [lo, hi]。"""
        hi = t - h
        if self.kind == "rolling":
            lo = max(s_min, t - self.window + 1 - h)
        else:
            lo = s_min
        if hi < lo:
            return lo, hi, None
        if self.kind == "decay":
            age = t - (np.arange(lo, hi + 1) + h)          # 目標日距 t 的天數，最新的為 0
            return lo, hi, 0.5 ** (age / self.halflife)
        return lo, hi, None


ARMS = {
    "roll252": Arm("roll252", "rolling", window=252),
    "roll756": Arm("roll756", "rolling", window=756),
    "roll1260": Arm("roll1260", "rolling", window=1260),
    "expanding": Arm("expanding", "expanding"),
    "decay252": Arm("decay252", "decay", halflife=252),
    "decay756": Arm("decay756", "decay", halflife=756),
}


# ---------------------------------------------------------------- 估計工具
def wridge(X, y, w, alpha, penalize_mask=None):
    """加權 Ridge（截距不懲罰），與 sklearn Ridge(alpha) 在 w=1 時相同。

    X [n,p]、y [n]、w [n] 或 None。回傳 (intercept, coef)。
    """
    if w is None:
        w = np.ones(len(y))
    sw = w.sum()
    xm = (w[:, None] * X).sum(0) / sw
    ym = (w * y).sum() / sw
    Xc, yc = X - xm, y - ym
    A = (Xc * w[:, None]).T @ Xc
    pen = np.full(X.shape[1], alpha) if penalize_mask is None else alpha * penalize_mask
    A[np.diag_indices_from(A)] += pen
    b = np.linalg.solve(A, (Xc * w[:, None]).T @ yc)
    return ym - xm @ b, b


# ---------------------------------------------------------------- 模型
class Linear:
    """線性模型的共同介面。fit 只用起點 t 以前的資料估計參數；predict 用這組參數在起點 t' ≥ t 預測，
    輸入仍是 t' 當下已知的資料。forecast = 在同一個起點估計並預測（每個起點重估）。"""

    def fit(self, D, t, h, lo, hi, w):
        raise NotImplementedError

    def predict(self, D, t, h, state):
        raise NotImplementedError

    def forecast(self, D, t, h, lo, hi, w):
        return self.predict(D, t, h, self.fit(D, t, h, lo, hi, w))


class RW(Linear):
    """無漂移隨機漫步：預測 h 日累積報酬為 0。"""
    name = "random_walk"

    def fit(self, D, t, h, lo, hi, w):
        return None

    def predict(self, D, t, h, state):
        return np.zeros(D["logfx"].shape[0])


class Drift(Linear):
    """帶漂移的 RW：各貨幣在估計視窗內的（加權）平均日報酬 × h。

    日報酬取 h=1 的同一個視窗，所以不同 h 的漂移率相同。"""
    name = "rw_drift"

    def __init__(self, arm):
        self.arm = arm

    def fit(self, D, t, h, lo, hi, w):
        lo1, hi1, w1 = self.arm.sample(t, 1, D["s_min"])
        r1 = D["y"][1][:, lo1:hi1 + 1]          # r_{s+1}，s+1 ∈ 視窗
        if w1 is None:
            return np.nanmean(r1, axis=1)
        return np.nansum(r1 * w1, axis=1) / w1.sum()

    def predict(self, D, t, h, state):
        return state * h


class RidgePooled(Linear):
    """11 個貨幣共用一組係數的 Ridge：y_{s,h} ~ 過去 n_lags 個日報酬（＋理論特徵）。

    報酬不標準化、特徵用訓練樣本標準化；每個起點、每個視野各估一次。
    alpha、n_lags 在調參期（樣本外期間之前）決定後固定。"""

    def __init__(self, use_feats, alpha=10.0, n_lags=20):
        self.use_feats = use_feats
        self.alpha = alpha
        self.n_lags = n_lags
        self.name = "ridge_returns_feat" if use_feats else "ridge_returns"

    def fit(self, D, t, h, lo, hi, w):
        N = D["logfx"].shape[0]
        k = self.n_lags
        Xl = D["lagret"][:, lo:hi + 1, -k:].reshape(-1, k)
        yv = D["y"][h][:, lo:hi + 1].reshape(-1)
        fm = fs = None
        if self.use_feats:
            F = D["feat"][:, lo:hi + 1].reshape(-1, 3)
            fm, fs = F.mean(0), F.std(0) + 1e-12
            Xl = np.concatenate([Xl, (F - fm) / fs], axis=1)
        ww = None if w is None else np.tile(w, N)
        ok = np.isfinite(yv) & np.isfinite(Xl).all(1)
        a, b = wridge(Xl[ok], yv[ok], None if ww is None else ww[ok], self.alpha)
        return a, b, fm, fs

    def predict(self, D, t, h, state):
        a, b, fm, fs = state
        x0 = D["lagret"][:, t, -self.n_lags:]
        if self.use_feats:
            x0 = np.concatenate([x0, (D["feat"][:, t] - fm) / fs], axis=1)
        return a + x0 @ b


class RidgePCA(Linear):
    """跨貨幣共同因子模型：各貨幣分別 Ridge，預測變數 = 自身過去 n_lags 個日報酬
    ＋ 11 國日報酬前 k 個主成分的過去 f_lags 天因子值。

    - 主成分載荷只用 t 以前的日報酬估計（rolling：與估計視窗相同的期間；其他方案：從頭到 t），
      每個起點重估。
    - f_shift = 0：s 日的因子包含 s 日所有貨幣的報酬（資料集中 s 日已知）。
      亞洲貨幣（KRW、TWD）的取價時間早於倫敦，s 日其他貨幣的報酬含有它們 s+1 日才反映的資訊，
      這是先前延伸實驗發現的時差效果；f_shift = 1 只用到 s-1 日以前的因子，排除這個效果。
    - 預測變數在訓練樣本內標準化。
    - 因子有快取，以 D 是否為同一物件判斷；D 視為不可變，不要原地修改。"""

    def __init__(self, alpha=10.0, n_lags=5, k=3, f_lags=5, f_shift=0):
        self.alpha, self.n_lags, self.k, self.f_lags, self.f_shift = alpha, n_lags, k, f_lags, f_shift
        self.name = "ridge_pca" if f_shift == 0 else f"ridge_pca_lag{f_shift}"
        self._load = (None, None, None)           # (D, (t, lo), 載荷)
        self._fac = (None, None, None, None)      # (D, t, 載荷, F)

    def _loadings(self, D, t, lo):
        """只用 t 以前的日報酬估計標準化參數與載荷。"""
        key = (t, lo)
        if self._load[0] is D and self._load[1] == key:
            return self._load[2]
        r = D["r"]
        d0 = max(1, lo - self.f_lags - self.f_shift)
        R = r[:, d0:t + 1].T
        R = R[np.isfinite(R).all(1)]
        mu, sd = R.mean(0), R.std(0) + 1e-12
        Z = (R - mu) / sd
        _, vec = np.linalg.eigh(Z.T @ Z / len(Z))
        load = (mu, sd, vec[:, ::-1][:, :self.k])
        self._load = (D, key, load)
        return load

    def _factors(self, D, t, load):
        c = self._fac
        if c[0] is D and c[1] == t and c[2] is load:
            return c[3]
        mu, sd, V = load
        F = ((D["r"][:, :t + 1].T - mu) / sd) @ V        # [t+1, k]，只算到 t
        self._fac = (D, t, load, F)
        return F

    def _design(self, D, F, s_idx, n):
        k = self.n_lags
        own = D["lagret"][n, s_idx, -k:]
        cols = [own]
        for j in range(self.f_lags):
            idx = s_idx - self.f_shift - j
            cols.append(F[idx])
        return np.concatenate(cols, axis=1)

    def fit(self, D, t, h, lo, hi, w):
        N = D["logfx"].shape[0]
        lo2 = max(lo, self.f_lags + self.f_shift + 1)
        load = self._loadings(D, t, lo2)
        F = self._factors(D, t, load)
        s_idx = np.arange(lo2, hi + 1)
        ww = None if w is None else w[lo2 - lo:]
        coefs = [None] * N
        for n in range(N):
            X = self._design(D, F, s_idx, n)
            yv = D["y"][h][n, s_idx]
            ok = np.isfinite(yv) & np.isfinite(X).all(1)
            if ok.sum() < 30:
                continue
            m, sdv = X[ok].mean(0), X[ok].std(0) + 1e-12
            a, b = wridge((X[ok] - m) / sdv, yv[ok], None if ww is None else ww[ok], self.alpha)
            coefs[n] = (a, b, m, sdv)
        return load, coefs

    def predict(self, D, t, h, state):
        load, coefs = state
        F = self._factors(D, t, load)
        out = np.full(len(coefs), np.nan)
        for n, c in enumerate(coefs):
            if c is None:
                continue
            a, b, m, sdv = c
            x0 = self._design(D, F, np.array([t]), n)[0]
            out[n] = a + ((x0 - m) / sdv) @ b
        return out


class OLSEach(Linear):
    """各貨幣分別 OLS：y_{s,h} = a_n + b_n · x_{n,s}（x 為一個理論特徵）。"""

    def __init__(self, name, col):
        self.name = name
        self.col = col  # 0 rate_diff, 1 fwd_premium, 2 rate_diff_chg5

    def fit(self, D, t, h, lo, hi, w):
        N = D["logfx"].shape[0]
        ab = np.full((N, 2), np.nan)
        for n in range(N):
            x = D["feat"][n, lo:hi + 1, self.col]
            yv = D["y"][h][n, lo:hi + 1]
            ok = np.isfinite(x) & np.isfinite(yv)
            if ok.sum() < 30:
                continue
            a, b = wridge(x[ok, None], yv[ok], None if w is None else w[ok], 0.0)
            ab[n] = a, b[0]
        return ab

    def predict(self, D, t, h, state):
        return state[:, 0] + state[:, 1] * D["feat"][:, t, self.col]


LINEAR_DEFAULTS = {
    "ridge_returns": {"alpha": 10.0, "n_lags": 20},
    "ridge_returns_feat": {"alpha": 10.0, "n_lags": 20},
    "ridge_pca": {"alpha": 100.0, "n_lags": 5},
    "ridge_pca_lag1": {"alpha": 100.0, "n_lags": 5},
}


def make_linear(name, arm, params=None):
    p = dict(LINEAR_DEFAULTS.get(name, {}))
    p.update(params or {})
    if name == "random_walk":
        return RW()
    if name == "rw_drift":
        return Drift(arm)
    if name == "ridge_returns":
        return RidgePooled(False, **p)
    if name == "ridge_returns_feat":
        return RidgePooled(True, **p)
    if name == "ridge_pca":
        return RidgePCA(f_shift=0, **p)
    if name == "ridge_pca_lag1":
        return RidgePCA(f_shift=1, **p)
    if name == "uip_ols_each":
        return OLSEach("uip_ols_each", 0)
    if name == "fwdp_ols_each":
        return OLSEach("fwdp_ols_each", 1)
    raise ValueError(name)


ALL_LINEAR = ["random_walk", "rw_drift", "ridge_returns", "ridge_returns_feat",
              "uip_ols_each", "fwdp_ols_each", "ridge_pca", "ridge_pca_lag1"]


def build_models(arm, names=None, config=None):
    """config：{模型名: {arm 名: 超參數}}（調參期選出的設定）。"""
    names = names or ALL_LINEAR[:6]
    config = config or {}
    return [make_linear(n, arm, config.get(n, {}).get(arm.name)) for n in names]


# ---------------------------------------------------------------- 檢定（同 monthly/mfx.py）
def nw_tstat(x, lag):
    x = np.asarray(x, float)
    T = len(x)
    xc = x - x.mean()
    v = (xc ** 2).mean()
    for k in range(1, min(lag, T - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (xc[k:] * xc[:-k]).mean()
    if v <= 0:
        return 0.0
    return x.mean() / np.sqrt(v / T)


def dm_cw(y, yhat, lag):
    """回傳 (dm_t, dm_p, cw_t, cw_p)：皆為單尾，H1 模型優於 RW（預測 0）。

    y、yhat 為依時間排序的序列；面板檢定時傳入「各起點對貨幣取平均」後的損失差。"""
    d = y ** 2 - (y - yhat) ** 2
    f = y ** 2 - ((y - yhat) ** 2 - yhat ** 2)
    dt, ct = nw_tstat(d, lag), nw_tstat(f, lag)
    return dt, float(stats.norm.sf(dt)), ct, float(stats.norm.sf(ct))


# ---------------------------------------------------------------- 神經網路（每 refit_every 個起點重估）
class TorchRolling:
    """序列模型的滾動重估版本：輸入過去 L 天 log 匯率（減去最後一天），輸出 1..Hmax 天路徑。

    - 訓練樣本：起點 s ≤ t-1；路徑第 k 天只有在「目標日 s+k ≤ t」且落在估計視窗內時才計入 loss
      （以 mask 處理），所以每個視野使用的樣本與 Ridge／OLS 相同。
    - decay 方案：loss 依目標日的權重加權。
    - 不使用驗證集：epoch 數固定（需在樣本外期間前決定）。
    - refit_every=k：每 k 個起點重估一次，中間的起點用最近一次估計的模型（仍只用 t 以前的資訊）。
    - warm_start：重估時從上一次的權重開始訓練。
    - 換了 D（不同物件）會丟掉已訓練的網路；D 視為不可變，不要原地修改。
    """

    def __init__(self, name, net_fn, arm, L=90, H=22, epochs=20, batch_size=256, lr=1e-3,
                 loss="l1", refit_every=1, warm_start=False, seed=0, zero_head=True,
                 first_epochs=None):
        self.name, self.net_fn, self.arm = name, net_fn, arm
        self.zero_head = zero_head
        self.first_epochs = first_epochs or epochs   # warm start 時第一次估計的 epoch 數
        self.L, self.H, self.epochs, self.bs, self.lr = L, H, epochs, batch_size, lr
        self.loss, self.refit_every, self.warm_start, self.seed = loss, refit_every, warm_start, seed
        self._D = None

    def _prepare(self, D):
        if self._D is D:
            return
        # 換了資料就丟掉舊資料的快取與已訓練的網路，避免沿用
        self._D = D
        self.net, self._t, self._path, self._n_seen, self._since = None, None, None, 0, 0
        lf = D["logfx"]
        N, T = lf.shape
        self._win = np.lib.stride_tricks.sliding_window_view(lf, self.L, axis=1)  # [N, T-L+1, L]
        tgt = np.full((N, T, self.H), np.nan)
        for k in range(1, self.H + 1):
            tgt[:, :T - k, k - 1] = lf[:, k:] - lf[:, :T - k]
        self._tgt = tgt

    def _ctx(self, s_idx):
        x = self._win[:, s_idx - self.L + 1]                  # [N, S, L]
        return x - x[..., -1:]

    def _fit(self, D, t):
        import torch
        torch.set_num_threads(1)     # 小模型多執行緒反而慢上百倍（實測 10 執行緒 127 秒、1 執行緒 0.8 秒）
        torch.manual_seed(self.seed + self._n_seen)
        T = D["logfx"].shape[1]
        if self.arm.kind == "rolling":
            lo = max(self.L - 1, t - self.arm.window + 1 - self.H)
        else:
            lo = self.L - 1
        s = np.arange(lo, t)
        x = self._ctx(s).reshape(-1, self.L)
        y = self._tgt[:, s].reshape(-1, self.H)
        tgt_day = (s[:, None] + np.arange(1, self.H + 1)[None, :])        # [S, H]
        m = tgt_day <= t
        if self.arm.kind == "rolling":
            m &= tgt_day > t - self.arm.window
        wt = m.astype(float)
        if self.arm.kind == "decay":
            wt = wt * 0.5 ** ((t - tgt_day) / self.arm.halflife)
        N = D["logfx"].shape[0]
        wt = np.tile(wt, (N, 1))
        ok = np.isfinite(y)
        wt = np.where(ok, wt, 0.0)
        y = np.where(ok, y, 0.0)
        keep = wt.sum(1) > 0
        xt = torch.tensor(x[keep], dtype=torch.float32)
        yt = torch.tensor(y[keep], dtype=torch.float32)
        wtt = torch.tensor(wt[keep], dtype=torch.float32)
        n_ep = self.epochs
        if self.net is None or not self.warm_start:
            if self.net is None:
                n_ep = self.first_epochs
            self.net = self.net_fn(self.L, self.H)
            if self.zero_head:
                _zero_head(self.net)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        empty = torch.zeros(1, self.L, 0)
        n = xt.shape[0]
        self.net.train()
        for _ in range(n_ep):
            perm = torch.randperm(n)
            for i in range(0, n, self.bs):
                idx = perm[i:i + self.bs]
                out = self.net(xt[idx], empty.expand(len(idx), -1, -1))
                e = out - yt[idx]
                e = e.abs() if self.loss == "l1" else e ** 2
                w = wtt[idx]
                lossv = (e * w).sum() / w.sum().clamp_min(1e-12)
                opt.zero_grad()
                lossv.backward()
                opt.step()
        self._n_seen += 1

    def forecast(self, D, t, h, lo, hi, w):
        import torch
        self._prepare(D)
        if self._t != t:
            if self.net is None or self._since >= self.refit_every - 1:
                self._fit(D, t)
                self._since = 0
            else:
                self._since += 1
            self.net.eval()
            x = torch.tensor(self._ctx(np.array([t]))[:, 0], dtype=torch.float32)
            with torch.no_grad():
                self._path = self.net(x, torch.zeros(x.shape[0], self.L, 0)).numpy()
            self._t = t
        return self._path[:, h - 1]


def _zero_head(net):
    """把輸出層權重與偏誤設為 0：訓練開始時模型的預測等於 RW（報酬 0）。

    log 報酬的尺度約 0.005，隨機初始化的輸出層一開始的預測誤差就是 RW 的數倍；
    少量 epoch 時結果會被初始化主導。"""
    import torch
    for attr in ("linear", "lin_trend", "lin_season", "head"):
        lay = getattr(net, attr, None)
        if lay is not None:
            with torch.no_grad():
                lay.weight.zero_()
                lay.bias.zero_()


TORCH_DEFAULTS = {
    "nlinear": {"epochs": 10, "lr": 1e-3},
    "dlinear": {"epochs": 10, "lr": 1e-3},
    "patchtst": {"epochs": 10, "lr": 3e-4},
}


def build_torch_models(arm, names, config=None, mode="refit", refit_every=5, online_epochs=1,
                       seed=0):
    """mode：
    refit   每 refit_every 個起點從頭重估一次（預設每週），epoch 固定。
    online  第一次完整估計，之後每個起點從上一次的權重再訓練 online_epochs 個 epoch
            （線上更新：新資料進入、舊資料移出視窗，參數逐日微調）。"""
    from fxlib.models import _NLinearNet, _DLinearNet, _PatchTSTNet
    nets = {"nlinear": lambda L, H: _NLinearNet(L, H),
            "dlinear": lambda L, H: _DLinearNet(L, H),
            "patchtst": lambda L, H: _PatchTSTNet(L, H)}
    config = config or {}
    out = []
    for n in names:
        p = dict(TORCH_DEFAULTS[n])
        p.update(config.get(n, {}).get(arm.name, {}) or {})
        if mode == "refit":
            m = TorchRolling(n, nets[n], arm, epochs=p["epochs"], lr=p["lr"],
                             refit_every=refit_every, seed=seed)
        else:
            m = TorchRolling(f"{n}_online", nets[n], arm, epochs=online_epochs, lr=p["lr"],
                             refit_every=1, warm_start=True, first_epochs=p["epochs"], seed=seed)
        out.append(m)
    return out
