# FX Forecasting with Economic Theory and Modern Time-Series Models

本專案研究**多國匯率預測（FX forecasting）**，比較 Random Walk、傳統 machine learning、線性 time-series model、Transformer 系列與 foundation model，並檢驗 **UIRP / CIRP 等經濟理論變數是否能提升匯率預測能力**。

目前 repo 同時保留：

1. **早期模型實驗**：Transformer、Informer、Autoformer、PatchTST 等原始訓練程式與輸出。
2. **最終嚴謹評估框架**：位於 `experiments/`，修正早期實驗中的資料洩漏與評估設計問題，加入 rolling-origin backtest、統計檢定與超參數敏感度分析。

> 若要了解本專案的最終研究結論，請以 `experiments/` 的結果為主，而不是早期單一測試視窗的模型輸出。

---

## Research Context

本專案延伸自 NSTC 大專學生研究計畫：

**「基於評價理論與圖神經網路預測匯率之研究」**

NSTC 113-2813-C-008-073-E

後續實驗聚焦於：

- 經濟理論變數是否提供可用的匯率資訊；
- Transformer 類模型是否能穩健優於 Random Walk；
- 同一模型在不同貨幣、不同時間頻率、跨貨幣資訊下的預測表現；
- 預測改善是否具備統計顯著性。

---

## Final Research Design

最終評估框架位於：

```text
experiments/
```

核心設定如下：

| 項目 | 設定 |
|---|---|
| 貨幣序列 | 11 條獨立貨幣序列 |
| Eurozone | 將重複的歐元區序列去重 |
| Context length | 90 trading days |
| Forecast horizon | 30 trading days |
| Backtest | 2 個年度區間 × 每區間 52 個 rolling origins |
| Test stride | 5 trading days |
| Neural seeds | 3 |
| Validation | 測試區間前 250 天 |
| Leakage control | train/validation target 與 test 之間保留 30 天 embargo |
| Error metrics | MASE、sMAPE、MAE、MSE、h=1/5/14/30 absolute error |
| Statistical tests | Diebold-Mariano（HAC + HLN 修正） |

所有最終模型只使用**預測起點當下可取得的資訊**，避免把未來 FFX / interest rate 誤送入 future covariates。

---

## Economic-Theory Features

目前主要理論導向特徵包括：

- `log_ret`：FX log return
- `rate_diff`：本國利率 − 美國利率，對應 UIRP 核心資訊
- `fwd_premium`：`(FFX - FX) / FX`，對應 CIRP / forward premium
- `rate_diff_chg5`：利差 5 日變化

實作位置：

```text
experiments/fxlib/data.py
```

---

## Models

最終框架比較的模型包含：

### Baselines
- Random Walk
- Random Walk + drift

### Statistical / Machine Learning
- Ridge regression
- Ridge + economic-theory features
- Random Forest
- Random Forest + economic-theory features
- MLP
- MLP + economic-theory features

### Modern Time-Series Models
- NLinear
- DLinear
- PatchTST
- PatchTST + economic-theory features
- tuned NLinear / DLinear / PatchTST

### Transformer / Foundation Models
- HF TimeSeriesTransformer
- Chronos-Bolt small (zero-shot)

Repo 根目錄另外保留較早期的：

- `transformer.py`
- `informer.py`
- `autoformer.py`
- `PatchTST.py`

這些檔案主要用於保留研究歷程與早期模型實作。

---

## Final Results

> **注意**：本節數字為 2026-12 以 `feat_lag=1`（理論特徵延後一天，修正遠期匯率時間戳洩漏，見下方 Extension Experiments）重跑的結果，DM 檢定以 MASE 為損失（雙尾）；月頻長視野實驗見 [`experiments/docs/monthly_fundamentals_report.md`](experiments/docs/monthly_fundamentals_report.md)。

### 預測誤差：沒有模型穩健勝過 Random Walk

跨 **11 貨幣 × 104 rolling origins**：

| Model | MASE | DM p-value vs Random Walk |
|---|---:|---:|
| Ridge (returns only) | **5.026** | 0.324 |
| Random Walk | 5.042 | — |
| Tuned PatchTST | 5.055 | 0.872 |
| Ridge + theory features | 5.076 | 0.378 |
| Tuned Ridge | 5.089 | 0.292 |
| HF TimeSeriesTransformer | 6.190 | 0.006 |

Ridge（只用落後報酬）的平均 MASE 最低，但與 Random Walk 的差異**未達統計顯著**；加入延後一天的理論特徵後反而略差於 Random Walk。（加拿大利率自 2021-10 起停在 0.12%，含理論特徵的模型（包含兩折都選用理論特徵的 Tuned Ridge）都受影響、尚未重算，見 [`evaluation_design_2026_12.md`](experiments/docs/evaluation_design_2026_12.md) §11.4。）

修正 future-covariate leakage 後，原本的 HF TimeSeriesTransformer 反而顯著差於 Random Walk。

因此目前結果不支持「Transformer 可以穩健擊敗 Random Walk」這個結論。

---

## Why the Final Framework Is Different from the Early Experiments

研究後期重新檢查早期程式與結果後，發現數個會影響結論的重要問題：

1. **Future-covariate leakage**
   早期 HF TimeSeriesTransformer 將未來區間的 FFX / interest rate 作為 dynamic features，會高估模型效果。

2. **Single test window**
   只用最後 30 天做一次測試，結果容易受單一市場狀態影響。

3. **Validation overlap**
   早期 validation 並非完全獨立的 hold-out signal。

4. **Eurozone duplication**
   多個歐元區國家在 1999 年後實際上對應同一條 EUR 序列，若分開計算會重複加權。

5. **No formal significance tests**
   早期只比較平均誤差，無法判斷差異是否只是抽樣波動。

因此最終研究改採沒有未來共變數的 rolling-origin backtest，並增加統計檢定與 robustness analysis（之後另外發現遠期匯率有時間戳洩漏，見下方 Extension Experiments；現行程式以 `feat_lag=1` 修正）。

---

## Robustness Checks

目前已完成：

- 2 個不同年度測試區間；
- validation-only hyperparameter selection；
- neural models multi-seed evaluation；
- Ridge 超參數 sensitivity grid；
- Diebold-Mariano test vs Random Walk；
- 額外 Random Walk challenge：
  - shrinkage forecast combination
  - forward-premium bias（2026-12 更正：已改讀 fwd_premium（`ctx_feat` 索引 2）並重跑。fwd_bias 在 6 個年度 fold 的整段路徑 MAE 比為 1.013（level MAE 版 DM p=0.026），h=1 為 1.003（p=0.004）、h=30 為 1.021（p=0.032），顯著差於 RW。注意：AUD、CAD、DKK、JPY、NOK、CHF、GBP 的遠期溢價受取價時間差影響、以雜訊為主，6 個 fold 選到的 γ 都在網格邊界 ±2；只看 EUR、KRW、SEK、TWD 四種貨幣，fwd_bias 的 MASE 比為 1.031，同樣差於 RW）
  - dollar factor
  - momentum / reversal
  - 6 個年度 fold、共 312 個 rolling origins（`--stride` 可調得更密，已提交的結果為 stride 5）

即使擴充 Random Walk challenge，仍沒有預測穩健、顯著擊敗 Random Walk。

---

## Repository Structure

```text
.
├── transformer.py
├── informer.py
├── autoformer.py
├── PatchTST.py
├── nations/                         # 各國整理後資料
├── data/                            # 原始 / 中間資料
├── transformer/                     # 早期 Transformer outputs
├── informer/                        # 早期 Informer outputs
├── autoformer/                      # 早期 Autoformer outputs
├── *_with_feature/                  # 早期加入額外特徵的實驗
│
└── experiments/
    ├── fxlib/
    │   ├── data.py                  # data / features（feat_lag=1 修正遠期匯率時間戳洩漏）
    │   ├── models.py                # 統一模型介面
    │   └── backtest.py              # metrics / DM test
    ├── run_experiments.py           # 主 rolling-origin 實驗
    ├── sklearn_exp.py               # Random Forest / MLP
    ├── hf_transformer_exp.py        # HF Transformer 無未來共變數重測
    ├── chronos_exp.py               # Chronos-Bolt zero-shot
    ├── tune_experiments.py          # validation-based tuning
    ├── rw_challenge.py              # Random Walk 專項挑戰
    ├── make_report.py               # 彙整表格與圖表
    ├── docs/
    │   ├── original_code_report.md
    │   ├── modified_code_report.md
    │   └── performance_report.md
    └── results/
        ├── full_project_report.md
        ├── report.md
        ├── summary.csv
        └── ...
```

---

## Extension Experiments (2026-10) — 請先讀這一節

`experiments/ext_*.py` 與 `experiments/results_ext/` 為後續延伸實驗，以預測誤差評估，探討三個問題：同一模型在不同匯率是否一致（全域 / 區域 / 留一貨幣訓練、轉移矩陣）、多頻率（日/週/月）整合、同時間其他匯率的資訊（跨貨幣 Ridge、iTransformer、跨貨幣 PatchTST）。

**重要：延伸實驗發現兩個會影響上方 Final Results 的問題**（詳見 [`experiments/docs/extension_report.md`](experiments/docs/extension_report.md) §0）：

1. **遠期匯率時間戳洩漏**。AUD、CAD、DKK、JPY、NOK、CHF、GBP 七個貨幣的 FFX（RFV 來源）取價時間晚於 WM/R 即期定盤，`fwd_premium` 因此含有次日即期報酬的資訊（與次日報酬相關 0.43–0.51）。洩漏使 Ridge + 理論特徵的 MASE 比由 1.007（特徵延後一天）降為 0.993，看起來優於 Random Walk；特徵延後一天後此優勢消失。2026-12 已以 `feat_lag=1` 重跑，上方 Final Results 為修正後數字。
2. **合併 DM 檢定以 level 單位 MAE 計算**，KRW 佔合併 MAE 的 86%（現行 `summarize` 已改以 MASE 為 `dm_p` 的損失）。MASE 版本見 `experiments/results/summary.csv` 的 `dm_p`（level MAE 版為 `mae_dm_p`）；「無模型顯著優於 Random Walk」的結論不變。

延伸實驗本身的結論：三個問題都**沒有**產生穩健優於 Random Walk 的預測；唯一的跨貨幣效果只在 KRW/TWD（定盤時間落後 G10 所致），其餘貨幣為零。各模型適合的資料類型、優缺點與架構解釋見 [`experiments/docs/model_comparison.md`](experiments/docs/model_comparison.md)。

```powershell
.\.venv\Scripts\python.exe experiments\ext_analysis_existing.py   # 既有結果的跨貨幣一致性分析
.\.venv\Scripts\python.exe experiments\ext_consistency.py         # 全域/區域/留一貨幣 + 轉移矩陣
.\.venv\Scripts\python.exe experiments\ext_multiscale.py          # 日/週/月多尺度
.\.venv\Scripts\python.exe experiments\ext_crosspair.py           # 跨貨幣模型
.\.venv\Scripts\python.exe experiments\ext_leak_check.py          # 遠期溢價洩漏檢查
.\.venv\Scripts\python.exe experiments\ext_report.py              # 彙整表格與圖
```

## Key Reports

建議依下列順序閱讀：

1. **詳細模型表現與所有主要數值**
   [`experiments/docs/performance_report.md`](experiments/docs/performance_report.md)

2. **自動產生的結果報告**
   [`experiments/results/report.md`](experiments/results/report.md)

3. **完整研究報告（2026-08 歷史版，理論特徵未延後）**
   [`experiments/results/full_project_report.md`](experiments/results/full_project_report.md)

4. **原始程式問題分析**
   [`experiments/docs/original_code_report.md`](experiments/docs/original_code_report.md)

5. **改善後程式架構說明**
   [`experiments/docs/modified_code_report.md`](experiments/docs/modified_code_report.md)

---

## Environment

主要環境：

- Windows
- Python 3.12.3
- pip

建立環境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Quick Smoke Test

先確認原始四個 time-series model 可以正常載入與執行：

```powershell
.\.venv\Scripts\python.exe smoke_test.py
```

Smoke test 涵蓋：

- Transformer
- Informer
- Autoformer
- PatchTST

---

## Reproduce the Final Experiments

以下為主要實驗流程：

```powershell
.\.venv\Scripts\python.exe experiments\run_experiments.py
.\.venv\Scripts\python.exe experiments\sklearn_exp.py
.\.venv\Scripts\python.exe experiments\hf_transformer_exp.py
.\.venv\Scripts\python.exe experiments\chronos_exp.py
.\.venv\Scripts\python.exe experiments\tune_experiments.py
.\.venv\Scripts\python.exe experiments\rw_challenge.py
.\.venv\Scripts\python.exe experiments\make_report.py
```

大部分實驗腳本亦提供 `--smoke` 模式，可先用較小規模確認環境。

完整 neural-model training 在 CPU-only 環境可能需要數小時。

---

## Research Limitations

目前結果仍有以下限制：

- 合併 DM 檢定原以 level MAE 計算，高價位貨幣（KRW）權重過大；上方 Final Results 主表已改以 MASE 為損失（level MAE 版為 `mae_dm_p`），但 `rw_challenge.py` 的 DM 仍是 level MAE 版。
- 7 個貨幣的遠期匯率有時間戳洩漏（見上方 Extension Experiments），已以 `feat_lag=1` 修正並重跑；這 7 個貨幣的遠期溢價仍以取價時間差造成的雜訊為主，遠期溢價偏誤模型在這些貨幣上不是乾淨的檢驗。
- Chronos 的預訓練資料可能包含部分金融時間序列，因此 zero-shot 結果僅作 baseline。
- 本研究結果不支持任何模型穩健優於 Random Walk。

若進一步投稿，可優先考慮：

- 延長至更多市場週期；
- 使用 cluster-aware / block-bootstrap inference；
- 依真正資料發布時點加入月頻 PPP / Taylor-rule 等 macro features。

---

## Related Repository

早期的資料處理、經濟理論變數與 classical ML 實驗另見：

**[ChiJiun/FX-predect-v2](https://github.com/ChiJiun/FX-predect-v2)**

該 repo 可視為本研究的前期 exploratory stage；本 repo 的 `experiments/` 為目前最終、較嚴謹的 evaluation framework。

---

## Status

目前核心研究流程、模型比較、rolling-origin evaluation、統計檢定、robustness analysis 與結果報告皆已完成。

**專案現階段可作為研究結案成果；若要進一步投稿，建議針對 inference 與更長期 backtest 再強化。**
