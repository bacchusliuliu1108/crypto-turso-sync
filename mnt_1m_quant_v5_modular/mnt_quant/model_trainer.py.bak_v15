"""
Walk-Forward v9.0 冲量增强双向动量模型训练模块 (model_trainer.py)：
基于 727 笔实盘因子 IC 升级先验锚点，重点赋能【脱离 EMA105 冲量 (f_slope_1d) + 15m SAR 趋势发散度 (f_trend_1h_4h) + 箱体突破 (f_donchian_brk)】。
"""

import numpy as np
import pandas as pd

from .config import (
    BEIJING_TZ,
    FACTOR_NAMES,
    TB_HORIZON_BARS,
    TB_PT_PCT,
    TB_SL_PCT,
    TF_MS,
    WF_RETRAIN_STEP_BARS,
    WF_TRAIN_WINDOW_BARS,
    atomic_write_json,
)

MODEL_SCHEMA_VERSION = "wf_dual_sar15m_v9.0"
# 对齐 727 笔实盘真实 IC 贡献排序：冲量偏离(0.16) + 15mSAR趋势斜率(0.18) + 箱体突破(0.20) + 宏观1d(0.11) + 双RSI(0.12) + 大盘共振(0.11)
DEFAULT_PRIOR_WEIGHTS = [0.11, 0.05, 0.16, 0.20, 0.07, 0.12, 0.18, 0.11]


def compute_symmetric_3h_trend_labels(c: np.ndarray, h: np.ndarray, l: np.ndarray) -> np.ndarray:
    n = len(c)
    y = np.zeros(n, dtype=float)
    if n <= 30:
        return y

    s_h = pd.Series(h)
    s_l = pd.Series(l)
    s_c = pd.Series(c)

    max_h = s_h.iloc[::-1].rolling(TB_HORIZON_BARS, min_periods=1).max().iloc[::-1].shift(-1).to_numpy()
    min_l = s_l.iloc[::-1].rolling(TB_HORIZON_BARS, min_periods=1).min().iloc[::-1].shift(-1).to_numpy()
    c_end = s_c.shift(-TB_HORIZON_BARS).bfill().to_numpy()

    safe_c = np.maximum(c, 1e-9)
    up_exc = np.nan_to_num((max_h / safe_c) - 1.0, nan=0.0)
    dn_exc = np.nan_to_num(1.0 - (min_l / safe_c), nan=0.0)
    end_ret = np.nan_to_num((c_end / safe_c) - 1.0, nan=0.0)

    clean_long = (up_exc >= TB_PT_PCT) & (dn_exc < TB_SL_PCT)
    clean_short = (dn_exc >= TB_PT_PCT) & (up_exc < TB_SL_PCT)
    mid_score = np.clip(((up_exc - dn_exc) * 0.55 + end_ret * 0.45) / TB_PT_PCT, -0.85, 0.85)

    y = np.where(clean_long, 1.0, np.where(clean_short, -1.0, mid_score))
    if n > TB_HORIZON_BARS:
        y[-TB_HORIZON_BARS:] = 0.0
    return np.nan_to_num(y, nan=0.0)


def train_walk_forward_model(
    feature_df: pd.DataFrame,
    model_save_path: str | None = None,
) -> dict:
    n = len(feature_df)
    ts_arr = feature_df["ts_1m"].to_numpy(dtype=np.int64)
    c = feature_df["mnt_close"].to_numpy(dtype=float)
    h = feature_df["mnt_high"].to_numpy(dtype=float)
    l = feature_df["mnt_low"].to_numpy(dtype=float)
    is_crit = feature_df["is_critical_point"].to_numpy(dtype=bool)
    X = np.nan_to_num(feature_df[FACTOR_NAMES].to_numpy(dtype=float), nan=0.0)
    k_dim = len(FACTOR_NAMES)

    y_tb = compute_symmetric_3h_trend_labels(c, h, l)

    prior_w = np.array(DEFAULT_PRIOR_WEIGHTS, dtype=float)
    prior_w = prior_w / np.sum(prior_w)

    latest_w = prior_w.copy()
    latest_b = 0.0
    eye = np.eye(k_dim)
    retrain_count = 0
    windows_schedule: list[dict] = []

    for test_start in range(0, n, WF_RETRAIN_STEP_BARS):
        test_end = min(n, test_start + WF_RETRAIN_STEP_BARS)
        train_end = test_start - TB_HORIZON_BARS
        train_start = max(1500, train_end - WF_TRAIN_WINDOW_BARS)

        w_curr = prior_w.copy()
        b_curr = 0.0
        if train_end > train_start + 3000:
            crit_rel = np.flatnonzero(is_crit[train_start:train_end])[::3]
            grid_rel = np.arange(0, train_end - train_start, 15, dtype=int)
            sample_rel = np.unique(np.concatenate([crit_rel, grid_rel]))

            if len(sample_rel) >= 80:
                X_tr = X[train_start + sample_rel]
                y_tr = y_tb[train_start + sample_rel]
                y_mean = float(np.mean(y_tr))
                reg_lambda = max(120.0, 0.65 * len(y_tr))
                w_ols = np.linalg.solve(
                    X_tr.T @ X_tr + reg_lambda * eye,
                    X_tr.T @ (y_tr - y_mean) + reg_lambda * 0.50 * prior_w,
                )
                w_pos = np.clip(np.nan_to_num(w_ols, nan=0.0), 0.03, 0.34)
                w_curr = 0.65 * (w_pos / np.sum(w_pos)) + 0.35 * prior_w
                w_curr = w_curr / np.sum(w_curr)
                b_curr = float(np.clip(y_mean * 0.10, -0.04, 0.04))
                latest_w = w_curr.copy()
                latest_b = b_curr
                retrain_count += 1

        windows_schedule.append(
            {
                "start_ts": int(ts_arr[test_start]),
                "end_ts": int(ts_arr[test_end - 1]),
                "weights": [round(float(x), 6) for x in w_curr],
                "intercept": round(float(b_curr), 6),
            }
        )

    now_bj = pd.Timestamp.now(tz=BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")
    artifact = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "trained_at_beijing": now_bj,
        "feature_names": list(FACTOR_NAMES),
        "retrain_count": retrain_count,
        "earliest_data_ts": int(ts_arr[0]) if n > 0 else 0,
        "trained_last_ts": int(ts_arr[-1]) if n > 0 else 0,
        "retrain_step_ms": int(WF_RETRAIN_STEP_BARS * TF_MS),
        "latest_weights": {fn: round(float(latest_w[idx]), 4) for idx, fn in enumerate(FACTOR_NAMES)},
        "latest_weights_vec": [round(float(x), 6) for x in latest_w],
        "latest_intercept": round(float(latest_b), 6),
        "windows": windows_schedule,
    }

    if model_save_path:
        atomic_write_json(artifact, model_save_path)
        print(
            f"  - [Walk-Forward v9.0 Top-IC冲量增强模型训练完成] 滚动重训 {retrain_count} 个窗口 -> {model_save_path}",
            flush=True,
        )
    else:
        print(f"  - [Walk-Forward v9.0 Top-IC冲量增强模型训练完成] 共滚动重训 {retrain_count} 个窗口", flush=True)

    return artifact
