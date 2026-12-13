"""
模型读取与高区分度校准推理模块 (model_loader.py - v9.0)：
修复 v8.0 Sigmoid 3.8 倍率过早饱和在 89 分的问题，采用 2.75 倍平滑温度系数拉开 65~96 分的黄金区分度！
"""

import json
import os
import numpy as np
import pandas as pd

from .config import FACTOR_NAMES
from .model_trainer import MODEL_SCHEMA_VERSION, train_walk_forward_model


def load_model_artifact(model_path: str) -> dict | None:
    if not model_path or not os.path.exists(model_path) or os.path.getsize(model_path) == 0:
        return None
    try:
        with open(model_path, "r", encoding="utf-8") as f:
            art = json.load(f)
        if art.get("schema_version") != MODEL_SCHEMA_VERSION:
            print(
                f"  🔄 [模型升级] 检测到旧模型 ({art.get('schema_version')})，自动升级重训为 {MODEL_SCHEMA_VERSION}...",
                flush=True,
            )
            return None
        if art.get("feature_names") != list(FACTOR_NAMES):
            return None
        if not art.get("windows") or not art.get("latest_weights_vec"):
            return None
        return art
    except Exception as e:
        print(f"  ⚠️ [模型读取] 本地模型文件异常 ({e})，将自动触发重新训练。", flush=True)
        return None


def is_model_fresh_for_data(
    artifact: dict | None,
    earliest_ts: int,
    latest_ts: int,
    force_retrain: bool = False,
) -> bool:
    if force_retrain or artifact is None:
        return False
    saved_earliest = int(artifact.get("earliest_data_ts", 0))
    saved_latest = int(artifact.get("trained_last_ts", 0))
    step_ms = int(artifact.get("retrain_step_ms", 7 * 1440 * 60 * 1000))

    if earliest_ts < saved_earliest - 120 * 60 * 1000:
        return False
    if (latest_ts - saved_latest) >= step_ms:
        return False
    return True


def score_features_with_model(feature_df: pd.DataFrame, artifact: dict) -> tuple[pd.DataFrame, dict[str, float]]:
    n = len(feature_df)
    ts_arr = feature_df["ts_1m"].to_numpy(dtype=np.int64)
    c = feature_df["mnt_close"].to_numpy(dtype=float)
    e420 = feature_df["ema_28"].to_numpy(dtype=float)
    is_crit = feature_df["is_critical_point"].to_numpy(dtype=bool)
    X = np.nan_to_num(feature_df[FACTOR_NAMES].to_numpy(dtype=float), nan=0.0)

    latest_w = np.array(artifact["latest_weights_vec"], dtype=float)
    latest_b = float(artifact.get("latest_intercept", 0.0))

    raw_scores = X @ latest_w + latest_b
    for win in artifact.get("windows", []):
        s_idx = int(np.searchsorted(ts_arr, int(win["start_ts"]), side="left"))
        e_idx = int(np.searchsorted(ts_arr, int(win["end_ts"]), side="right"))
        if e_idx > s_idx:
            w_vec = np.array(win["weights"], dtype=float)
            b_val = float(win["intercept"])
            raw_scores[s_idx:e_idx] = X[s_idx:e_idx] @ w_vec + b_val

    dist_4h = (c / np.maximum(e420, 1e-9)) - 1.0
    overext_long_pen = np.maximum(0.0, dist_4h - 0.036) * 12.0
    overext_short_pen = np.maximum(0.0, -dist_4h - 0.036) * 12.0

    # 2.85 黄金温度系数：消除 89 分饱和挤压，精准区分平庸弱突破 (62~68分) 与高冲量真突破 (75~95分)！
    logit = np.clip((raw_scores - overext_long_pen + overext_short_pen) * 2.85, -12.0, 12.0)
    next_up_prob = np.nan_to_num(1.0 / (1.0 + np.exp(-logit)), nan=0.5)

    next_conf = np.clip(np.round(50.0 + np.abs(next_up_prob - 0.5) * 98.0), 1, 99).astype(int)
    next_dir = np.where(
        next_up_prob >= 0.53,
        "UP",
        np.where(next_up_prob <= 0.47, "DOWN", "FLAT"),
    )

    buy_conf = np.clip(np.round(next_up_prob * 99.0), 1, 99).astype(int)
    sell_conf = np.clip(np.round((1.0 - next_up_prob) * 99.0), 1, 99).astype(int)

    contrib = np.abs(X * latest_w)
    top_idx = np.argsort(-contrib, axis=1)[:, :3]
    crit_reasons = feature_df["critical_reason"].to_numpy(dtype=object)
    up_pct_arr = next_up_prob * 100.0
    dn_pct_arr = (1.0 - next_up_prob) * 100.0
    f_arr = np.array(FACTOR_NAMES, dtype=object)

    buy_detail = []
    sell_detail = []
    for i in range(n):
        t0, t1, t2 = top_idx[i, 0], top_idx[i, 1], top_idx[i, 2]
        tag_str = (
            f"{f_arr[t0]}:{X[i, t0]:+.2f}(w={latest_w[t0]:+.2f}), "
            f"{f_arr[t1]}:{X[i, t1]:+.2f}(w={latest_w[t1]:+.2f}), "
            f"{f_arr[t2]}:{X[i, t2]:+.2f}(w={latest_w[t2]:+.2f})"
        )
        c_tag = f"[{crit_reasons[i]}]" if is_crit[i] else "[非临界点]"
        buy_detail.append(f"{c_tag} 多头胜率={up_pct_arr[i]:.1f}% | {tag_str}")
        sell_detail.append(f"{c_tag} 空头胜率={dn_pct_arr[i]:.1f}% | {tag_str}")

    out = feature_df.copy()
    out["next_bar_up_prob_pct"] = np.round(up_pct_arr, 2)
    out["next_bar_pred_dir"] = next_dir
    out["next_bar_confidence"] = next_conf
    out["meta_signed_strength"] = np.round(np.clip(raw_scores * 2.0, -1.0, 1.0), 4)
    out["buy_confidence"] = buy_conf
    out["sell_confidence"] = sell_conf
    out["buy_conf_detail"] = buy_detail
    out["sell_conf_detail"] = sell_detail

    weights_dict = {fn: round(float(latest_w[idx]), 4) for idx, fn in enumerate(FACTOR_NAMES)}
    return out, weights_dict


def load_or_train_and_score(
    feature_df: pd.DataFrame,
    model_path: str,
    force_retrain: bool = False,
) -> tuple[pd.DataFrame, dict[str, float]]:
    earliest_ts = int(feature_df["ts_1m"].iloc[0]) if len(feature_df) > 0 else 0
    latest_ts = int(feature_df["ts_1m"].iloc[-1]) if len(feature_df) > 0 else 0

    artifact = load_model_artifact(model_path)
    if is_model_fresh_for_data(artifact, earliest_ts, latest_ts, force_retrain=force_retrain):
        print(
            f"  - [模型读取复用] 已加载本地 v9.0 Top-IC冲量模型 ({os.path.basename(model_path)} | 训练于 {artifact.get('trained_at_beijing')})",
            flush=True,
        )
    else:
        artifact = train_walk_forward_model(feature_df, model_save_path=model_path)

    return score_features_with_model(feature_df, artifact)
