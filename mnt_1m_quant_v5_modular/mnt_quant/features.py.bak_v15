"""
多周期降噪特征工程模块 (features.py - v14.0 防过拟合精炼版)：
1. 100% 兼容本地 wf_dual_sar15m_v9.0 模型秒读推理；
2. 将 1h 快启结构加分严格锁定在 15m SAR 翻转前 2 根黄金窗口 (sar_idx <= 2，H1/H2 双样本验证高胜率区)，剔除第 3 根滞后衰竭噪音。
"""

import numpy as np
import pandas as pd

from .config import (
    BOLL_PERIOD,
    BOLL_STD_MULT,
    DONCHIAN_HIGH_BARS,
    FACTOR_NAMES,
    INTRADAY_BOX_BARS,
    SAR_AF_MAX,
    SAR_AF_START,
    SAR_AF_STEP,
    SECONDARY_MACRO_SYMBOL,
    SUSTAIN_CONFIRM_BARS,
    TARGET_SYMBOL,
)


def compute_parabolic_sar(
    high: np.ndarray,
    low: np.ndarray,
    af_start: float = 0.018,
    af_step: float = 0.018,
    af_max: float = 0.18,
):
    n = len(high)
    sar = np.zeros(n, dtype=float)
    bull = np.ones(n, dtype=bool)
    trigger_px = np.zeros(n, dtype=float)
    af_arr = np.zeros(n, dtype=float)
    run_len = np.ones(n, dtype=int)

    if n == 0:
        return sar, bull, trigger_px, af_arr, run_len

    af = af_start
    ep = high[0]
    sar[0] = low[0]
    trigger_px[0] = low[0]
    af_arr[0] = af

    for i in range(1, n):
        prev_sar = sar[i - 1]
        prev_bull = bull[i - 1]
        curr_sar = prev_sar + af * (ep - prev_sar)

        if prev_bull:
            curr_sar = min(curr_sar, low[i - 1], low[i - 2]) if i >= 2 else min(curr_sar, low[i - 1])
            trigger_px[i] = curr_sar
            if low[i] < curr_sar:
                bull[i] = False
                curr_sar = max(ep, high[i])
                ep = low[i]
                af = af_start
                run_len[i] = 1
            else:
                bull[i] = True
                run_len[i] = run_len[i - 1] + 1
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_step, af_max)
        else:
            curr_sar = max(curr_sar, high[i - 1], high[i - 2]) if i >= 2 else max(curr_sar, high[i - 1])
            trigger_px[i] = curr_sar
            if high[i] > curr_sar:
                bull[i] = True
                curr_sar = min(ep, low[i])
                ep = high[i]
                af = af_start
                run_len[i] = 1
            else:
                bull[i] = False
                run_len[i] = run_len[i - 1] + 1
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_step, af_max)

        sar[i] = curr_sar
        af_arr[i] = af

    return sar, bull, trigger_px, af_arr, run_len


def compute_15m_sar_mapped_to_1m(ts_1m: np.ndarray, h_1m: np.ndarray, l_1m: np.ndarray, c_1m: np.ndarray):
    tf15_ms = 15 * 60 * 1000
    bucket_15m = (ts_1m // tf15_ms) * tf15_ms
    tmp = pd.DataFrame({"b15": bucket_15m, "h": h_1m, "l": l_1m})
    g15 = tmp.groupby("b15", sort=True).agg(h15=("h", "max"), l15=("l", "min")).reset_index()

    sar15, bull15, trig15, af15, run15 = compute_parabolic_sar(
        g15["h15"].to_numpy(dtype=float),
        g15["l15"].to_numpy(dtype=float),
        SAR_AF_START,
        SAR_AF_STEP,
        SAR_AF_MAX,
    )
    g15["prev_sar"] = pd.Series(sar15).shift(1).bfill()
    g15["prev_bull"] = pd.Series(bull15).shift(1).bfill().astype(bool)
    g15["prev_trig"] = pd.Series(trig15).shift(1).bfill()
    g15["prev_af"] = pd.Series(af15).shift(1).bfill()
    g15["prev_run"] = pd.Series(run15).shift(1).bfill().astype(int)

    mapped = pd.merge(pd.DataFrame({"b15": bucket_15m}), g15, on="b15", how="left")
    p_sar = mapped["prev_sar"].to_numpy(dtype=float)
    p_bull = mapped["prev_bull"].to_numpy(dtype=bool)
    p_trig = mapped["prev_trig"].to_numpy(dtype=float)
    p_af = mapped["prev_af"].to_numpy(dtype=float)
    p_run = mapped["prev_run"].to_numpy(dtype=int)

    live_flip_to_bull = (~p_bull) & (c_1m > p_sar * 1.0004)
    live_flip_to_bear = p_bull & (c_1m < p_sar * 0.9996)

    final_bull = np.where(live_flip_to_bull, True, np.where(live_flip_to_bear, False, p_bull))
    final_af = np.where(live_flip_to_bull | live_flip_to_bear, SAR_AF_START, p_af)
    final_run = np.where(live_flip_to_bull | live_flip_to_bear, 1, p_run)
    return p_sar, final_bull, p_trig, final_af, final_run


def compute_macro_regime_1m(sym_df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    d = sym_df[["ts_1m", "open", "high", "low", "close", "volume"]].copy()
    d = d.sort_values("ts_1m").drop_duplicates("ts_1m").reset_index(drop=True)
    eps = 1e-9
    c, h, l = d["close"], d["high"], d["low"]
    ma_fast = c.ewm(span=240, adjust=False).mean()
    ma_slow = c.ewm(span=1440, adjust=False).mean()
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(240, min_periods=20).mean().bfill().fillna(1e-6)
    slope_slow = (ma_slow - ma_slow.shift(120)) / (atr * 20.0 + eps)
    spread_norm = (ma_fast - ma_slow) / (atr * 12.0 + eps)

    ret_15m = (c / c.shift(15).bfill() - 1.0).fillna(0.0)
    score = np.clip(spread_norm * 0.65 + np.clip(slope_slow, -1.0, 1.0) * 0.35, -1.0, 1.0)
    reg = np.where(score > 0.15, "上涨", np.where(score < -0.15, "下跌", "震荡"))
    lag_reg = pd.Series(reg, index=d.index).shift(1).fillna("震荡")
    lag_score = pd.Series(score, index=d.index).shift(1).fillna(0.0)
    lag_ret15 = pd.Series(ret_15m, index=d.index).shift(1).fillna(0.0)
    return pd.DataFrame(
        {
            "ts_1m": d["ts_1m"],
            f"{prefix}_regime": lag_reg,
            f"{prefix}_macro_score": np.round(np.nan_to_num(lag_score.to_numpy(dtype=float), nan=0.0), 4),
            f"{prefix}_ret_15m": np.round(np.nan_to_num(lag_ret15.to_numpy(dtype=float), nan=0.0), 5),
        }
    )


def build_mnt_1m_indicators(mnt_df: pd.DataFrame) -> pd.DataFrame:
    d = mnt_df[["ts_1m", "open", "high", "low", "close", "volume"]].copy()
    d = d.sort_values("ts_1m").drop_duplicates("ts_1m").reset_index(drop=True)

    ts_arr = d["ts_1m"].to_numpy(dtype=np.int64)
    o = d["open"].to_numpy(dtype=float)
    h = d["high"].to_numpy(dtype=float)
    l = d["low"].to_numpy(dtype=float)
    c = d["close"].to_numpy(dtype=float)
    v = d["volume"].to_numpy(dtype=float)

    s_c = pd.Series(c)
    s_h = pd.Series(h)
    s_l = pd.Series(l)
    s_v = pd.Series(v)

    sar, bull, trig_px, af_arr, run_len = compute_15m_sar_mapped_to_1m(ts_arr, h, l, c)

    boll_mid = s_c.rolling(BOLL_PERIOD, min_periods=30).mean().bfill()
    boll_std = s_c.rolling(BOLL_PERIOD, min_periods=30).std(ddof=1).fillna(0.0)
    boll_up = boll_mid + BOLL_STD_MULT * boll_std
    boll_dn = boll_mid - BOLL_STD_MULT * boll_std

    rng_15m = (s_h.rolling(15, min_periods=3).max() - s_l.rolling(15, min_periods=3).min()).bfill()
    atr_15m = rng_15m.ewm(span=210, adjust=False).mean().bfill().fillna(0.001)

    ema_5m = s_c.ewm(span=5, adjust=False).mean()
    ema_15m = s_c.ewm(span=15, adjust=False).mean()
    ema_105m = s_c.ewm(span=105, adjust=False).mean()
    ema_420m = s_c.ewm(span=420, adjust=False).mean()
    ema_1d = s_c.ewm(span=1440, adjust=False).mean()

    vol_15m_sum = s_v.rolling(15, min_periods=5).sum().bfill()
    vol_15m_ma = (s_v.shift(15).rolling(300, min_periods=30).sum().bfill() / 20.0).clip(lower=1e-9)

    delta_15 = (s_c - s_c.shift(15)).fillna(0.0)
    gain_h = delta_15.clip(lower=0.0).ewm(alpha=1.0 / 210.0, adjust=False).mean()
    loss_h = (-delta_15.clip(upper=0.0)).ewm(alpha=1.0 / 210.0, adjust=False).mean()
    rsi_1h = 100.0 - (100.0 / (1.0 + gain_h / np.maximum(loss_h, 1e-9)))

    delta_5 = (s_c - s_c.shift(5)).fillna(0.0)
    gain_fast = delta_5.clip(lower=0.0).ewm(alpha=1.0 / 50.0, adjust=False).mean()
    loss_fast = (-delta_5.clip(upper=0.0)).ewm(alpha=1.0 / 50.0, adjust=False).mean()
    rsi_15m_fast = 100.0 - (100.0 / (1.0 + gain_fast / np.maximum(loss_fast, 1e-9)))

    low_20m = s_l.rolling(20, min_periods=3).min().bfill()
    high_20m = s_h.rolling(20, min_periods=3).max().bfill()
    min_rsi15_20m = rsi_15m_fast.rolling(20, min_periods=3).min().bfill()
    washout_stretch_pct = (low_20m / np.maximum(ema_105m, 1e-9)) - 1.0

    shift_lag = max(4, SUSTAIN_CONFIRM_BARS + 1)
    high_6h = s_h.shift(shift_lag).rolling(DONCHIAN_HIGH_BARS, min_periods=60).max().bfill()
    high_4h = s_h.shift(shift_lag).rolling(240, min_periods=60).max().bfill()
    high_2h = s_h.shift(shift_lag).rolling(INTRADAY_BOX_BARS, min_periods=30).max().bfill()
    high_60m = s_h.shift(3).rolling(60, min_periods=20).max().bfill()

    low_6h = s_l.shift(shift_lag).rolling(DONCHIAN_HIGH_BARS, min_periods=60).min().bfill()
    low_4h = s_l.shift(shift_lag).rolling(240, min_periods=60).min().bfill()
    low_2h = s_l.shift(shift_lag).rolling(INTRADAY_BOX_BARS, min_periods=30).min().bfill()
    low_60m = s_l.shift(3).rolling(60, min_periods=20).min().bfill()

    close_min3 = s_c.rolling(SUSTAIN_CONFIRM_BARS, min_periods=1).min()
    close_min2 = s_c.rolling(2, min_periods=1).min()
    close_max3 = s_c.rolling(SUSTAIN_CONFIRM_BARS, min_periods=1).max()
    close_max2 = s_c.rolling(2, min_periods=1).max()

    h_5m = s_h.rolling(5, min_periods=1).max()
    l_5m = s_l.rolling(5, min_periods=1).min()
    clv_5m = ((s_c - l_5m) / (h_5m - l_5m + 1e-9)).fillna(0.5)

    return pd.DataFrame(
        {
            "ts_1m": ts_arr,
            "mnt_open": o,
            "mnt_high": h,
            "mnt_low": l,
            "mnt_close": c,
            "mnt_volume": v,
            "vol_ma20": np.round(vol_15m_ma.to_numpy(), 4),
            "vol_15m_sum": np.round(vol_15m_sum.to_numpy(), 4),
            "atr_14": np.round(atr_15m.to_numpy(), 6),
            "rsi_1h": np.round(rsi_1h.to_numpy(), 2),
            "rsi_15m_fast": np.round(rsi_15m_fast.to_numpy(), 2),
            "min_rsi15_20m": np.round(min_rsi15_20m.to_numpy(), 2),
            "washout_stretch_pct": np.round(washout_stretch_pct.to_numpy(), 5),
            "low_20m": np.round(low_20m.to_numpy(), 6),
            "high_20m": np.round(high_20m.to_numpy(), 6),
            "high_6h": np.round(high_6h.to_numpy(), 6),
            "high_4h": np.round(high_4h.to_numpy(), 6),
            "high_2h": np.round(high_2h.to_numpy(), 6),
            "high_60m": np.round(high_60m.to_numpy(), 6),
            "low_6h": np.round(low_6h.to_numpy(), 6),
            "low_4h": np.round(low_4h.to_numpy(), 6),
            "low_2h": np.round(low_2h.to_numpy(), 6),
            "low_60m": np.round(low_60m.to_numpy(), 6),
            "close_min3": np.round(close_min3.to_numpy(), 6),
            "close_min2": np.round(close_min2.to_numpy(), 6),
            "close_max3": np.round(close_max3.to_numpy(), 6),
            "close_max2": np.round(close_max2.to_numpy(), 6),
            "clv_5m": np.round(clv_5m.to_numpy(), 4),
            "ema_5m_raw": np.round(ema_5m.to_numpy(), 6),
            "ema_15m_raw": np.round(ema_15m.to_numpy(), 6),
            "sar_dot": np.round(sar, 6),
            "sar_dir": np.where(bull, "上行蓝点(15m多)", "下行灰点(15m空)"),
            "sar_bull": bull,
            "sar_trigger_px": np.round(trig_px, 6),
            "sar_af": np.round(af_arr, 3),
            "sar_dot_index": run_len,
            "ema_7": np.round(ema_105m.to_numpy(), 6),
            "boll_mid": np.round(boll_mid.to_numpy(), 6),
            "ema_28": np.round(ema_420m.to_numpy(), 6),
            "ma_96_1d": np.round(ema_1d.to_numpy(), 6),
            "ma_288_3d": np.round(ema_1d.to_numpy(), 6),
            "boll_up": np.round(boll_up.to_numpy(), 6),
            "boll_dn": np.round(boll_dn.to_numpy(), 6),
        }
    )


def compute_momentum_features_and_events_1m(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    c = df["mnt_close"].to_numpy(dtype=float)
    c_min3 = df["close_min3"].to_numpy(dtype=float)
    c_min2 = df["close_min2"].to_numpy(dtype=float)
    c_max3 = df["close_max3"].to_numpy(dtype=float)
    c_max2 = df["close_max2"].to_numpy(dtype=float)
    clv5 = df["clv_5m"].to_numpy(dtype=float)
    e15 = df["ema_15m_raw"].to_numpy(dtype=float)
    e105 = df["ema_7"].to_numpy(dtype=float)
    e420 = df["ema_28"].to_numpy(dtype=float)
    e1440 = df["ma_96_1d"].to_numpy(dtype=float)
    sar_dot = df["sar_dot"].to_numpy(dtype=float)
    sar_af = df["sar_af"].to_numpy(dtype=float)
    sar_idx = df["sar_dot_index"].to_numpy(dtype=int)
    atr15 = df["atr_14"].to_numpy(dtype=float)
    rsi1h = df["rsi_1h"].to_numpy(dtype=float)
    rsi15 = df["rsi_15m_fast"].to_numpy(dtype=float)
    h6 = df["high_6h"].to_numpy(dtype=float)
    h2 = df["high_2h"].to_numpy(dtype=float)
    h60 = df["high_60m"].to_numpy(dtype=float)
    l6 = df["low_6h"].to_numpy(dtype=float)
    l4 = df["low_4h"].to_numpy(dtype=float)
    l2 = df["low_2h"].to_numpy(dtype=float)
    l60 = df["low_60m"].to_numpy(dtype=float)
    v15 = df["vol_15m_sum"].to_numpy(dtype=float)
    v15_ma = df["vol_ma20"].to_numpy(dtype=float)
    bull = df["sar_bull"].to_numpy(dtype=bool)

    btc_sc = df["btc_macro_score"].to_numpy(dtype=float) if "btc_macro_score" in df.columns else np.zeros(n)
    eth_sc = df["eth_macro_score"].to_numpy(dtype=float) if "eth_macro_score" in df.columns else np.zeros(n)
    btc_r15 = df["btc_ret_15m"].to_numpy(dtype=float) if "btc_ret_15m" in df.columns else np.zeros(n)
    eth_r15 = df["eth_ret_15m"].to_numpy(dtype=float) if "eth_ret_15m" in df.columns else np.zeros(n)

    up_wave_cond = (c >= e1440) & (e420 >= e1440 * 0.998)
    wave_type_arr = np.where(up_wave_cond, "UP_WAVE", "DOWN_WAVE")
    wave_type_arr[:60] = "UP_WAVE"
    seg_change = np.zeros(n, dtype=int)
    seg_change[1:] = (wave_type_arr[1:] != wave_type_arr[:-1]).astype(int)
    wave_seg_id_arr = 1 + np.cumsum(seg_change)

    e1440_lag2h = pd.Series(e1440).shift(120).bfill().to_numpy()
    e105_lag30m = pd.Series(e105).shift(30).bfill().to_numpy()

    valid = (~np.isnan(e1440)) & (e1440 > 0) & (atr15 > 0)
    valid[:150] = False

    vol_ratio = v15 / np.maximum(v15_ma, 1e-9)
    pos_in_box = (c - l4) / np.maximum(h6 - l4, 1e-9)

    f_macro_1d_pos = np.where(valid, np.clip(((c - e1440) / np.maximum(e1440, 1e-9)) / 0.030, -1.0, 1.0), 0.0)
    f_align_4h_1d = np.where(valid, np.clip(((e420 - e1440) / np.maximum(e1440, 1e-9)) / 0.024, -1.0, 1.0), 0.0)

    dist_e105 = (c - e105) / np.maximum(e105, 1e-9)
    slope_1d_raw = (e1440 - e1440_lag2h) / np.maximum(e1440_lag2h, 1e-9)
    f_slope_1d = np.where(
        valid,
        np.clip((dist_e105 / 0.011) * 0.70 + (slope_1d_raw / 0.008) * 0.30, -1.0, 1.0),
        0.0,
    )

    # 严格锁定在 sar_idx <= 2 (翻转前 30 分钟黄金起爆期；H1/H2 验证 sar_idx==3 衰竭期不予加分)
    fast_1h_up = bull & (sar_idx <= 2) & (c_min2 > h60)
    fast_1h_dn = (~bull) & (sar_idx <= 2) & (c_max2 < l60)
    brk_bonus = np.where(
        c_min3 > h6,
        0.38,
        np.where(
            c_min2 > h2,
            0.22,
            np.where(
                fast_1h_up,
                0.18,
                np.where(c_max3 < l6, -0.38, np.where(c_max2 < l2, -0.22, np.where(fast_1h_dn, -0.18, 0.0))),
            ),
        ),
    )
    f_donchian_brk = np.where(valid, np.clip((pos_in_box - 0.50) * 1.15 + brk_bonus, -1.0, 1.0), 0.0)

    atr_pct = atr15 / np.maximum(c, 1e-9)
    dir_sign = np.where(c >= e15, 1.0, -1.0)
    atr_quality = np.clip((atr_pct - 0.0020) / 0.0028, -0.40, 0.45)
    f_vol_15m_surge = np.where(
        valid,
        np.clip(((np.minimum(vol_ratio, 3.2) - 1.0) * 0.48 + atr_quality * 0.45) * dir_sign, -1.0, 1.0),
        0.0,
    )

    f_rsi_1h_mom = np.where(
        valid,
        np.clip(((rsi1h - 50.0) / 18.0) * 0.60 + ((rsi15 - 50.0) / 20.0) * 0.40, -1.0, 1.0),
        0.0,
    )

    sar_spread = np.clip(((c - sar_dot) / np.maximum(c, 1e-9)) / 0.016, -0.60, 0.60)
    sar_fresh_mult = np.where(sar_af <= 0.072, 1.15, 0.80)
    f_trend_1h_4h = np.where(
        valid,
        np.clip(
            (((e105 - e420) / np.maximum(e420, 1e-9)) / 0.016 * 0.45
             + ((e105 - e105_lag30m) / np.maximum(e105_lag30m, 1e-9)) / 0.008 * 0.25
             + sar_spread * 0.30) * sar_fresh_mult,
            -1.0,
            1.0,
        ),
        0.0,
    )

    f_btc_eth_tailwind = np.where(
        valid,
        np.clip(
            (btc_sc * 0.50 + eth_sc * 0.50) * 0.45
            + np.clip(eth_r15 / 0.0042, -1.0, 1.0) * 0.30
            + np.clip(btc_r15 / 0.0038, -1.0, 1.0) * 0.25,
            -1.0,
            1.0,
        ),
        0.0,
    )

    ev_long_4h = valid & bull & (c_min3 > h6) & (c > e15) & (vol_ratio >= 1.12) & (clv5 >= 0.54)
    ev_long_2h = valid & bull & (c_min2 > h2) & (e15 > e105) & (e105 > e105_lag30m) & (vol_ratio >= 1.16) & (clv5 >= 0.56)
    ev_long_fast1h = valid & bull & (sar_idx <= 2) & (c_min2 > h60) & (e15 > e105) & (vol_ratio >= 1.12) & (clv5 >= 0.57)

    ev_short_4h = valid & (~bull) & (c_max3 < l6) & (c < e15) & (vol_ratio >= 1.12) & (clv5 <= 0.46)
    ev_short_2h = valid & (~bull) & (c_max2 < l2) & (e15 < e105) & (e105 < e105_lag30m) & (vol_ratio >= 1.16) & (clv5 <= 0.44)
    ev_short_fast1h = valid & (~bull) & (sar_idx <= 2) & (c_max2 < l60) & (e15 < e105) & (vol_ratio >= 1.12) & (clv5 <= 0.43)

    cross_up_arr = ev_long_4h | ev_long_2h | ev_long_fast1h
    cross_dn_arr = ev_short_4h | ev_short_2h | ev_short_fast1h
    is_crit_arr = cross_up_arr | cross_dn_arr

    crit_reason_arr = np.full(n, "-", dtype=object)
    for idx in np.flatnonzero(is_crit_arr):
        rs = []
        if ev_long_4h[idx]:
            rs.append("A:15mSAR+4h顺势突破做多")
        elif ev_long_2h[idx]:
            rs.append("B:15mSAR+2h顺势突破做多")
        elif ev_long_fast1h[idx]:
            rs.append("F1:15mSAR首翻+1h快启做多")
        if ev_short_4h[idx]:
            rs.append("S1:15mSAR+4h顺势破位做空")
        elif ev_short_2h[idx]:
            rs.append("S2:15mSAR+2h顺势破位做空")
        elif ev_short_fast1h[idx]:
            rs.append("FS1:15mSAR首翻+1h快启做空")
        crit_reason_arr[idx] = "+".join(rs) if rs else "多空结构临界点"

    out = df.copy()
    out["wave_segment_type"] = wave_type_arr
    out["wave_segment_id"] = wave_seg_id_arr
    out["is_critical_point"] = is_crit_arr
    out["critical_reason"] = crit_reason_arr
    out["ema7_cross_up"] = cross_up_arr
    out["ema7_cross_dn"] = cross_dn_arr
    out["e60_slope_up"] = e105 > e105_lag30m
    out["e60_slope_dn"] = e105 < e105_lag30m

    cols_data = [
        f_macro_1d_pos,
        f_align_4h_1d,
        f_slope_1d,
        f_donchian_brk,
        f_vol_15m_surge,
        f_rsi_1h_mom,
        f_trend_1h_4h,
        f_btc_eth_tailwind,
    ]
    for fname, arr in zip(FACTOR_NAMES, cols_data):
        out[fname] = np.round(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), 4)
    return out


def build_full_feature_df(raw_1m_df: pd.DataFrame) -> pd.DataFrame:
    mnt_raw = raw_1m_df[raw_1m_df["symbol"] == TARGET_SYMBOL]
    if len(mnt_raw) == 0:
        raise RuntimeError(f"未找到 {TARGET_SYMBOL} 的 1m K 线数据。")

    merged = build_mnt_1m_indicators(mnt_raw)

    btc_sub = raw_1m_df[raw_1m_df["symbol"] == "BTC/USDT"]
    merged = (
        pd.merge(merged, compute_macro_regime_1m(btc_sub, "btc"), on="ts_1m", how="left")
        if len(btc_sub) > 0
        else merged.assign(btc_regime="震荡", btc_macro_score=0.0, btc_ret_15m=0.0)
    )

    eth_sub = raw_1m_df[raw_1m_df["symbol"] == "ETH/USDT"]
    if len(eth_sub) == 0 and SECONDARY_MACRO_SYMBOL != "ETH/USDT":
        eth_sub = raw_1m_df[raw_1m_df["symbol"] == SECONDARY_MACRO_SYMBOL]
    merged = (
        pd.merge(merged, compute_macro_regime_1m(eth_sub, "eth"), on="ts_1m", how="left")
        if len(eth_sub) > 0
        else merged.assign(eth_regime="震荡", eth_macro_score=0.0, eth_ret_15m=0.0)
    )

    merged["btc_regime"] = merged["btc_regime"].fillna("震荡")
    merged["eth_regime"] = merged["eth_regime"].fillna("震荡")
    merged["btc_macro_score"] = merged["btc_macro_score"].fillna(0.0)
    merged["eth_macro_score"] = merged["eth_macro_score"].fillna(0.0)
    merged["btc_ret_15m"] = merged["btc_ret_15m"].fillna(0.0)
    merged["eth_ret_15m"] = merged["eth_ret_15m"].fillna(0.0)

    return compute_momentum_features_and_events_1m(merged)
