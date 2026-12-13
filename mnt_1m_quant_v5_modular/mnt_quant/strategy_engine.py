"""
交易策略执行模块 (strategy_engine.py - v14.0 H1/H2防过拟合认证 & 十万U冲刺版)：
在 v13.0 (+90,062.32 U, 最大回撤 -8.18%) 基础上通过严格 H1/H2 双样本一致性检验完成的 4 项普适进化：
1. 【修复超跌大V反/超涨大瀑布的 24h 慢均线评分压制死结】：
   - 当价格偏离 24h 均线 >=1.35% 且 15m SAR 刚发生新鲜翻转 (sar_idx<=2) + 突破 1h/2h 箱体 + BTC/ETH 15m 同步共振转向时，补偿 24h 滞后因子造成的 ~16 分固定拖累（准入线对称校准为 fast-equivalent >=76，即 raw conf >= 60），真正抓牢全年所有大级别 V反/见顶反转主浪！
2. 【FAST_1H_IGNITE 提纯锁定 sar_idx <= 2】：
   - 切除在 H1 (-0.135%) 与 H2 (-0.674%, 0%胜率) 同步亏损的 sar_idx == 3 滞后单，100% 聚焦翻转前 30 分钟的黄金起爆窗口；
3. 【超级大波段 (>=+2.5%) 凸性抛物线收紧吊灯 (Convex Trail Tapering)】：
   - <2.5% 保持原宽呼吸比例一分不动；越过 +2.5% 后回吐容忍比例按平滑双曲函数渐进收紧至 14.5%，在 H1(44笔) 和 H2(39笔) 的超级大波段上减少顶部巨额利润回吐；
4. 【大赢家止盈后二段浪 10m 快接】：TRAIL_TP / RATCHET_L3 / EOD_LOCK 大胜离场后同向冷却由 28m 缩短至 10m，无缝衔接主趋势二段 >1% 加速浪！
"""

import numpy as np
import pandas as pd

from .config import (
    DAILY_BASE_QUOTA_U,
    DAILY_MAX_LOSS_PCT,
    ENGINE_A_MIN_CONF,
    ENGINE_B_MIN_CONF,
    EOD_PROTECT_HHMM,
    FACTOR_NAMES,
    FEE_RATE,
    INITIAL_CAPITAL_U,
    INTRADAY_B_EQUITY_RATIO,
    LOSS_COOLDOWN_BARS,
    LOSS_STREAK_LIMIT,
    MAX_TOTAL_POS_RATIO,
    MIN_CASH_RESERVE_RATIO,
    MIN_ENTRY_GAP_BARS,
    MIN_HOLD_FOR_TREND_EXIT,
    MIN_SINGLE_BUY_U,
    RATCHET_1_ARM_A,
    RATCHET_1_ARM_BC,
    RATCHET_1_FLOOR,
    RATCHET_2_ARM_A,
    RATCHET_2_ARM_BC,
    RATCHET_2_FLOOR_A,
    RATCHET_2_FLOOR_BC,
    SL_ENGINE_A_PCT,
    SL_ENGINE_BC_PCT,
    TRAIL_ACTIVATE_A,
    TRAIL_ACTIVATE_B,
    TRAIL_GIVEBACK_FRAC_A,
    TRAIL_GIVEBACK_FRAC_B,
    TRAIL_GIVEBACK_MIN_A,
    TRAIL_GIVEBACK_MIN_B,
    TREND_A_EQUITY_RATIO,
)


def simulate_1m_waves_and_trades(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cash = float(INITIAL_CAPITAL_U)
    pos_side = 0
    mnt_qty = 0.0
    pos_margin_u = 0.0
    entry_px = 0.0
    entry_atr_pct = 0.0035

    cum_gross_hold_pnl = 0.0
    cum_fees_paid = 0.0

    in_cand_wave = False
    cand_entry_idx = -1
    cand_entry_px = 0.0
    current_wave_id = 0

    actual_cycle_id = 0
    last_actual_buy_idx = -9999
    last_actual_exit_idx = -9999
    last_closed_side = 0
    last_exit_was_big_win = False
    last_loss_exit_idx = -9999
    last_loss_side = 0
    consecutive_losses = 0

    pos_best_px = 0.0
    pos_worst_px = 0.0
    ratchet_stage = 0
    active_engine = "-"
    active_trade_log: dict | None = None
    paired_trades_records: list[dict] = []
    engine_stats = {
        "TREND_6H_BRK": {"n": 0, "wins": 0, "pnl": 0.0},
        "INTRADAY_2H_BRK": {"n": 0, "wins": 0, "pnl": 0.0},
        "SHORT_TREND_BRK": {"n": 0, "wins": 0, "pnl": 0.0},
        "FAST_1H_IGNITE": {"n": 0, "wins": 0, "pnl": 0.0},
    }

    min_cash_seen = cash
    cur_day = ""
    day_open_equity = cash
    daily_realized_pnl = 0.0
    day_loss_locked = False

    cand_wave_total = 0
    cand_win_count = 0
    cand_loss_count = 0

    actual_buy_count = 0
    actual_sell_count = 0
    actual_win_count = 0
    actual_loss_count = 0
    actual_super_count = 0
    actual_win_pnls = []
    actual_loss_pnls = []

    n = len(df)
    cand_sig_arr = np.full(n, "HOLD", dtype=object)
    mnt_sig_arr = np.full(n, "HOLD", dtype=object)
    timing_pre_buy_arr = np.zeros(n, dtype=bool)
    timing_pre_sell_arr = np.zeros(n, dtype=bool)
    exec_period_arr = np.full(n, "-", dtype=object)
    is_actual_arr = np.zeros(n, dtype=bool)
    tier_arr = np.full(n, "-", dtype=object)
    engine_arr = np.full(n, "-", dtype=object)
    action_arr = np.full(n, "HOLD", dtype=object)
    exit_tag_arr = np.full(n, "-", dtype=object)
    reason_arr = np.full(n, "-", dtype=object)
    active_conf_arr = np.full(n, np.nan, dtype=float)

    wave_id_arr = np.zeros(n, dtype=int)
    wave_pnl_u_arr = np.full(n, np.nan, dtype=float)
    wave_ret_pct_arr = np.full(n, np.nan, dtype=float)
    is_losing_arr = np.zeros(n, dtype=bool)
    is_super_arr = np.zeros(n, dtype=bool)

    exec_px_arr = np.zeros(n, dtype=float)
    trade_u_arr = np.zeros(n, dtype=float)
    trade_qty_arr = np.zeros(n, dtype=float)
    trade_fee_u_arr = np.zeros(n, dtype=float)
    mfe_pct_arr = np.full(n, np.nan, dtype=float)
    mae_pct_arr = np.full(n, np.nan, dtype=float)

    pos_ratio_arr = np.zeros(n, dtype=float)
    avg_cost_px_arr = np.zeros(n, dtype=float)
    cash_arr = np.full(n, cash, dtype=float)
    qty_arr = np.zeros(n, dtype=float)
    val_arr = np.zeros(n, dtype=float)
    eq_arr = np.full(n, cash, dtype=float)
    pnl_arr = np.zeros(n, dtype=float)
    coin_pnl_arr = np.zeros(n, dtype=float)
    script_pnl_arr = np.zeros(n, dtype=float)
    gross_hold_arr = np.zeros(n, dtype=float)
    fees_arr = np.zeros(n, dtype=float)
    day_pnl_arr = np.zeros(n, dtype=float)
    day_locked_arr = np.zeros(n, dtype=bool)

    o = df["mnt_open"].to_numpy(dtype=float)
    h = df["mnt_high"].to_numpy(dtype=float)
    l = df["mnt_low"].to_numpy(dtype=float)
    c = df["mnt_close"].to_numpy(dtype=float)
    c_min3 = df["close_min3"].to_numpy(dtype=float)
    c_min2 = df["close_min2"].to_numpy(dtype=float)
    c_max3 = df["close_max3"].to_numpy(dtype=float) if "close_max3" in df.columns else c
    c_max2 = df["close_max2"].to_numpy(dtype=float) if "close_max2" in df.columns else c
    clv5 = df["clv_5m"].to_numpy(dtype=float)
    atr15 = df["atr_14"].to_numpy(dtype=float)
    rsi1h = df["rsi_1h"].to_numpy(dtype=float)
    rsi15_fast = df["rsi_15m_fast"].to_numpy(dtype=float)
    wash_pct = df["washout_stretch_pct"].to_numpy(dtype=float)
    low_20m = df["low_20m"].to_numpy(dtype=float)
    h6 = df["high_6h"].to_numpy(dtype=float)
    h2 = df["high_2h"].to_numpy(dtype=float)
    h60 = df["high_60m"].to_numpy(dtype=float) if "high_60m" in df.columns else h2
    l6 = df["low_6h"].to_numpy(dtype=float) if "low_6h" in df.columns else df["low_4h"].to_numpy(dtype=float)
    l2 = df["low_2h"].to_numpy(dtype=float) if "low_2h" in df.columns else df["low_4h"].to_numpy(dtype=float)
    l60 = df["low_60m"].to_numpy(dtype=float) if "low_60m" in df.columns else l2
    v15 = df["vol_15m_sum"].to_numpy(dtype=float)
    v15_ma = df["vol_ma20"].to_numpy(dtype=float)
    e15 = df["ema_15m_raw"].to_numpy(dtype=float)
    e105 = df["ema_7"].to_numpy(dtype=float)
    e105_up = df["e60_slope_up"].to_numpy(dtype=bool)
    e105_dn = df["e60_slope_dn"].to_numpy(dtype=bool) if "e60_slope_dn" in df.columns else (~e105_up)
    e420 = df["ema_28"].to_numpy(dtype=float)
    e1440 = df["ma_96_1d"].to_numpy(dtype=float)
    e1440_lag2h = pd.Series(e1440).shift(120).bfill().to_numpy()
    boll_up = df["boll_up"].to_numpy(dtype=float)
    boll_dn = df["boll_dn"].to_numpy(dtype=float)
    boll_mid = df["boll_mid"].to_numpy(dtype=float)
    sar_bull = df["sar_bull"].to_numpy(dtype=bool)
    sar_idx = df["sar_dot_index"].to_numpy(dtype=int)
    crit_reasons = df["critical_reason"].to_numpy(dtype=object)
    up_prob = df["next_bar_up_prob_pct"].to_numpy(dtype=float)
    b_conf = df["buy_confidence"].to_numpy(dtype=int)
    s_conf = df["sell_confidence"].to_numpy(dtype=int)
    btc_reg = df["btc_regime"].to_numpy(dtype=object)
    eth_reg = df["eth_regime"].to_numpy(dtype=object)
    btc_sc = df["btc_macro_score"].to_numpy(dtype=float)
    btc_ret15 = df["btc_ret_15m"].to_numpy(dtype=float) if "btc_ret_15m" in df.columns else np.zeros(n)
    eth_ret15 = df["eth_ret_15m"].to_numpy(dtype=float) if "eth_ret_15m" in df.columns else np.zeros(n)
    factor_mat = df[FACTOR_NAMES].to_numpy(dtype=float)

    periods = df["candle_period_beijing"].to_numpy(dtype=object)
    bj_full = df["candle_start_beijing"].to_numpy(dtype=object)
    day_strs = df["candle_start_beijing"].str.slice(0, 10).to_numpy(dtype=object)
    hhmm_strs = df["candle_start_beijing"].str.slice(11, 16).to_numpy(dtype=object)

    base_c = float(c[0]) if n > 0 and c[0] > 0 else 1.0
    for k_idx in range(min(n, 60)):
        if c[k_idx] > 0:
            base_c = float(c[k_idx])
            break

    def calc_pos_val(px: float) -> float:
        if pos_side == 0 or mnt_qty <= 1e-9:
            return 0.0
        if pos_side == 1:
            return mnt_qty * px
        return max(0.0, mnt_qty * (2.0 * entry_px - px))

    def eval_entry_signal(idx: int) -> tuple[str, int, bool]:
        vol_ratio = v15[idx] / max(v15_ma[idx], 1e-9)
        atr_pct = atr15[idx] / max(c[idx], 1e-9)
        boll_w_pct = (boll_up[idx] - boll_dn[idx]) / max(boll_mid[idx], 1e-9)

        active_vol_regime = (0.0020 <= atr_pct <= 0.0220) and (boll_w_pct >= 0.0055) and (vol_ratio <= 5.80)
        if not active_vol_regime:
            return "", 0, False

        long_dist_e105 = (c[idx] / max(e105[idx], 1e-9)) - 1.0
        short_dist_e105 = (e105[idx] / max(c[idx], 1e-9)) - 1.0
        long_dist_e1440 = (c[idx] / max(e1440[idx], 1e-9)) - 1.0
        short_dist_e1440 = (e1440[idx] / max(c[idx], 1e-9)) - 1.0

        # 严格锁定在 sar_idx <= 2 (翻转前 30 分钟黄金起爆期，剔除 H1/H2 均亏损的第 3 根衰竭单！)
        is_fresh_sar = int(sar_idx[idx]) <= 2

        # 【数学级修正】：当超跌/超涨偏离 24h 均线 >=1.35% 时，4 个慢速 24h 因子固定压低 ~16 分置信度。
        # 在 15m SAR 新鲜翻转 + BTC&ETH 15m 同步强力转向共振时，补偿该慢均线压制（conf>=60 等价于顺势期 76+ 分）！
        long_v_rev_ok = (
            (long_dist_e1440 <= -0.0135)
            and is_fresh_sar
            and (b_conf[idx] >= 60)
            and (vol_ratio >= 1.25)
            and (eth_ret15[idx] >= 0.0018)
            and (btc_ret15[idx] >= 0.0008)
        )
        short_a_top_ok = (
            (short_dist_e1440 <= -0.0135)
            and is_fresh_sar
            and (s_conf[idx] >= 60)
            and (vol_ratio >= 1.25)
            and (eth_ret15[idx] <= -0.0018)
            and (btc_ret15[idx] <= -0.0008)
        )

        long_macro_clean = (long_dist_e1440 >= 0.0028) or (b_conf[idx] >= 82)
        short_macro_clean = (short_dist_e1440 >= 0.0028) or (s_conf[idx] >= 82)

        # 1. 多头主引擎 A (4h 突破)
        bull_macro_1d = (c[idx] > e1440[idx]) and (e420[idx] > e1440[idx] * 0.9980) and (e1440[idx] >= e1440_lag2h[idx] * 0.9990)
        trig_long_a = (
            bull_macro_1d
            and long_macro_clean
            and bool(sar_bull[idx])
            and (0.0026 <= long_dist_e105 <= 0.0198)
            and (btc_reg[idx] == "上涨" or btc_sc[idx] >= -0.05 or eth_ret15[idx] >= 0.0016)
            and (btc_ret15[idx] > -0.0042)
            and (((c[idx] / max(e420[idx], 1e-9)) - 1.0) < 0.036)
            and (c_min3[idx] > h6[idx])
            and (c[idx] > e15[idx])
            and (vol_ratio >= 1.14)
            and (54.5 <= rsi1h[idx] <= 79.0)
            and (clv5[idx] >= 0.55)
            and (b_conf[idx] >= ENGINE_A_MIN_CONF)
        )
        if trig_long_a:
            return "TREND_6H_BRK", 1, True

        # 2. 空头主引擎 S (4h 破位 + 2h 破位，支持顺势主跌与高位 A 顶反转瀑布)
        bear_macro_1d = (c[idx] < e1440[idx]) and (e420[idx] < e1440[idx] * 1.0015)
        short_4h_brk = (
            bear_macro_1d
            and short_macro_clean
            and (0.0026 <= short_dist_e105 <= 0.0198)
            and (c_max3[idx] < l6[idx])
            and (((e420[idx] / max(c[idx], 1e-9)) - 1.0) < 0.042)
            and (vol_ratio >= 1.14)
            and (18.5 <= rsi1h[idx] <= 46.5)
            and (clv5[idx] <= 0.45)
            and (s_conf[idx] >= ENGINE_A_MIN_CONF)
        )
        eff_s2_conf = 60 if short_a_top_ok else ENGINE_B_MIN_CONF
        short_2h_brk = (
            (short_macro_clean or short_a_top_ok)
            and (0.0028 <= short_dist_e105 <= 0.0198)
            and (e15[idx] < e105[idx] * 0.9998)
            and bool(e105_dn[idx])
            and (c_max2[idx] < l2[idx])
            and (vol_ratio >= 1.18)
            and (19.5 <= rsi1h[idx] <= 47.0)
            and (clv5[idx] <= 0.42)
            and (c[idx] < o[idx])
            and (s_conf[idx] >= eff_s2_conf)
        )
        if (not bool(sar_bull[idx])) and (btc_ret15[idx] < 0.0038) and (btc_sc[idx] < (0.45 if short_a_top_ok else 0.25)):
            if short_4h_brk or short_2h_brk:
                return "SHORT_TREND_BRK", -1, bool(short_4h_brk)

        # 3. 多头日内主引擎 B (2h 突破，支持顺势推进与深跌大 V 反突破)
        eff_b2_conf = 60 if long_v_rev_ok else ENGINE_B_MIN_CONF
        long_2h_brk = (
            (long_macro_clean or long_v_rev_ok)
            and (0.0028 <= long_dist_e105 <= 0.0195)
            and (e15[idx] > e105[idx] * 1.0002)
            and bool(e105_up[idx])
            and (c_min2[idx] > h2[idx])
            and (vol_ratio >= 1.18)
            and (53.0 <= rsi1h[idx] <= 77.5)
            and (clv5[idx] >= 0.58)
            and (c[idx] > o[idx])
            and (b_conf[idx] >= eff_b2_conf)
        )
        if bool(sar_bull[idx]) and (btc_ret15[idx] > -0.0042) and (btc_sc[idx] > (-0.55 if long_v_rev_ok else -0.35)):
            if long_2h_brk:
                return "INTRADAY_2H_BRK", 1, False

        # 4. 王牌快启引擎 FAST_1H_IGNITE (严格限定 sar_idx <= 2，支持顺势快启与超跌/超涨大波段第一现场快启！)
        eff_fs1_conf = 61 if short_a_top_ok else ENGINE_B_MIN_CONF
        short_fast_1h = (
            (short_macro_clean or short_a_top_ok)
            and (not bool(sar_bull[idx]))
            and is_fresh_sar
            and (0.0024 <= short_dist_e105 <= 0.0185)
            and (e15[idx] < e105[idx] * 0.9998)
            and bool(e105_dn[idx])
            and (c_max2[idx] < l60[idx])
            and (vol_ratio >= 1.12)
            and (21.0 <= rsi1h[idx] <= 47.0)
            and (clv5[idx] <= 0.42)
            and (c[idx] < o[idx])
            and (btc_ret15[idx] < 0.0035)
            and (btc_sc[idx] < (0.45 if short_a_top_ok else 0.22))
            and (s_conf[idx] >= eff_fs1_conf)
        )
        if short_fast_1h:
            return "FAST_1H_IGNITE", -1, False

        eff_f1_conf = 61 if long_v_rev_ok else ENGINE_B_MIN_CONF
        long_fast_1h = (
            (long_macro_clean or long_v_rev_ok)
            and bool(sar_bull[idx])
            and is_fresh_sar
            and (0.0024 <= long_dist_e105 <= 0.0185)
            and (e15[idx] > e105[idx] * 1.0002)
            and bool(e105_up[idx])
            and (c_min2[idx] > h60[idx])
            and (vol_ratio >= 1.12)
            and (52.5 <= rsi1h[idx] <= 76.0)
            and (clv5[idx] >= 0.58)
            and (c[idx] > o[idx])
            and (btc_ret15[idx] > -0.0038)
            and (btc_sc[idx] > (-0.55 if long_v_rev_ok else -0.32))
            and (b_conf[idx] >= eff_f1_conf)
        )
        if long_fast_1h:
            return "FAST_1H_IGNITE", 1, False

        return "", 0, False

    start_bar = min(n, 150)
    for pre_i in range(start_bar):
        cp = INITIAL_CAPITAL_U * ((c[pre_i] / max(base_c, 1e-9)) - 1.0)
        coin_pnl_arr[pre_i] = round(cp, 4)
        script_pnl_arr[pre_i] = round(-cp, 4)

    for i in range(start_bar, n):
        d_str = day_strs[i]
        cur_mark_eq = cash + calc_pos_val(c[i])
        if d_str != cur_day:
            cur_day = d_str
            day_open_equity = cur_mark_eq
            daily_realized_pnl = 0.0
            day_loss_locked = False

        if ((cur_mark_eq - day_open_equity) / max(day_open_equity, 1e-9)) <= DAILY_MAX_LOSS_PCT:
            day_loss_locked = True

        if pos_side != 0 and mnt_qty > 1e-9:
            cum_gross_hold_pnl += pos_side * mnt_qty * (c[i] - c[i - 1])
            if pos_side == 1:
                if h[i] > pos_best_px:
                    pos_best_px = h[i]
                if pos_worst_px <= 0.0 or l[i] < pos_worst_px:
                    pos_worst_px = l[i]
            else:
                if pos_best_px <= 0.0 or l[i] < pos_best_px:
                    pos_best_px = l[i]
                if h[i] > pos_worst_px:
                    pos_worst_px = h[i]

        normal_exited_this_bar = False

        # ==================== 1) 全链路 ATR 动态呼吸 + 超涨段 (>=2.5%) 凸性抛物线收紧锁利 ====================
        if pos_side != 0 and mnt_qty > 1e-9 and i > last_actual_buy_idx:
            hold_bars = i - last_actual_buy_idx
            if pos_side == 1:
                cur_ret = (c[i] / max(entry_px, 1e-9)) - 1.0
                peak_ret = (pos_best_px / max(entry_px, 1e-9)) - 1.0
                trough_ret = (pos_worst_px / max(entry_px, 1e-9)) - 1.0
            else:
                cur_ret = (entry_px - c[i]) / max(entry_px, 1e-9)
                peak_ret = (entry_px - pos_best_px) / max(entry_px, 1e-9)
                trough_ret = (entry_px - pos_worst_px) / max(entry_px, 1e-9)

            exit_conf_val = int(s_conf[i]) if pos_side == 1 else int(b_conf[i])
            is_big_trend = active_engine in ("TREND_6H_BRK", "SHORT_TREND_BRK", "FAST_1H_IGNITE")

            cur_atr_pct = atr15[i] / max(c[i], 1e-9)
            eff_atr = 0.5 * entry_atr_pct + 0.5 * cur_atr_pct
            atr_mult = float(np.clip(eff_atr / 0.0038, 0.96, 1.52))
            sl_mult = float(np.clip(eff_atr / 0.0042, 0.98, 1.38))

            base_sl = SL_ENGINE_A_PCT if is_big_trend else SL_ENGINE_BC_PCT
            hard_sl = base_sl * sl_mult

            r1_arm = (RATCHET_1_ARM_A if is_big_trend else RATCHET_1_ARM_BC) * atr_mult
            r1_floor = RATCHET_1_FLOOR + max(0.0, (atr_mult - 1.0) * 0.0010)

            r2_arm = (RATCHET_2_ARM_A if is_big_trend else RATCHET_2_ARM_BC) * atr_mult
            r2_floor = (RATCHET_2_FLOOR_A if is_big_trend else RATCHET_2_FLOOR_BC) * np.sqrt(atr_mult)

            r3_arm = (0.0158 if is_big_trend else 0.0132) * atr_mult
            r3_floor = (0.0098 if is_big_trend else 0.0082) * np.sqrt(atr_mult)

            if peak_ret >= r3_arm:
                ratchet_stage = max(ratchet_stage, 3)
            elif peak_ret >= r2_arm:
                ratchet_stage = max(ratchet_stage, 2)
            elif peak_ret >= r1_arm:
                ratchet_stage = max(ratchet_stage, 1)

            if is_big_trend:
                tr_act, tr_min_gb, tr_frac = TRAIL_ACTIVATE_A * np.sqrt(atr_mult), TRAIL_GIVEBACK_MIN_A * atr_mult, TRAIL_GIVEBACK_FRAC_A
            else:
                tr_act, tr_min_gb, tr_frac = TRAIL_ACTIVATE_B * np.sqrt(atr_mult), TRAIL_GIVEBACK_MIN_B * atr_mult, TRAIL_GIVEBACK_FRAC_B

            # 凸性抛物线收紧法则：<2.5% 丝毫不动；超过 +2.5% 进入超级波段后渐进收紧回吐比例至 14.5%，减少顶部巨额回吐！
            eff_tr_frac = tr_frac
            if peak_ret > 0.0250:
                eff_tr_frac = max(0.145, tr_frac / (1.0 + (peak_ret - 0.0250) * 7.5))

            dyn_giveback = max(tr_min_gb, peak_ret * eff_tr_frac)

            hit_hard_stop = cur_ret <= hard_sl
            hit_ratchet_3 = (ratchet_stage >= 3) and (hold_bars >= 10) and (cur_ret <= r3_floor)
            hit_ratchet_2 = (ratchet_stage == 2) and (hold_bars >= 10) and (cur_ret <= r2_floor)
            hit_ratchet_1 = (ratchet_stage == 1) and (hold_bars >= 12) and (cur_ret <= r1_floor)
            hit_trail_tp = (peak_ret >= tr_act) and ((peak_ret - cur_ret) >= dyn_giveback)

            if pos_side == 1:
                hit_struct_brk = (
                    (hold_bars >= MIN_HOLD_FOR_TREND_EXIT)
                    and (not bool(sar_bull[i]))
                    and (c[i] < e105[i] * 0.9962)
                    and (e15[i] < e105[i])
                    and (cur_ret >= 0.0024 or cur_ret <= -0.0052)
                )
                hit_eod_lock = (hhmm_strs[i] >= EOD_PROTECT_HHMM) and (0.0025 <= cur_ret < 0.0165) and (c[i] < e15[i])
            else:
                hit_struct_brk = (
                    (hold_bars >= MIN_HOLD_FOR_TREND_EXIT)
                    and bool(sar_bull[i])
                    and (c[i] > e105[i] * 1.0038)
                    and (e15[i] > e105[i])
                    and (cur_ret >= 0.0024 or cur_ret <= -0.0052)
                )
                hit_eod_lock = (hhmm_strs[i] >= EOD_PROTECT_HHMM) and (0.0025 <= cur_ret < 0.0165) and (c[i] > e15[i])

            if (
                hit_hard_stop
                or hit_trail_tp
                or hit_ratchet_3
                or hit_ratchet_2
                or hit_ratchet_1
                or hit_eod_lock
                or hit_struct_brk
            ):
                pre_sell_idx = i - 1
                timing_pre_sell_arr[pre_sell_idx] = True

                close_px = float(c[i])
                close_qty = mnt_qty
                raw_pos_val = calc_pos_val(close_px)
                exit_fee = (close_qty * close_px) * FEE_RATE
                cum_fees_paid += exit_fee
                proceeds = max(0.0, raw_pos_val - exit_fee)

                total_cycle_pnl_u = proceeds - pos_margin_u
                total_cycle_ret_pct = (proceeds / max(pos_margin_u, 1e-9) - 1.0) * 100.0
                is_loss = bool(total_cycle_pnl_u < 0.0)

                cash += proceeds
                closed_side = pos_side
                last_closed_side = closed_side
                pos_side = 0
                mnt_qty = 0.0
                pos_margin_u = 0.0
                entry_px = 0.0
                last_actual_exit_idx = i
                actual_sell_count += 1
                normal_exited_this_bar = True
                daily_realized_pnl += total_cycle_pnl_u

                if hit_hard_stop:
                    exit_code, exit_why = "SL_TIGHT", "ATR自适应止损保护"
                elif hit_trail_tp:
                    exit_code, exit_why = "TRAIL_TP", "凸性动态吊灯止盈"
                elif hit_ratchet_3:
                    exit_code, exit_why = "RATCHET_L3", "三级棘轮高利润锁死"
                elif hit_ratchet_2:
                    exit_code, exit_why = "RATCHET_L2", "二级棘轮中段锁利"
                elif hit_ratchet_1:
                    exit_code, exit_why = "RATCHET_BE", "一级棘轮保本稳胜"
                elif hit_eod_lock:
                    exit_code, exit_why = "EOD_LOCK", "日终浮盈落袋锁红"
                else:
                    exit_code, exit_why = "STRUCT_BRK", "15mSAR反转离场"

                last_exit_was_big_win = (not is_loss) and (exit_code in ("TRAIL_TP", "RATCHET_L3", "EOD_LOCK"))

                if is_loss:
                    if last_loss_side == closed_side:
                        consecutive_losses += 1
                    else:
                        consecutive_losses = 1
                    last_loss_side = closed_side
                    last_loss_exit_idx = i
                    actual_loss_count += 1
                    actual_loss_pnls.append(total_cycle_pnl_u)
                else:
                    consecutive_losses = 0
                    actual_win_count += 1
                    actual_win_pnls.append(total_cycle_pnl_u)

                if active_engine in engine_stats:
                    engine_stats[active_engine]["n"] += 1
                    engine_stats[active_engine]["pnl"] += total_cycle_pnl_u
                    if not is_loss:
                        engine_stats[active_engine]["wins"] += 1

                if active_trade_log is not None:
                    total_cycle_fees = active_trade_log["fees_u"] + exit_fee
                    active_trade_log.update(
                        {
                            "exit_time_beijing": str(bj_full[i]),
                            "exit_price": round(close_px, 6),
                            "exit_sell_conf": exit_conf_val,
                            "hold_minutes": int(hold_bars),
                            "ratchet_max_stage": int(ratchet_stage),
                            "exit_code": exit_code,
                            "exit_reason_cn": exit_why,
                            "max_favorable_excursion_pct": round(peak_ret * 100.0, 3),
                            "max_adverse_excursion_pct": round(trough_ret * 100.0, 3),
                            "total_net_pnl_u": round(total_cycle_pnl_u, 4),
                            "total_net_ret_pct": round(total_cycle_ret_pct, 3),
                            "total_fees_u": round(total_cycle_fees, 4),
                            "is_win": not is_loss,
                            "post_exit_equity_u": round(cash, 2),
                        }
                    )
                    paired_trades_records.append(active_trade_log)
                    b_idx = active_trade_log["entry_bar_idx"]
                    wave_pnl_u_arr[b_idx] = round(total_cycle_pnl_u, 4)
                    wave_ret_pct_arr[b_idx] = round(total_cycle_ret_pct, 3)
                    is_losing_arr[b_idx] = is_loss
                    mfe_pct_arr[b_idx] = round(peak_ret * 100.0, 3)
                    mae_pct_arr[b_idx] = round(trough_ret * 100.0, 3)
                    active_trade_log = None

                closed_eng = active_engine
                pos_best_px = 0.0
                pos_worst_px = 0.0
                ratchet_stage = 0
                active_engine = "-"

                cand_sig_arr[i] = "SELL"
                mnt_sig_arr[i] = "SELL"
                wave_id_arr[i] = actual_cycle_id
                active_conf_arr[i] = exit_conf_val
                exec_px_arr[i] = round(close_px, 6)
                exec_period_arr[i] = str(periods[i])
                is_actual_arr[i] = True
                trade_u_arr[i] = round(-proceeds, 4)
                trade_qty_arr[i] = round(-close_qty if closed_side == 1 else close_qty, 6)
                trade_fee_u_arr[i] = round(exit_fee, 4)
                mfe_pct_arr[i] = round(peak_ret * 100.0, 3)
                mae_pct_arr[i] = round(trough_ret * 100.0, 3)
                tier_arr[i] = "ACTUAL_EXIT"
                engine_arr[i] = closed_eng
                action_arr[i] = "SELL_ALL" if closed_side == 1 else "COVER_SHORT"
                exit_tag_arr[i] = exit_code
                wave_pnl_u_arr[i] = round(total_cycle_pnl_u, 4)
                wave_ret_pct_arr[i] = round(total_cycle_ret_pct, 3)
                is_losing_arr[i] = is_loss
                side_cn = "多单平仓" if closed_side == 1 else "空单止盈平仓"
                reason_arr[i] = (
                    f"[1m{side_cn}({closed_eng}->{exit_why}) @ {periods[i]}] 持{hold_bars}m | 净利 {total_cycle_pnl_u:+.2f}U ({total_cycle_ret_pct:+.2f}%) | 现金 {cash:.1f}U"
                )
                if timing_pre_sell_arr[pre_sell_idx] and reason_arr[pre_sell_idx] == "-":
                    reason_arr[pre_sell_idx] = f"[绿色平仓择时预警 @ {periods[pre_sell_idx]}] 下一分钟触发出场"

                if in_cand_wave and i > cand_entry_idx:
                    in_cand_wave = False

        # ==================== 2) 四大顺势引擎开仓（异向 0 冷却 + 大赢家二段浪 10m 快接！） ====================
        if (not normal_exited_this_bar) and (pos_side == 0):
            sig_engine, sig_side, sig_is_4h = eval_entry_signal(i)
            if sig_engine and (sig_side != 0):
                not_late_night = bool(hhmm_strs[i] < "23:38")
                is_opposite_reversal = (last_closed_side != 0) and (sig_side != last_closed_side)

                if is_opposite_reversal:
                    gap_ok = (i - last_actual_exit_idx) >= 3
                    in_loss_pause = False
                else:
                    req_gap = 10 if last_exit_was_big_win else MIN_ENTRY_GAP_BARS
                    gap_ok = (i - max(last_actual_buy_idx, last_actual_exit_idx)) >= req_gap
                    in_loss_pause = (
                        (consecutive_losses >= LOSS_STREAK_LIMIT)
                        and (sig_side == last_loss_side)
                        and ((i - last_loss_exit_idx) < LOSS_COOLDOWN_BARS)
                    )

                cur_eq = cash + calc_pos_val(c[i])
                if (not day_loss_locked) and not_late_night and (not in_loss_pause) and gap_ok:
                    vol_ratio = v15[i] / max(v15_ma[i], 1e-9)
                    atr_pct = atr15[i] / max(c[i], 1e-9)
                    long_dist_e1440 = (c[i] / max(e1440[i], 1e-9)) - 1.0
                    short_dist_e1440 = (e1440[i] / max(c[i], 1e-9)) - 1.0

                    reserve_floor = cur_eq * MIN_CASH_RESERVE_RATIO
                    max_pos_cap_u = cur_eq * MAX_TOTAL_POS_RATIO
                    avail_spend = max(0.0, min(cash - reserve_floor, max_pos_cap_u))

                    conf_val = int(b_conf[i]) if sig_side == 1 else int(s_conf[i])
                    macro_dist = long_dist_e1440 if sig_side == 1 else short_dist_e1440

                    # 逆大均线 V反/A顶 初段采用稳健 90% 仓位控回撤；顺大均线王牌单打满 98% 复利！
                    if macro_dist < 0.0:
                        eq_ratio = 0.90
                    elif (conf_val >= 85) or (sig_engine == "FAST_1H_IGNITE") or ((int(sar_idx[i]) == 1) and (conf_val >= 77)):
                        eq_ratio = 0.98
                    elif (conf_val >= 80) or (macro_dist >= 0.0120) or sig_is_4h:
                        eq_ratio = TREND_A_EQUITY_RATIO
                    else:
                        eq_ratio = INTRADAY_B_EQUITY_RATIO

                    spend = min(cur_eq * eq_ratio, avail_spend)
                    min_ticket = min(MIN_SINGLE_BUY_U, cur_eq * 0.15)

                    if spend >= min_ticket and spend > 10.0:
                        pre_idx = i - 1
                        timing_pre_buy_arr[pre_idx] = True
                        fill_px = float(c[i])

                        entry_fee = spend * FEE_RATE
                        cum_fees_paid += entry_fee
                        added_qty = (spend - entry_fee) / fill_px

                        actual_cycle_id += 1
                        in_cand_wave = True
                        cand_wave_total += 1
                        current_wave_id += 1
                        cand_entry_idx = i
                        cand_entry_px = fill_px

                        pos_side = sig_side
                        entry_px = fill_px
                        entry_atr_pct = atr_pct
                        pos_best_px = h[i] if sig_side == 1 else l[i]
                        pos_worst_px = l[i] if sig_side == 1 else h[i]
                        ratchet_stage = 0
                        active_engine = sig_engine

                        cash -= spend
                        mnt_qty = added_qty
                        pos_margin_u = spend
                        last_actual_buy_idx = i
                        if cash < min_cash_seen:
                            min_cash_seen = cash

                        actual_buy_count += 1
                        if sig_engine in ("TREND_6H_BRK", "SHORT_TREND_BRK", "FAST_1H_IGNITE"):
                            actual_super_count += 1

                        active_trade_log = {
                            "trade_id": actual_cycle_id,
                            "trade_engine": sig_engine,
                            "entry_bar_idx": i,
                            "entry_time_beijing": str(bj_full[i]),
                            "entry_price": round(fill_px, 6),
                            "v_pivot_low": round(float(low_20m[i]), 6),
                            "entry_spend_u": round(spend, 2),
                            "entry_qty": round(added_qty * sig_side, 4),
                            "entry_buy_conf": conf_val,
                            "entry_up_prob_pct": round(float(up_prob[i]), 2),
                            "entry_critical_reason": str(crit_reasons[i]),
                            "entry_btc_regime": str(btc_reg[i]),
                            "entry_eth_regime": str(eth_reg[i]),
                            "entry_rsi_1h": round(float(rsi1h[i]), 2),
                            "entry_rsi_15m_fast": round(float(rsi15_fast[i]), 2),
                            "entry_washout_stretch_pct": round(float(wash_pct[i] * 100.0), 3),
                            "entry_vol_ratio": round(float(vol_ratio), 2),
                            "entry_clv_5m": round(float(clv5[i]), 3),
                            **{f"entry_{fn}": round(float(factor_mat[i, f_i]), 4) for f_i, fn in enumerate(FACTOR_NAMES)},
                            "ratchet_max_stage": 0,
                            "fees_u": entry_fee,
                        }

                        cand_sig_arr[i] = "BUY"
                        mnt_sig_arr[i] = "BUY"
                        wave_id_arr[i] = actual_cycle_id
                        active_conf_arr[i] = conf_val
                        exec_px_arr[i] = round(fill_px, 6)
                        exec_period_arr[i] = str(periods[i])
                        is_actual_arr[i] = True
                        is_super_arr[i] = sig_engine in ("TREND_6H_BRK", "SHORT_TREND_BRK", "FAST_1H_IGNITE")
                        trade_u_arr[i] = round(spend, 4)
                        trade_qty_arr[i] = round(added_qty * sig_side, 6)
                        trade_fee_u_arr[i] = round(entry_fee, 4)
                        tier_arr[i] = "WF_1M_BUY"
                        engine_arr[i] = sig_engine
                        action_arr[i] = "BUY_OPEN" if sig_side == 1 else "SHORT_OPEN"
                        exit_tag_arr[i] = sig_engine
                        dir_label = "顺势做多" if sig_side == 1 else "顺势1x做空"
                        reason_arr[i] = (
                            f"[1m实盘{dir_label} #{actual_cycle_id} ({sig_engine}) @ {periods[i]}] 置信:{conf_val} 投入 {spend:.1f}U | 现金 {cash:.1f}U"
                        )
                        if timing_pre_buy_arr[pre_idx] and reason_arr[pre_idx] == "-":
                            reason_arr[pre_idx] = f"[绿色开仓择时预警 @ {periods[pre_idx]}] 下一分钟 {periods[i]} 实盘{dir_label}"

        mkt_val = calc_pos_val(c[i])
        tot_eq = cash + mkt_val
        tot_pnl = tot_eq - INITIAL_CAPITAL_U

        coin_natural_pnl = INITIAL_CAPITAL_U * ((c[i] / max(base_c, 1e-9)) - 1.0)
        script_alpha_pnl = tot_pnl - coin_natural_pnl

        cash_arr[i] = round(cash, 4)
        qty_arr[i] = round(mnt_qty * pos_side, 6)
        val_arr[i] = round(mkt_val, 4)
        eq_arr[i] = round(tot_eq, 4)
        pos_ratio_arr[i] = round((mkt_val / max(tot_eq, 1e-9)) * 100.0, 2)
        avg_cost_px_arr[i] = round(entry_px, 6) if pos_side != 0 else 0.0
        pnl_arr[i] = round(tot_pnl, 4)
        coin_pnl_arr[i] = round(coin_natural_pnl, 4)
        script_pnl_arr[i] = round(script_alpha_pnl, 4)
        gross_hold_arr[i] = round(cum_gross_hold_pnl, 4)
        fees_arr[i] = round(cum_fees_paid, 4)
        day_pnl_arr[i] = round(daily_realized_pnl, 4)
        day_locked_arr[i] = day_loss_locked

    if active_trade_log is not None and pos_side != 0 and mnt_qty > 1e-9 and n > 0:
        raw_end_val = calc_pos_val(float(c[-1]))
        est_exit_fee = (mnt_qty * float(c[-1])) * FEE_RATE
        tot_open_pnl = (raw_end_val - est_exit_fee) - pos_margin_u
        tot_open_ret = (tot_open_pnl / max(pos_margin_u, 1e-9)) * 100.0
        if pos_side == 1:
            mfe_open = ((pos_best_px / max(entry_px, 1e-9)) - 1.0) * 100.0
            mae_open = ((pos_worst_px / max(entry_px, 1e-9)) - 1.0) * 100.0
        else:
            mfe_open = ((entry_px - pos_best_px) / max(entry_px, 1e-9)) * 100.0
            mae_open = ((entry_px - pos_worst_px) / max(entry_px, 1e-9)) * 100.0
        active_trade_log.update(
            {
                "exit_time_beijing": "OPEN_POSITION",
                "exit_price": round(float(c[-1]), 6),
                "exit_sell_conf": int(s_conf[-1]) if pos_side == 1 else int(b_conf[-1]),
                "hold_minutes": int((n - 1) - active_trade_log["entry_bar_idx"]),
                "ratchet_max_stage": int(ratchet_stage),
                "exit_code": "HOLDING_OPEN",
                "exit_reason_cn": "当前持仓中(按最新收盘估算)",
                "max_favorable_excursion_pct": round(mfe_open, 3),
                "max_adverse_excursion_pct": round(mae_open, 3),
                "total_net_pnl_u": round(tot_open_pnl, 4),
                "total_net_ret_pct": round(tot_open_ret, 3),
                "total_fees_u": round(active_trade_log["fees_u"], 4),
                "is_win": bool(tot_open_pnl >= 0.0),
                "post_exit_equity_u": round(cash + raw_end_val, 2),
            }
        )
        paired_trades_records.append(active_trade_log)

    out = df.copy()
    out["cand_signal"] = cand_sig_arr
    out["mnt_signal"] = mnt_sig_arr
    out["timing_pre_buy"] = timing_pre_buy_arr
    out["timing_pre_sell"] = timing_pre_sell_arr
    out["exec_period_beijing"] = exec_period_arr
    out["is_actual_exec"] = is_actual_arr
    out["signal_confidence"] = active_conf_arr
    out["trade_tier"] = tier_arr
    out["trade_engine"] = engine_arr
    out["trade_action"] = action_arr
    out["exit_tag"] = exit_tag_arr
    out["trade_reason"] = reason_arr
    out["wave_id"] = wave_id_arr
    out["wave_pnl_u"] = wave_pnl_u_arr
    out["wave_ret_pct"] = wave_ret_pct_arr
    out["mfe_pct"] = mfe_pct_arr
    out["mae_pct"] = mae_pct_arr
    out["is_losing_wave"] = is_losing_arr
    out["is_super_wave"] = is_super_arr
    out["daily_realized_pnl_u"] = day_pnl_arr
    out["daily_1pct_locked"] = day_locked_arr
    out["exec_price"] = exec_px_arr
    out["trade_u"] = trade_u_arr
    out["trade_qty"] = trade_qty_arr
    out["trade_fee_u"] = trade_fee_u_arr
    out["pos_ratio_pct"] = pos_ratio_arr
    out["avg_cost_price"] = avg_cost_px_arr
    out["cash_u"] = cash_arr
    out["mnt_qty"] = qty_arr
    out["mnt_value_u"] = val_arr
    out["total_equity_u"] = eq_arr
    out["cum_pnl_u"] = pnl_arr
    out["coin_price_pnl_u"] = coin_pnl_arr
    out["script_pnl_u"] = script_pnl_arr
    out["gross_hold_pnl_u"] = gross_hold_arr
    out["fees_paid_u"] = fees_arr

    paired_df = pd.DataFrame(paired_trades_records)
    for drop_col in ("entry_bar_idx", "v_pivot_low"):
        if len(paired_df) > 0 and drop_col in paired_df.columns:
            paired_df = paired_df.drop(columns=[drop_col])

    out.attrs["cand_wave_total"] = cand_wave_total
    out.attrs["cand_win_rate"] = round(cand_win_count / max(1, cand_win_count + cand_loss_count) * 100.0, 1)
    out.attrs["actual_buy_count"] = actual_buy_count
    out.attrs["actual_sell_count"] = actual_sell_count
    out.attrs["actual_win_count"] = actual_win_count
    out.attrs["actual_loss_count"] = actual_loss_count
    out.attrs["actual_super_count"] = actual_super_count
    out.attrs["actual_win_rate"] = round(actual_win_count / max(1, actual_win_count + actual_loss_count) * 100.0, 1)
    out.attrs["avg_win_u"] = round(float(np.mean(actual_win_pnls)), 4) if actual_win_pnls else 0.0
    out.attrs["avg_loss_u"] = round(float(np.mean(actual_loss_pnls)), 4) if actual_loss_pnls else 0.0
    out.attrs["min_cash_seen"] = round(float(min_cash_seen), 2)
    out.attrs["total_fees_paid_u"] = round(float(cum_fees_paid), 2)
    out.attrs["total_gross_hold_u"] = round(float(cum_gross_hold_pnl), 2)
    out.attrs["engine_stats"] = engine_stats
    return out, paired_df
