"""
收益归因统计与审计报表导出模块 (reporting.py)：
负责整理逐笔买卖点 CSV、成对波段 MFE/MAE 审计 CSV、365天日度/月度双账本汇总与终端报告打印。
"""

import pandas as pd

from .config import (
    DAILY_BASE_QUOTA_U,
    DAILY_LOOKBACK_DAYS,
    FACTOR_NAMES,
    INITIAL_CAPITAL_U,
    atomic_write_csv,
)


def build_trade_points_export_df(sim_df: pd.DataFrame) -> pd.DataFrame:
    mask = (sim_df["cand_signal"] != "HOLD") | (sim_df["is_actual_exec"] == True)
    sub = sim_df.loc[mask].copy()
    priority_cols = [
        "candle_start_beijing",
        "ts_1m",
        "wave_id",
        "is_actual_exec",
        "trade_engine",
        "trade_tier",
        "trade_action",
        "cand_signal",
        "exit_tag",
        "exec_price",
        "trade_u",
        "trade_qty",
        "trade_fee_u",
        "wave_pnl_u",
        "wave_ret_pct",
        "mfe_pct",
        "mae_pct",
        "is_losing_wave",
        "signal_confidence",
        "buy_confidence",
        "sell_confidence",
        "next_bar_up_prob_pct",
        "next_bar_pred_dir",
        "critical_reason",
        "btc_regime",
        "eth_regime",
        "wave_segment_type",
        "rsi_1h",
        "rsi_15m_fast",
        "washout_stretch_pct",
        "clv_5m",
        "vol_15m_sum",
        "vol_ma20",
        "mnt_open",
        "mnt_high",
        "mnt_low",
        "mnt_close",
        "high_2h",
        "high_6h",
        "ema_7",
        "ema_28",
        "ma_96_1d",
        *FACTOR_NAMES,
        "pos_ratio_pct",
        "avg_cost_price",
        "cash_u",
        "total_equity_u",
        "cum_pnl_u",
        "script_pnl_u",
        "coin_price_pnl_u",
        "trade_reason",
        "buy_conf_detail",
        "sell_conf_detail",
    ]
    ordered = [c for c in priority_cols if c in sub.columns]
    remaining = [c for c in sub.columns if c not in ordered]
    return sub[ordered + remaining].reset_index(drop=True)


def compute_daily_pnl_rows(sim_df: pd.DataFrame, lookback_days: int = DAILY_LOOKBACK_DAYS) -> list[dict]:
    tmp = sim_df.copy()
    tmp["_day"] = tmp["candle_start_beijing"].str.slice(0, 10)
    grp = tmp.groupby("_day", sort=True).agg(
        bar_count=("mnt_close", "count"),
        end_equity_u=("total_equity_u", "last"),
        end_close=("mnt_close", "last"),
        tot_cum_u=("cum_pnl_u", "last"),
        coin_cum_u=("coin_price_pnl_u", "last"),
        script_cum_u=("script_pnl_u", "last"),
        gross_cum_u=("gross_hold_pnl_u", "last"),
        fees_cum_u=("fees_paid_u", "last"),
    ).reset_index()

    if len(grp) == 0:
        return []

    prev_eq = grp["end_equity_u"].shift(1).fillna(float(INITIAL_CAPITAL_U))
    prev_coin = grp["coin_cum_u"].shift(1).fillna(0.0)
    prev_gross = grp["gross_cum_u"].shift(1).fillna(0.0)
    prev_fees = grp["fees_cum_u"].shift(1).fillna(0.0)

    grp["day_total_pnl_u"] = (grp["end_equity_u"] - prev_eq).round(2)
    grp["day_coin_pnl_u"] = (grp["coin_cum_u"] - prev_coin).round(2)
    grp["day_script_pnl_u"] = (grp["day_total_pnl_u"] - grp["day_coin_pnl_u"]).round(2)
    grp["day_gross_hold_u"] = (grp["gross_cum_u"] - prev_gross).round(2)
    grp["day_fees_u"] = (grp["fees_cum_u"] - prev_fees).round(2)

    if lookback_days > 0 and len(grp) > lookback_days:
        grp = grp.tail(lookback_days).reset_index(drop=True)

    rows = []
    for _, r in grp.iterrows():
        rows.append(
            {
                "date": str(r["_day"]),
                "bars": int(r["bar_count"]),
                "day_total_pnl_u": float(r["day_total_pnl_u"]),
                "day_script_pnl_u": float(r["day_script_pnl_u"]),
                "day_coin_pnl_u": float(r["day_coin_pnl_u"]),
                "day_gross_hold_u": float(r["day_gross_hold_u"]),
                "day_fees_u": float(r["day_fees_u"]),
                "end_equity_u": round(float(r["end_equity_u"]), 2),
                "end_close": round(float(r["end_close"]), 6),
                "cum_total_pnl_u": round(float(r["tot_cum_u"]), 2),
                "cum_script_pnl_u": round(float(r["script_cum_u"]), 2),
                "cum_coin_pnl_u": round(float(r["coin_cum_u"]), 2),
            }
        )
    return rows


def compute_monthly_pnl_rows(sim_df: pd.DataFrame) -> list[dict]:
    tmp = sim_df.copy()
    tmp["_month"] = tmp["candle_start_beijing"].str.slice(0, 7)
    month_ends = tmp.groupby("_month").agg(
        end_equity_u=("total_equity_u", "last"),
        coin_cum_u=("coin_price_pnl_u", "last"),
        gross_cum_u=("gross_hold_pnl_u", "last"),
        fees_cum_u=("fees_paid_u", "last"),
    )
    prev_ends = month_ends["end_equity_u"].shift(1).fillna(float(INITIAL_CAPITAL_U))
    prev_coin = month_ends["coin_cum_u"].shift(1).fillna(0.0)
    prev_gross = month_ends["gross_cum_u"].shift(1).fillna(0.0)
    prev_fees = month_ends["fees_cum_u"].shift(1).fillna(0.0)

    month_pnls = month_ends["end_equity_u"] - prev_ends
    month_coin = month_ends["coin_cum_u"] - prev_coin
    month_script = month_pnls - month_coin
    month_gross = month_ends["gross_cum_u"] - prev_gross
    month_fees = month_ends["fees_cum_u"] - prev_fees

    rows = []
    for m_str, pnl_val in month_pnls.items():
        end_eq = float(month_ends.loc[m_str, "end_equity_u"])
        ret_on_base = float(pnl_val) / DAILY_BASE_QUOTA_U * 100.0
        rows.append(
            {
                "month": m_str,
                "pnl_u": round(float(pnl_val), 2),
                "script_pnl_u": round(float(month_script[m_str]), 2),
                "coin_pnl_u": round(float(month_coin[m_str]), 2),
                "gross_hold_u": round(float(month_gross[m_str]), 2),
                "fees_u": round(float(month_fees[m_str]), 2),
                "ret_pct": round(ret_on_base, 2),
                "end_equity_u": round(end_eq, 2),
            }
        )
    return rows


def print_factor_weights_and_wave_report(
    sim_df: pd.DataFrame,
    factor_weights: dict[str, float],
    out_trades_csv_path: str | None = None,
    out_paired_csv_path: str | None = None,
) -> None:
    print("\n【1m Walk-Forward v5 动量因子权重（当前生效模型）】:", flush=True)
    for k, v in factor_weights.items():
        print(f"  - {k:18s}: {v:+.4f}", flush=True)

    print(
        f"\n【全天候三引擎总战绩】: 开仓 {sim_df.attrs.get('actual_buy_count', 0)} 笔 / 平仓 {sim_df.attrs.get('actual_sell_count', 0)} 笔 | "
        f"单笔胜率 {sim_df.attrs.get('actual_win_rate', 0.0):.1f}% ({sim_df.attrs.get('actual_win_count', 0)}胜/{sim_df.attrs.get('actual_loss_count', 0)}负) | "
        f"均盈 {sim_df.attrs.get('avg_win_u', 0.0):+.2f} U / 均亏 {sim_df.attrs.get('avg_loss_u', 0.0):+.2f} U | "
        f"持仓毛利 {sim_df.attrs.get('total_gross_hold_u', 0.0):+.2f} U / 累计手续费 -{sim_df.attrs.get('total_fees_paid_u', 0.0):.2f} U",
        flush=True,
    )
    eng_st = sim_df.attrs.get("engine_stats", {})
    for eng_name, st in eng_st.items():
        n_tr = st["n"]
        wr = (st["wins"] / max(1, n_tr)) * 100.0
        print(f"  * {eng_name:18s}: {n_tr:4d} 笔 | 胜率 {wr:5.1f}% | 净盈亏 {st['pnl']:+9.2f} U", flush=True)

    if out_trades_csv_path:
        print(f"  - [买卖点逐笔明细 CSV] {out_trades_csv_path}", flush=True)
    if out_paired_csv_path:
        print(f"  - [成对买卖单 MFE/MAE 审计 CSV] {out_paired_csv_path}", flush=True)


def print_365d_and_monthly_pnl(sim_df: pd.DataFrame, daily_rows: list[dict], out_daily_csv_path: str) -> None:
    m_rows = compute_monthly_pnl_rows(sim_df)
    print("\n【近一年各月 1m 模拟净盈利明细（总净利 = 脚本择时收益 + 币价涨跌收益 | 附持仓毛利与手续费）】:", flush=True)
    for r in m_rows:
        print(
            f"  {r['month']}: 总净利 {r['pnl_u']:+9.2f} U ({r['ret_pct']:+6.2f}%) = 脚本收益 {r['script_pnl_u']:+9.2f} U + 币价涨跌 {r['coin_pnl_u']:+9.2f} U | "
            f"[毛利 {r['gross_hold_u']:+8.2f} / 费 -{r['fees_u']:6.2f}] | 权益: {r['end_equity_u']:9.2f} U",
            flush=True,
        )

    if daily_rows:
        ddf = pd.DataFrame(daily_rows)
        atomic_write_csv(ddf, out_daily_csv_path, encoding="utf-8-sig")
        pos_days = int((ddf["day_total_pnl_u"] > 0).sum())
        neg_days = int((ddf["day_total_pnl_u"] < 0).sum())
        flat_days = len(ddf) - pos_days - neg_days
        active_day_wr = (pos_days / max(1, pos_days + neg_days)) * 100.0
        beat_coin_days = int((ddf["day_script_pnl_u"] > 0).sum())

        sum_tot = float(ddf["day_total_pnl_u"].sum())
        sum_scr = float(ddf["day_script_pnl_u"].sum())
        sum_coin = float(ddf["day_coin_pnl_u"].sum())
        sum_gross = float(ddf["day_gross_hold_u"].sum())
        sum_fees = float(ddf["day_fees_u"].sum())
        d0, d1 = daily_rows[0]["date"], daily_rows[-1]["date"]

        print(f"\n【近 365 天每日 1m 收益总结（{d0} ~ {d1}，共 {len(ddf)} 天）】:", flush=True)
        print(
            f"  - 天数统计: 账户盈利 {pos_days} 天 / 亏损 {neg_days} 天 (交易日胜率 {active_day_wr:.1f}%) / 空仓休整 {flat_days} 天 | 脚本跑赢币价 {beat_coin_days} 天",
            flush=True,
        )
        print(
            f"  - 收益拆分: 365天总净利 {sum_tot:+.2f} U = 脚本择时收益 {sum_scr:+.2f} U + 币价自然涨跌 {sum_coin:+.2f} U",
            flush=True,
        )
        print(
            f"  - 交易内账: 365天总净利 {sum_tot:+.2f} U = 捕获波段毛利 {sum_gross:+.2f} U - 实付手续费 {sum_fees:.2f} U",
            flush=True,
        )
        print("  - 最近 15 天每日明细预览:", flush=True)
        for r in daily_rows[-15:]:
            print(
                f"    {r['date']}: 日总利 {r['day_total_pnl_u']:+8.2f} U = 脚本 {r['day_script_pnl_u']:+8.2f} U + 币价 {r['day_coin_pnl_u']:+8.2f} U | "
                f"权益 {r['end_equity_u']:9.2f} U",
                flush=True,
            )
        print(f"  - [365天每日收益CSV已保存] {out_daily_csv_path}", flush=True)
