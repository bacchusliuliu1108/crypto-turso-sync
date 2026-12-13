"""
主控调度入口 (mnt_1m_signals_csv.py)：
串联 [存量K线模块 -> 增量补齐模块 -> 特征模块 -> 模型训练/读取模块 -> 策略执行模块 -> 可视化模块]。

常用命令：
- 默认运行（本地秒读 + 仅补齐最新缺失分钟 + 优先复用已存盘模型 + 实时看板）:
    python3 mnt_1m_signals_csv.py
- 纯离线快速回测（不联网，跑完即退出）:
    python3 mnt_1m_signals_csv.py --no-sync --once
- 强制重新训练 Walk-Forward 模型并刷新模型文件:
    python3 mnt_1m_signals_csv.py --retrain --once
- 仅执行 K 线存量加载与增量补齐（不跑策略）:
    python3 mnt_1m_signals_csv.py --sync-only
"""

import os
import sys
import time
import numpy as np
import pandas as pd

from mnt_quant.config import (
    BEIJING_TZ,
    DAILY_LOOKBACK_DAYS,
    OHLCV_1M_CSV_FILE,
    OUTPUT_DIR,
    OUT_CSV_FILE,
    OUT_DAILY_CSV_FILE,
    OUT_HTML_FILE,
    OUT_LIVE_JS_FILE,
    OUT_MODEL_JSON_FILE,
    OUT_PAIRED_TRADES_CSV_FILE,
    OUT_TRADES_ONLY_CSV_FILE,
    POLL_INTERVAL_SEC,
    PROXY_URL,
    USE_PROXY,
    WATCH_MODE,
    atomic_write_csv,
    get_dynamic_365d_boundaries,
)
from mnt_quant.features import build_full_feature_df
from mnt_quant.kline_incremental import KlineIncrementalSyncer
from mnt_quant.kline_storage import KlineStorageManager
from mnt_quant.model_loader import load_or_train_and_score
from mnt_quant.reporting import (
    build_trade_points_export_df,
    compute_daily_pnl_rows,
    compute_monthly_pnl_rows,
    print_365d_and_monthly_pnl,
    print_factor_weights_and_wave_report,
)
from mnt_quant.strategy_engine import simulate_1m_waves_and_trades
from mnt_quant.visualizer import publish_visualization, start_background_http_server


def run_pipeline(
    raw_1m_df: pd.DataFrame,
    out_start_utc: pd.Timestamp,
    paths: dict[str, str],
    source_label: str,
    force_retrain: bool = False,
    force_rewrite_chunks: bool = False,
) -> pd.DataFrame:
    # 1. 多周期指标与8维特征工程
    feature_df = build_full_feature_df(raw_1m_df)

    # 2. 读取本地模型推理（若首次运行、跨7天周期或指定 --retrain 则自动训练并落盘）
    scored, factor_weights = load_or_train_and_score(
        feature_df,
        model_path=paths["model_json"],
        force_retrain=force_retrain,
    )

    utc_series = pd.to_datetime(scored["ts_1m"], unit="ms", utc=True)
    bj_series = utc_series.dt.tz_convert(BEIJING_TZ)
    scored["candle_start_utc"] = utc_series
    scored["candle_start_beijing"] = bj_series.dt.strftime("%Y-%m-%d %H:%M:%S")
    scored["candle_period_beijing"] = bj_series.dt.strftime("%Y-%m-%d %H:%M")

    out_df = scored[scored["candle_start_utc"] >= out_start_utc].copy()
    if len(out_df) == 0:
        out_df = scored.copy()
    out_df = out_df.sort_values("ts_1m").reset_index(drop=True)
    out_df["candle_start_utc"] = out_df["candle_start_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")

    # 3. 全天候三引擎策略回测与买卖点 CSV 导出
    sim_df, paired_trades_df = simulate_1m_waves_and_trades(out_df)
    atomic_write_csv(sim_df, paths["predictions_csv"], encoding="utf-8-sig")
    atomic_write_csv(build_trade_points_export_df(sim_df), paths["trades_csv"], encoding="utf-8-sig")
    atomic_write_csv(paired_trades_df, paths["paired_csv"], encoding="utf-8-sig")

    daily_rows = compute_daily_pnl_rows(sim_df, DAILY_LOOKBACK_DAYS)
    if daily_rows:
        atomic_write_csv(pd.DataFrame(daily_rows), paths["daily_csv"], encoding="utf-8-sig")
    monthly_rows = compute_monthly_pnl_rows(sim_df)

    # 4. 更新可视化看板数据与懒加载分块
    publish_visualization(
        sim_df=sim_df,
        daily_rows=daily_rows,
        monthly_rows=monthly_rows,
        factor_weights=factor_weights,
        out_html_path=paths["html"],
        out_js_path=paths["live_js"],
        source_label=source_label,
        force_rewrite_chunks=force_rewrite_chunks,
    )

    sim_df.attrs["factor_weights"] = factor_weights
    sim_df.attrs["daily_rows"] = daily_rows
    return sim_df


def parse_cli(argv: list[str]) -> dict:
    opts = {
        "watch": WATCH_MODE,
        "interval": POLL_INTERVAL_SEC,
        "kline_csv": OHLCV_1M_CSV_FILE,
        "no_sync": False,
        "retrain": False,
        "sync_only": False,
        "backfill": False,
    }
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--once":
            opts["watch"] = False
        elif a == "--watch":
            opts["watch"] = True
        elif a == "--no-sync":
            opts["no_sync"] = True
        elif a == "--retrain":
            opts["retrain"] = True
        elif a == "--sync-only":
            opts["sync_only"] = True
        elif a == "--backfill":
            opts["backfill"] = True
        elif a == "--interval" and i + 1 < len(argv):
            opts["interval"] = max(2, int(argv[i + 1]))
            i += 1
        elif a == "--kline-csv" and i + 1 < len(argv):
            opts["kline_csv"] = argv[i + 1].strip()
            i += 1
        i += 1
    return opts


def main():
    opts = parse_cli(sys.argv[1:])
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    paths = {
        "predictions_csv": os.path.join(OUTPUT_DIR, OUT_CSV_FILE),
        "daily_csv": os.path.join(OUTPUT_DIR, OUT_DAILY_CSV_FILE),
        "trades_csv": os.path.join(OUTPUT_DIR, OUT_TRADES_ONLY_CSV_FILE),
        "paired_csv": os.path.join(OUTPUT_DIR, OUT_PAIRED_TRADES_CSV_FILE),
        "model_json": os.path.join(OUTPUT_DIR, OUT_MODEL_JSON_FILE),
        "html": os.path.join(OUTPUT_DIR, OUT_HTML_FILE),
        "live_js": os.path.join(OUTPUT_DIR, OUT_LIVE_JS_FILE),
    }
    source_label = os.path.basename(opts["kline_csv"])

    storage = KlineStorageManager(opts["kline_csv"])
    inc_syncer = KlineIncrementalSyncer(storage)

    local_max_ts = storage.get_local_max_ts()
    train_start_utc, out_start_utc = get_dynamic_365d_boundaries(local_max_ts if opts["no_sync"] else None)
    req_start_ms = int(train_start_utc.timestamp() * 1000)
    out_start_bj = out_start_utc.tz_convert(BEIJING_TZ)

    t0 = time.time()
    mode_tip = (
        "离线直读存量CSV (--no-sync)"
        if opts["no_sync"]
        else (f"增量追平 (代理 {PROXY_URL} / 自动回退直连)" if USE_PROXY else "增量追平 (直连)")
    )
    print(
        f"[初始化 MNT 1m 模块化量化系统 v5.2] CSV: {os.path.abspath(opts['kline_csv'])} | "
        f"365天起点(北京): {out_start_bj:%Y-%m-%d %H:%M} | 模式: {mode_tip}",
        flush=True,
    )

    _, raw_1m_df = inc_syncer.sync_and_get_latest(
        req_start_ms,
        force_return=True,
        no_sync=opts["no_sync"],
        backfill_early_gap=opts["backfill"],
    )
    if opts["sync_only"]:
        print("[--sync-only 完成] K 线存量加载与最新增量补齐已结束。", flush=True)
        return

    sim_df = run_pipeline(
        raw_1m_df=raw_1m_df,
        out_start_utc=out_start_utc,
        paths=paths,
        source_label=source_label,
        force_retrain=opts["retrain"],
        force_rewrite_chunks=True,
    )

    lr = sim_df.iloc[-1]
    eq = sim_df["total_equity_u"].to_numpy(dtype=float)
    mdd_pct = ((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)).min() * 100.0

    print(
        f"\n[完成 1m 全流程 {time.time() - t0:.1f}s] 最新分钟(北京): {lr['candle_period_beijing']} | "
        f"全年总K线: {len(sim_df)} 根 | 实盘单笔胜率: {sim_df.attrs.get('actual_win_rate', 0.0):.1f}% | 最大回撤: {mdd_pct:.2f}% | "
        f"365天总净利: {lr['cum_pnl_u']:+.2f} U (脚本收益 {lr['script_pnl_u']:+.2f} U + 币价涨跌 {lr['coin_price_pnl_u']:+.2f} U)",
        flush=True,
    )
    print_factor_weights_and_wave_report(
        sim_df,
        sim_df.attrs.get("factor_weights", {}),
        paths["trades_csv"],
        paths["paired_csv"],
    )
    print_365d_and_monthly_pnl(sim_df, sim_df.attrs.get("daily_rows", []), paths["daily_csv"])

    if not opts["watch"] or opts["no_sync"]:
        if opts["no_sync"] and opts["watch"]:
            live_url = start_background_http_server(paths["html"])
            if live_url:
                print(f"\n- 🌐 离线回测看板已就绪 (按 Ctrl+C 退出): {live_url}", flush=True)
                try:
                    while True:
                        time.sleep(3600)
                except KeyboardInterrupt:
                    print("\n已退出。", flush=True)
        return

    live_url = start_background_http_server(paths["html"])
    if live_url:
        print(f"\n- 🌐 1m 实时热更新看板 (首屏30天·按←左箭头动态加载全年): {live_url}", flush=True)
    print(f"[1m 持续监听] 每 {opts['interval']}s 仅增量补齐最新分钟并复用本地模型推理 (Ctrl+C 退出)...", flush=True)

    while True:
        try:
            time.sleep(opts["interval"])
            train_start_utc, out_start_utc = get_dynamic_365d_boundaries()
            req_start_ms = int(train_start_utc.timestamp() * 1000)
            changed, raw_1m_df = inc_syncer.sync_and_get_latest(
                req_start_ms,
                force_return=False,
                no_sync=False,
                backfill_early_gap=False,
            )
            if not changed:
                continue
            t_up = time.time()
            sim_df = run_pipeline(
                raw_1m_df=raw_1m_df,
                out_start_utc=out_start_utc,
                paths=paths,
                source_label=source_label,
                force_retrain=False,
                force_rewrite_chunks=False,
            )
            lr = sim_df.iloc[-1]
            now_bj = pd.Timestamp.now(tz=BEIJING_TZ)
            print(
                f"\n[{now_bj:%H:%M:%S} 1m 实时增量实测 ({time.time() - t_up:.2f}s)] "
                f"{lr['candle_period_beijing']} | 预测:{lr['next_bar_pred_dir']}(置信{lr['next_bar_confidence']}) | "
                f"买分:{lr['buy_confidence']} 卖分:{lr['sell_confidence']} | "
                f"总净利:{lr['cum_pnl_u']:+.2f}U (脚本:{lr['script_pnl_u']:+.2f}U + 币价:{lr['coin_price_pnl_u']:+.2f}U)",
                flush=True,
            )
        except KeyboardInterrupt:
            print("\n已安全退出。", flush=True)
            break
        except Exception as e:
            print(f"[1m 轮询异常，{opts['interval']}s 后重试] {e}", flush=True)


if __name__ == "__main__":
    main()
