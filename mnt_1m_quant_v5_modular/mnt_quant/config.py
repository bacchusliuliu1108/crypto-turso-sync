import json
import os
import re
import tempfile
import pandas as pd


def clean_url_str(val: str) -> str:
    """自动清理复制粘贴时可能混入的 Markdown 链接格式 [url](url)。"""
    s = str(val or "").strip()
    m = re.match(r"^\[.*?\]\((https?://[^\s)]+)\)$", s)
    if m:
        return m.group(1).strip()
    return s


# ==================== 路径与网络配置 ====================
OHLCV_1M_CSV_FILE = os.getenv(
    "OHLCV_1M_CSV_FILE",
    "/Users/user/project/crypto-turso-sync/output_2026/ohlcv_1m_local.csv",
).strip()

OUTPUT_DIR = os.getenv(
    "OUTPUT_DIR",
    "/Users/user/project/crypto-turso-sync/output_2026",
).strip()

OUT_CSV_FILE = "mnt_1m_sar_predictions.csv"
OUT_DAILY_CSV_FILE = "daily_1m_pnl_summary.csv"
OUT_TRADES_ONLY_CSV_FILE = "mnt_1m_trade_points_only.csv"
OUT_PAIRED_TRADES_CSV_FILE = "mnt_1m_paired_trades_audit.csv"
OUT_MODEL_JSON_FILE = "mnt_1m_wf_model.json"
OUT_HTML_FILE = "mnt_1m_sar_interactive.html"
OUT_LIVE_JS_FILE = "mnt_1m_sar_live_data.js"
OUT_CHUNKS_SUBDIR = "mnt_1m_history_chunks"

TARGET_SYMBOL = "MNT/USDT"
SECONDARY_MACRO_SYMBOL = os.getenv("SECONDARY_MACRO_SYMBOL", "ETH/USDT").strip().upper()
CONTEXT_SYMBOLS_RAW = os.getenv(
    "CONTEXT_SYMBOLS", f"MNT/USDT,BTC/USDT,{SECONDARY_MACRO_SYMBOL}"
)
CONTEXT_SYMBOLS = [s.strip().upper() for s in CONTEXT_SYMBOLS_RAW.split(",") if s.strip()]
TIMEFRAME = "1m"
TF_MS = 60 * 1000
BEIJING_TZ = "Asia/Shanghai"

USE_PROXY = os.getenv("USE_PROXY", "true").lower() in ("1", "true", "yes")
PROXY_URL = clean_url_str(os.getenv("PROXY_URL", "http://127.0.0.1:7892"))

API_MAX_RETRIES = int(os.getenv("API_MAX_RETRIES", "3"))
HTTP_TIMEOUT_SEC = int(os.getenv("HTTP_TIMEOUT_SEC", "8"))
CHECKPOINT_SAVE_BARS = 20000

# ==================== 运行与可视化服务配置 ====================
WATCH_MODE = os.getenv("WATCH_MODE", "true").lower() in ("1", "true", "yes")
POLL_INTERVAL_SEC = int(os.getenv("POLL_INTERVAL_SEC", "15"))
FRONTEND_POLL_MS = int(os.getenv("FRONTEND_POLL_MS", "5000"))
ENABLE_LOCAL_HTTP = os.getenv("ENABLE_LOCAL_HTTP", "true").lower() in ("1", "true", "yes")
HTTP_HOST = os.getenv("HTTP_HOST", "127.0.0.1")
HTTP_PORT = int(os.getenv("HTTP_PORT", "8766"))

DAILY_LOOKBACK_DAYS = int(os.getenv("DAILY_LOOKBACK_DAYS", "365"))
WARMUP_DAYS = int(os.getenv("WARMUP_DAYS", "2"))

HTML_PRELOAD_DAYS = int(os.getenv("HTML_PRELOAD_DAYS", "30"))
HTML_PRELOAD_BARS = HTML_PRELOAD_DAYS * 24 * 60
LAZY_LOAD_CHUNK_BARS = int(os.getenv("LAZY_LOAD_CHUNK_BARS", str(15 * 24 * 60)))

# ==================== 15m降噪主干 + 1m执行 技术指标参数 ====================
SAR_AF_START = 0.018
SAR_AF_STEP = 0.018
SAR_AF_MAX = 0.18
BOLL_PERIOD = 300       # 15m BOLL(20) = 300分钟 (5小时波段主通道)
BOLL_STD_MULT = 2.0
FAST_MA_SPAN = 105      # 15m EMA(7) = 105分钟

FACTOR_NAMES = [
    "f_macro_1d_pos",
    "f_align_4h_1d",
    "f_slope_1d",
    "f_donchian_brk",
    "f_vol_15m_surge",
    "f_rsi_1h_mom",
    "f_trend_1h_4h",
    "f_btc_eth_tailwind",
]

# ==================== Walk-Forward v9.0 模型参数（100%兼容直接秒读复用） ====================
TB_HORIZON_BARS = int(os.getenv("TB_HORIZON_BARS", "180"))
TB_PT_PCT = float(os.getenv("TB_PT_PCT", "0.0165"))
TB_SL_PCT = float(os.getenv("TB_SL_PCT", "0.0072"))
WF_TRAIN_WINDOW_BARS = int(os.getenv("WF_TRAIN_WINDOW_BARS", str(45 * 1440)))
WF_RETRAIN_STEP_BARS = int(os.getenv("WF_RETRAIN_STEP_BARS", str(7 * 1440)))

# ==================== v12.0 >1%全波段捕手（保留v10全链路ATR呼吸 + SAR第一现场快启 + 毫秒反手） ====================
INITIAL_CAPITAL_U = 7500.0
DAILY_BASE_QUOTA_U = 7500.0
FEE_RATE = 0.0005  # 单边 0.05%，双边 0.10%

DONCHIAN_HIGH_BARS = int(os.getenv("DONCHIAN_HIGH_BARS", "240"))     # 4h 宏观顺势突破箱体
INTRADAY_BOX_BARS = int(os.getenv("INTRADAY_BOX_BARS", "120"))       # 2h 日内黄金突破箱体
SUSTAIN_CONFIRM_BARS = int(os.getenv("SUSTAIN_CONFIRM_BARS", "3"))   # 3分钟持续站稳确认

MIN_CASH_RESERVE_RATIO = float(os.getenv("MIN_CASH_RESERVE_RATIO", "0.02"))
MAX_TOTAL_POS_RATIO = float(os.getenv("MAX_TOTAL_POS_RATIO", "0.98"))
TREND_A_EQUITY_RATIO = float(os.getenv("TREND_A_EQUITY_RATIO", "0.965"))
INTRADAY_B_EQUITY_RATIO = float(os.getenv("INTRADAY_B_EQUITY_RATIO", "0.92"))
REVERSAL_C_EQUITY_RATIO = float(os.getenv("REVERSAL_C_EQUITY_RATIO", "0.88"))
MIN_SINGLE_BUY_U = float(os.getenv("MIN_SINGLE_BUY_U", "50.0"))

ENGINE_A_MIN_CONF = int(os.getenv("ENGINE_A_MIN_CONF", "74"))
ENGINE_B_MIN_CONF = int(os.getenv("ENGINE_B_MIN_CONF", "74"))
CAND_BUY_MIN_CONF = int(os.getenv("CAND_BUY_MIN_CONF", "62"))
CAND_SELL_MIN_CONF = int(os.getenv("CAND_SELL_MIN_CONF", "66"))

# 100% 严守 v10.0 黄金 ATR 止损与早期洗盘呼吸基准（绝不收紧误杀慢热大牛单！）
SL_ENGINE_A_PCT = float(os.getenv("SL_ENGINE_A_PCT", "-0.0078"))
SL_ENGINE_BC_PCT = float(os.getenv("SL_ENGINE_BC_PCT", "-0.0068"))

RATCHET_1_ARM_A = float(os.getenv("RATCHET_1_ARM_A", "0.0072"))
RATCHET_1_ARM_BC = float(os.getenv("RATCHET_1_ARM_BC", "0.0064"))
RATCHET_1_FLOOR = float(os.getenv("RATCHET_1_FLOOR", "0.0022"))

RATCHET_2_ARM_A = float(os.getenv("RATCHET_2_ARM_A", "0.0124"))
RATCHET_2_FLOOR_A = float(os.getenv("RATCHET_2_FLOOR_A", "0.0068"))
RATCHET_2_ARM_BC = float(os.getenv("RATCHET_2_ARM_BC", "0.0105"))
RATCHET_2_FLOOR_BC = float(os.getenv("RATCHET_2_FLOOR_BC", "0.0055"))

TRAIL_ACTIVATE_A = float(os.getenv("TRAIL_ACTIVATE_A", "0.0188"))
TRAIL_GIVEBACK_MIN_A = float(os.getenv("TRAIL_GIVEBACK_MIN_A", "0.0072"))
TRAIL_GIVEBACK_FRAC_A = float(os.getenv("TRAIL_GIVEBACK_FRAC_A", "0.235"))

TRAIL_ACTIVATE_B = float(os.getenv("TRAIL_ACTIVATE_B", "0.0146"))
TRAIL_GIVEBACK_MIN_B = float(os.getenv("TRAIL_GIVEBACK_MIN_B", "0.0052"))
TRAIL_GIVEBACK_FRAC_B = float(os.getenv("TRAIL_GIVEBACK_FRAC_B", "0.225"))

TRAIL_ACTIVATE_C = float(os.getenv("TRAIL_ACTIVATE_C", "0.0138"))
TRAIL_GIVEBACK_MIN_C = float(os.getenv("TRAIL_GIVEBACK_MIN_C", "0.0048"))
TRAIL_GIVEBACK_FRAC_C = float(os.getenv("TRAIL_GIVEBACK_FRAC_C", "0.22"))

MIN_HOLD_FOR_TREND_EXIT = int(os.getenv("MIN_HOLD_FOR_TREND_EXIT", "45"))
MIN_ENTRY_GAP_BARS = int(os.getenv("MIN_ENTRY_GAP_BARS", "28"))      # 仅限同向重开冷却；异向大反转 0 冷却直通！
LOSS_STREAK_LIMIT = int(os.getenv("LOSS_STREAK_LIMIT", "2"))
LOSS_COOLDOWN_BARS = int(os.getenv("LOSS_COOLDOWN_BARS", "75"))

EOD_PROTECT_HHMM = os.getenv("EOD_PROTECT_HHMM", "23:48")
DAILY_MAX_LOSS_PCT = float(os.getenv("DAILY_MAX_LOSS_PCT", "-0.0165"))


# ==================== 公共时间边界与原子文件工具 ====================
def get_dynamic_365d_boundaries(local_max_ts_ms: int | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    env_out = os.getenv("OUTPUT_START_DATE", "").strip()
    if env_out:
        out_start_utc = pd.Timestamp(env_out, tz=BEIJING_TZ).tz_convert("UTC")
    else:
        if local_max_ts_ms and local_max_ts_ms > 0:
            ref_bj = pd.to_datetime(local_max_ts_ms, unit="ms", utc=True).tz_convert(BEIJING_TZ).floor("D")
        else:
            ref_bj = pd.Timestamp.now(tz=BEIJING_TZ).floor("D")
        out_start_bj = ref_bj - pd.Timedelta(days=DAILY_LOOKBACK_DAYS - 1)
        out_start_utc = out_start_bj.tz_convert("UTC")

    env_train = os.getenv("TRAIN_START_DATE", "").strip()
    if env_train:
        train_start_utc = pd.Timestamp(env_train, tz=BEIJING_TZ).tz_convert("UTC")
    else:
        train_start_utc = out_start_utc - pd.Timedelta(days=WARMUP_DAYS)
    return train_start_utc, out_start_utc


def atomic_write_text(target_path: str, content: str) -> None:
    dir_name = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(dir_name, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def atomic_write_json(obj: dict, target_path: str) -> None:
    atomic_write_text(target_path, json.dumps(obj, ensure_ascii=False, indent=2))


def atomic_write_csv(df: pd.DataFrame, target_path: str, encoding: str = "utf-8") -> None:
    dir_name = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(dir_name, exist_ok=True)
    fd, tmp_csv = tempfile.mkstemp(dir=dir_name, prefix=".tmp_csv_", suffix=".csv")
    os.close(fd)
    try:
        df.to_csv(tmp_csv, index=False, encoding=encoding)
        os.replace(tmp_csv, target_path)
    except Exception:
        if os.path.exists(tmp_csv):
            try:
                os.remove(tmp_csv)
            except OSError:
                pass
        raise
