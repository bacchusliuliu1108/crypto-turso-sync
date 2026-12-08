import os
import sys
import time
import ccxt
import libsql_client

# ================= 配置区 =================
TURSO_DB_NAME = os.getenv("TURSO_DB_NAME", "eth-sniffer")
TURSO_URL = os.getenv("TURSO_DATABASE_URL", "")
TURSO_TOKEN = os.getenv("TURSO_AUTH_TOKEN", "")

# 支持同时监控多个币种，用英文逗号分隔（例如 "ETH/USDT,BTC/USDT,SOL/USDT"）
SYMBOLS_RAW = os.getenv("SYMBOLS", "MNT/USDT,BTC/USDT,ETH/USDT")
SYMBOLS = [s.strip() for s in SYMBOLS_RAW.split(",") if s.strip()]

TIMEFRAMES = ["1d", "1h", "15m"]
START_DATE = os.getenv("START_DATE", "2017-08-01T00:00:00Z")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "500"))

# 默认开启实时循环拉取（每 POLL_INTERVAL_SEC 秒轮询一次）；传 --once 可仅跑单轮
REALTIME_MODE = os.getenv("REALTIME_MODE", "true").lower() in ("1", "true", "yes")
POLL_INTERVAL_SEC = int(os.getenv("POLL_INTERVAL_SEC", "15"))

# 本地调试若需走代理，设置 USE_PROXY=1；云端/GitHub Actions 默认直连
USE_PROXY = os.getenv("USE_PROXY", "0").lower() in ("1", "true", "yes")
PROXY_URL = os.getenv("PROXY_URL", "http://127.0.0.1:7890")
PROXIES = {"http": PROXY_URL, "https": PROXY_URL} if USE_PROXY else {}
# ==========================================


def init_exchange():
    exchange_id = os.getenv("EXCHANGE_ID", "bybit")
    cfg = {
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    }
    if PROXIES:
        cfg["proxies"] = PROXIES
    ex_cls = getattr(ccxt, exchange_id)
    return ex_cls(cfg)


def init_table(client):
    client.execute(
        """
        CREATE TABLE IF NOT EXISTS eth_ohlcv (
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            PRIMARY KEY (symbol, timeframe, timestamp)
        )
        """
    )
    client.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ohlcv_tf_ts
        ON eth_ohlcv (symbol, timeframe, timestamp)
        """
    )


def get_last_timestamp(client, symbol: str, timeframe: str):
    res = client.execute(
        "SELECT MAX(timestamp) AS max_ts FROM eth_ohlcv WHERE symbol = ? AND timeframe = ?",
        [symbol, timeframe],
    )
    if res.rows and res.rows[0][0] is not None:
        return int(res.rows[0][0])
    return None


def fetch_ohlcv_since(exchange, symbol: str, timeframe: str, since_ms: int) -> list[list]:
    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    cursor = since_ms
    rows = []
    retries = 0

    while True:
        try:
            batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=1000)
            retries = 0
        except ccxt.BadSymbol as e:
            print(f"  [{symbol} | {timeframe}] 交易所不支持该交易对，跳过: {e}")
            return []
        except Exception as e:
            retries += 1
            if retries > 5:
                raise RuntimeError(f"[{symbol} | {timeframe}] 连续重试 5 次仍失败: {e}") from e
            print(f"  [{symbol} | {timeframe}] 拉取异常，3 秒后第 {retries} 次重试: {e}")
            time.sleep(3)
            continue

        if not batch:
            break

        rows.extend(batch)
        last_ts = batch[-1][0]
        cursor = last_ts + tf_ms

        if len(batch) < 1000:
            break

    now_ms = exchange.milliseconds()
    return [r for r in rows if r[0] + tf_ms <= now_ms]


def upsert_rows(client, symbol: str, timeframe: str, rows: list[list]):
    sql = """
        INSERT OR REPLACE INTO eth_ohlcv
        (symbol, timeframe, timestamp, open, high, low, close, volume)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    total = len(rows)
    for i in range(0, total, BATCH_SIZE):
        chunk = rows[i : i + BATCH_SIZE]
        stmts = [
            (
                sql,
                [
                    symbol,
                    timeframe,
                    int(r[0]),
                    float(r[1]),
                    float(r[2]),
                    float(r[3]),
                    float(r[4]),
                    float(r[5]),
                ],
            )
            for r in chunk
        ]
        client.batch(stmts)
        print(f"  -> [{symbol} | {timeframe}] [{TURSO_DB_NAME}] 已写入 {min(i + BATCH_SIZE, total)}/{total} 条")


def sync_once(ex, client, tf_ms_map: dict, default_start_ms: int):
    for symbol in SYMBOLS:
        for tf in TIMEFRAMES:
            last_ts = get_last_timestamp(client, symbol, tf)
            if last_ts is not None:
                since_ms = last_ts + tf_ms_map[tf]
                print(f"[{symbol} | {tf}] [{TURSO_DB_NAME}] 云端已有数据，从 {since_ms} 增量拉取...")
            else:
                since_ms = default_start_ms
                print(f"[{symbol} | {tf}] [{TURSO_DB_NAME}] 云端无该币种周期数据，开始全量拉取...")

            rows = fetch_ohlcv_since(ex, symbol, tf, since_ms)
            if not rows:
                print(f"[{symbol} | {tf}] [{TURSO_DB_NAME}] 已是最新，暂无新收盘 K 线。")
                continue

            upsert_rows(client, symbol, tf, rows)
            print(f"[{symbol} | {tf}] [{TURSO_DB_NAME}] 本轮写入完成。")


def parse_cli_args(argv: list[str]) -> tuple[bool, int]:
    realtime = REALTIME_MODE
    interval = POLL_INTERVAL_SEC
    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--once":
            realtime = False
        elif arg == "--realtime":
            realtime = True
        elif arg == "--interval" and idx + 1 < len(argv):
            interval = max(1, int(argv[idx + 1]))
            idx += 1
        idx += 1
    return realtime, interval


def main():
    if not TURSO_URL or not TURSO_TOKEN:
        raise RuntimeError("缺少环境变量 TURSO_DATABASE_URL 或 TURSO_AUTH_TOKEN")

    realtime, interval = parse_cli_args(sys.argv[1:])
    ex = init_exchange()
    tf_ms_map = {tf: ex.parse_timeframe(tf) * 1000 for tf in TIMEFRAMES}
    default_start_ms = ex.parse8601(START_DATE)

    with libsql_client.create_client_sync(url=TURSO_URL, auth_token=TURSO_TOKEN) as client:
        init_table(client)

        if not realtime:
            sync_once(ex, client, tf_ms_map, default_start_ms)
            return

        print(f"[{TURSO_DB_NAME}] 启动实时拉取模式（币种: {SYMBOLS}，间隔: {interval}s，Ctrl+C 退出）...")
        while True:
            try:
                sync_once(ex, client, tf_ms_map, default_start_ms)
                time.sleep(interval)
            except KeyboardInterrupt:
                print(f"\n[{TURSO_DB_NAME}] 收到停止信号，安全退出。")
                break
            except Exception as e:
                print(f"[{TURSO_DB_NAME}] 本轮拉取异常，{interval}s 后重试: {e}")
                time.sleep(interval)


if __name__ == "__main__":
    main()
