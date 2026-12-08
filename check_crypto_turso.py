import os
import pandas as pd
import libsql_client

TURSO_URL = os.getenv("TURSO_DATABASE_URL", "")
TURSO_TOKEN = os.getenv("TURSO_AUTH_TOKEN", "")

TF_MS = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}


def main():
    if not TURSO_URL or not TURSO_TOKEN:
        raise RuntimeError("缺少环境变量 TURSO_DATABASE_URL 或 TURSO_AUTH_TOKEN")

    with libsql_client.create_client_sync(url=TURSO_URL, auth_token=TURSO_TOKEN) as client:
        sym_res = client.execute("SELECT DISTINCT symbol FROM eth_ohlcv ORDER BY symbol ASC")
        symbols = [r[0] for r in sym_res.rows] if sym_res.rows else []
        if not symbols:
            print("当前数据库中暂无任何数据。")
            return

        for symbol in symbols:
            print(f"================ 币种: {symbol} ================")
            for tf, step_ms in TF_MS.items():
                res = client.execute(
                    "SELECT timestamp, open, high, low, close, volume FROM eth_ohlcv WHERE symbol = ? AND timeframe = ? ORDER BY timestamp ASC",
                    [symbol, tf],
                )
                df = pd.DataFrame(
                    res.rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
                )
                if df.empty:
                    print(f"[{symbol} | {tf}] 无数据")
                    continue

                diffs = df["timestamp"].diff().dropna()
                gaps = diffs[diffs != step_ms]
                start_dt = pd.to_datetime(df["timestamp"].iloc[0], unit="ms", utc=True)
                end_dt = pd.to_datetime(df["timestamp"].iloc[-1], unit="ms", utc=True)

                print(f"--- 周期: {tf} ---")
                print(f"总条数: {len(df)} | 起始(UTC): {start_dt} | 最新收盘(UTC): {end_dt}")
                print(f"非标准间隔次数(可能含交易所维护停机/断档): {len(gaps)}")
                print(f"最新 2 条:\n{df.tail(2).to_string(index=False)}\n")


if __name__ == "__main__":
    main()
