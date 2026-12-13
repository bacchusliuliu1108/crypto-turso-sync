"""
存量 K 线模块 (kline_storage.py)：
1. 本地 CSV 秒级读取、时间戳/列名清洗标准化、mtime 增量缓存与断点原子存盘；
2. 交易所原生轻量 REST K线分页拉取器（无需 ccxt load_markets，彻底避开 instruments-info 卡死）；
3. 仅当本地某交易对为空（首次初始化）或显式指定 backfill_gaps=True 时才拉取历史存量数据。
"""

import json
import os
import re
import time
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd

from .config import (
    API_MAX_RETRIES,
    BEIJING_TZ,
    CHECKPOINT_SAVE_BARS,
    CONTEXT_SYMBOLS,
    HTTP_TIMEOUT_SEC,
    PROXY_URL,
    TARGET_SYMBOL,
    TF_MS,
    TIMEFRAME,
    USE_PROXY,
    atomic_write_csv,
)


def norm_symbol(val: str) -> str:
    s = str(val).strip().upper()
    if "/" in s:
        return s
    s_clean = re.sub(r"[-_]", "", s)
    for quote in ("USDT", "USDC", "BUSD", "USD"):
        if s_clean.endswith(quote) and len(s_clean) > len(quote):
            return f"{s_clean[:-len(quote)]}/{quote}"
    return s_clean


def raw_pair_id(symbol: str) -> str:
    return norm_symbol(symbol).replace("/", "")


def norm_tf(val: str) -> str:
    s = str(val).strip().lower()
    alias = {"1m": "1m", "1min": "1m", "1": "1m", "m1": "1m"}
    return alias.get(s, s)


def route_exchange_id(symbol: str) -> str:
    base = norm_symbol(symbol).split("/")[0]
    return "bybit" if base == "MNT" else "binance"


class NativeRestKlineClient:
    """
    轻量原生 REST K线客户端：
    直连 Bybit `/v5/market/kline` 与 Binance `/api/v3/klines`（含官方备用域名），
    支持 [配置代理 -> 本地直连] 自动无缝切换，彻底告别 ccxt 预加载全市场交易对超时。
    """

    BYBIT_BASES = ["https://api.bybit.com", "https://api.bytick.com"]
    BINANCE_BASES = ["https://api.binance.com", "https://data-api.binance.vision"]

    def __init__(self, use_proxy: bool = USE_PROXY, proxy_url: str = PROXY_URL):
        self._prefer_direct = False
        self._proxy_url = proxy_url
        self._proxy_opener = None
        if use_proxy and proxy_url:
            ph = urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
            self._proxy_opener = urllib.request.build_opener(ph)
        self._direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _get_json(self, url: str) -> dict | list:
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
            "Accept": "application/json",
        }
        openers = []
        if self._prefer_direct:
            openers.append(("直连", self._direct_opener))
            if self._proxy_opener is not None:
                openers.append((f"代理({self._proxy_url})", self._proxy_opener))
        else:
            if self._proxy_opener is not None:
                openers.append((f"代理({self._proxy_url})", self._proxy_opener))
            openers.append(("直连", self._direct_opener))

        last_err = None
        for mode_name, opener in openers:
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with opener.open(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                    raw = resp.read().decode("utf-8")
                    data = json.loads(raw)
                    if mode_name == "直连" and not self._prefer_direct and self._proxy_opener is not None:
                        print("  💡 [网络自适应] 检测到代理不可用但直连畅通，后续请求自动优先直连。", flush=True)
                        self._prefer_direct = True
                    return data
            except Exception as e:
                last_err = f"{mode_name}失败({type(e).__name__}: {e})"
                continue
        raise RuntimeError(last_err or f"请求失败: {url}")

    def fetch_1m_batch(self, symbol: str, start_ms: int, end_ms: int, limit: int = 1000) -> list[list[float]]:
        ex_id = route_exchange_id(symbol)
        pair = raw_pair_id(symbol)
        last_exc = None

        if ex_id == "bybit":
            qs = urllib.parse.urlencode(
                {
                    "category": "spot",
                    "symbol": pair,
                    "interval": "1",
                    "start": int(start_ms),
                    "end": int(end_ms),
                    "limit": min(1000, int(limit)),
                }
            )
            for base in self.BYBIT_BASES:
                url = f"{base}/v5/market/kline?{qs}"
                try:
                    payload = self._get_json(url)
                    if not isinstance(payload, dict) or payload.get("retCode") != 0:
                        raise RuntimeError(f"Bybit返回异常: {payload}")
                    raw_list = payload.get("result", {}).get("list", []) or []
                    # Bybit 返回倒序 [startTime, open, high, low, close, volume, turnover]，转为正序
                    rows = [
                        [
                            int(item[0]),
                            float(item[1]),
                            float(item[2]),
                            float(item[3]),
                            float(item[4]),
                            float(item[5]),
                        ]
                        for item in reversed(raw_list)
                    ]
                    return rows
                except Exception as e:
                    last_exc = e
            raise RuntimeError(f"Bybit K线拉取失败: {last_exc}")

        else:
            qs = urllib.parse.urlencode(
                {
                    "symbol": pair,
                    "interval": "1m",
                    "startTime": int(start_ms),
                    "endTime": int(end_ms),
                    "limit": min(1000, int(limit)),
                }
            )
            for base in self.BINANCE_BASES:
                url = f"{base}/api/v3/klines?{qs}"
                try:
                    payload = self._get_json(url)
                    if not isinstance(payload, list):
                        raise RuntimeError(f"Binance返回异常: {payload}")
                    return [
                        [
                            int(item[0]),
                            float(item[1]),
                            float(item[2]),
                            float(item[3]),
                            float(item[4]),
                            float(item[5]),
                        ]
                        for item in payload
                    ]
                except Exception as e:
                    last_exc = e
            raise RuntimeError(f"Binance K线拉取失败: {last_exc}")


class KlineStorageManager:
    """本地存量 1m K 线存储管理器：负责本地加载、去重合并、断点存盘与初始存量拉取。"""

    CSV_COLS = ["symbol", "timeframe", "timestamp", "open", "high", "low", "close", "volume"]

    def __init__(self, csv_path: str, rest_client: NativeRestKlineClient | None = None):
        self.csv_path = os.path.abspath(csv_path)
        self.rest_client = rest_client or NativeRestKlineClient()
        self.cached_df: pd.DataFrame = pd.DataFrame(columns=self.CSV_COLS + ["ts_1m"])
        self.csv_loaded_once = False
        self.last_mtime: float = -1.0
        self.last_fingerprint: str = ""

    def normalize_raw_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=self.CSV_COLS + ["ts_1m"])

        df = df.copy()
        lower_to_orig = {str(c).strip().lower(): c for c in df.columns}
        rename_dict = {}
        for target, cands in [
            ("timestamp", ["timestamp", "ts", "open_time", "time", "ts_1m"]),
            ("symbol", ["symbol", "pair", "market"]),
            ("timeframe", ["timeframe", "tf", "interval"]),
            ("open", ["open", "o"]),
            ("high", ["high", "h"]),
            ("low", ["low", "l"]),
            ("close", ["close", "c"]),
            ("volume", ["volume", "vol", "v"]),
        ]:
            if target not in df.columns:
                for c in cands:
                    if c in lower_to_orig:
                        rename_dict[lower_to_orig[c]] = target
                        break
        if rename_dict:
            df = df.rename(columns=rename_dict)

        if "timestamp" not in df.columns:
            raise ValueError(f"1m CSV 文件 {self.csv_path} 缺少 timestamp 时间戳列。")
        if "symbol" not in df.columns:
            df["symbol"] = TARGET_SYMBOL
        if "timeframe" not in df.columns:
            df["timeframe"] = TIMEFRAME

        ts_num = pd.to_numeric(df["timestamp"], errors="coerce")
        if ts_num.isna().all():
            parsed_dt = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
            ts_num = pd.Series(
                np.where(parsed_dt.notna(), parsed_dt.astype("int64") // 10**6, np.nan),
                index=df.index,
            )

        valid = ts_num.dropna()
        if len(valid) > 0 and valid.max() < 1e11:
            ts_num = ts_num * 1000
        df["timestamp"] = ts_num
        df = df.dropna(subset=["timestamp"])
        df["timestamp"] = df["timestamp"].astype("int64")

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["open", "high", "low", "close", "volume"])

        df["symbol"] = df["symbol"].apply(norm_symbol)
        df["timeframe"] = df["timeframe"].apply(norm_tf)
        df_1m = df[df["timeframe"] == TIMEFRAME].copy()
        df_1m["ts_1m"] = (df_1m["timestamp"] // TF_MS) * TF_MS
        df_1m["timestamp"] = df_1m["ts_1m"]
        df_1m = (
            df_1m.sort_values(["symbol", "ts_1m"])
            .drop_duplicates(["symbol", "ts_1m"], keep="last")
            .reset_index(drop=True)
        )
        return df_1m

    def load_local_csv_if_needed(self) -> bool:
        """直接加载本地已落盘的存量 CSV 数据（若文件未发生外部修改则直接复用内存缓存）。"""
        if not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0:
            self.csv_loaded_once = True
            return False

        mtime = os.path.getmtime(self.csv_path)
        if self.csv_loaded_once and mtime == self.last_mtime:
            return False

        raw_csv = pd.read_csv(self.csv_path)
        self.cached_df = self.normalize_raw_df(raw_csv)
        self.last_mtime = mtime
        self.csv_loaded_once = True

        for sym in CONTEXT_SYMBOLS:
            sub = self.cached_df[self.cached_df["symbol"] == sym]
            cnt = len(sub)
            if cnt > 0:
                min_bj = pd.to_datetime(int(sub["ts_1m"].min()), unit="ms", utc=True).tz_convert(BEIJING_TZ)
                max_bj = pd.to_datetime(int(sub["ts_1m"].max()), unit="ms", utc=True).tz_convert(BEIJING_TZ)
                print(
                    f"  - [存量K线加载] {sym}: 本地已直接加载 {cnt} 条 ({min_bj:%Y-%m-%d %H:%M} ~ {max_bj:%Y-%m-%d %H:%M})",
                    flush=True,
                )
            else:
                print(f"  - [存量K线加载] {sym}: 本地暂无记录", flush=True)
        return True

    def save_to_csv(self) -> None:
        out_1m = (
            self.cached_df[self.CSV_COLS]
            .sort_values(["symbol", "timestamp"])
            .drop_duplicates(["symbol", "timestamp"], keep="last")
            .reset_index(drop=True)
        )
        atomic_write_csv(out_1m, self.csv_path, encoding="utf-8")
        self.last_mtime = os.path.getmtime(self.csv_path)

    def merge_and_checkpoint(self, rows: list[dict]) -> None:
        if not rows:
            return
        chunk_df = pd.DataFrame(rows)
        merged = (
            pd.concat([self.cached_df, chunk_df], ignore_index=True)
            if len(self.cached_df) > 0
            else chunk_df
        )
        self.cached_df = (
            merged.sort_values(["symbol", "ts_1m"])
            .drop_duplicates(["symbol", "ts_1m"], keep="last")
            .reset_index(drop=True)
        )
        self.save_to_csv()

    def fetch_range_with_checkpoint(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        tag: str,
        allow_soft_fail: bool = True,
    ) -> int:
        """通用分页拉取与断点存盘（供存量首次初始化与增量补齐模块复用）。"""
        if start_ms > end_ms:
            return 0
        ex_id = route_exchange_id(symbol)
        cursor = (start_ms // TF_MS) * TF_MS
        target_ms = (end_ms // TF_MS) * TF_MS
        limit = 1000
        page_sleep = 0.12 if ex_id == "bybit" else 0.05
        retries = 0
        buffer_rows: list[dict] = []
        total_added = 0

        s_bj = pd.to_datetime(cursor, unit="ms", utc=True).tz_convert(BEIJING_TZ)
        e_bj = pd.to_datetime(target_ms, unit="ms", utc=True).tz_convert(BEIJING_TZ)
        est_total = max(1, (target_ms - cursor) // TF_MS + 1)
        print(
            f"  - [{tag}] {symbol} ({ex_id} 原生REST) | {s_bj:%Y-%m-%d %H:%M} -> {e_bj:%Y-%m-%d %H:%M} (约 {est_total} 根 1m)...",
            flush=True,
        )

        start_origin = cursor
        while cursor <= target_ms:
            window_end = min(target_ms + TF_MS - 1, cursor + (limit - 1) * TF_MS)
            try:
                batch = self.rest_client.fetch_1m_batch(symbol, cursor, window_end, limit=limit)
                retries = 0
                if est_total > limit:
                    time.sleep(page_sleep)
            except Exception as e:
                retries += 1
                wait_sec = min(6, 2 * retries)
                if retries > API_MAX_RETRIES:
                    if buffer_rows:
                        self.merge_and_checkpoint(buffer_rows)
                        total_added += len(buffer_rows)
                        buffer_rows = []
                    if allow_soft_fail and len(self.cached_df) > 0:
                        print(
                            f"  ⚠️ [{symbol} | {ex_id}] 网络暂不可达 ({e})，已跳过本次联网拉取，直接使用本地已加载的存量数据继续运行！",
                            flush=True,
                        )
                        break
                    raise RuntimeError(f"[{symbol} | {ex_id}] 连续重试 {API_MAX_RETRIES} 次仍失败: {e}") from e
                print(f"  [{symbol} | {ex_id}] 网络波动，{wait_sec}s 后第 {retries}/{API_MAX_RETRIES} 次重试: {e}", flush=True)
                time.sleep(wait_sec)
                continue

            if not batch:
                next_cursor = ((window_end // TF_MS) + 1) * TF_MS
                if next_cursor <= cursor:
                    break
                cursor = next_cursor
                continue

            max_ts_in_batch = cursor
            for item in batch:
                ts_val = (int(item[0]) // TF_MS) * TF_MS
                if cursor <= ts_val <= target_ms:
                    buffer_rows.append(
                        {
                            "symbol": symbol,
                            "timeframe": TIMEFRAME,
                            "timestamp": ts_val,
                            "open": float(item[1]),
                            "high": float(item[2]),
                            "low": float(item[3]),
                            "close": float(item[4]),
                            "volume": float(item[5]),
                            "ts_1m": ts_val,
                        }
                    )
                if ts_val > max_ts_in_batch:
                    max_ts_in_batch = ts_val

            if len(buffer_rows) >= CHECKPOINT_SAVE_BARS:
                self.merge_and_checkpoint(buffer_rows)
                total_added += len(buffer_rows)
                buffer_rows = []
                pct = min(100.0, (max_ts_in_batch - start_origin) / max(TF_MS, target_ms - start_origin) * 100.0)
                cur_bj = pd.to_datetime(max_ts_in_batch, unit="ms", utc=True).tz_convert(BEIJING_TZ)
                print(
                    f"    [断点存盘] {symbol}: 已写入 {total_added} 根 | 进度 {pct:5.1f}% (至 {cur_bj:%Y-%m-%d %H:%M})",
                    flush=True,
                )

            next_cursor = max(max_ts_in_batch + TF_MS, ((window_end // TF_MS) + 1) * TF_MS)
            if next_cursor <= cursor:
                break
            cursor = next_cursor

        if buffer_rows:
            self.merge_and_checkpoint(buffer_rows)
            total_added += len(buffer_rows)

        if total_added > 0:
            print(f"  -> [{symbol}] {tag}完成，共写入 {total_added} 条 1m K 线至本地 CSV", flush=True)
        return total_added

    def ensure_initial_history(
        self,
        required_start_ms: int,
        no_sync: bool = False,
        backfill_early_gap: bool = False,
    ) -> int:
        """
        存量检查：
        - 本地已有数据的币种：直接复用，默认绝不往前翻旧账重复拉取；
        - 本地完全无记录的币种（空库首次运行）：拉取近一年存量数据；
        - 若显式传入 backfill_early_gap=True（如 CLI `--backfill`），才向前补齐更早历史缺口。
        """
        self.load_local_csv_if_needed()
        if no_sync:
            return 0

        req_start_aligned = (required_start_ms // TF_MS) * TF_MS
        now_ms = int(time.time() * 1000)
        latest_closed_ms = ((now_ms // TF_MS) - 1) * TF_MS
        added = 0

        for sym in CONTEXT_SYMBOLS:
            sub = self.cached_df[self.cached_df["symbol"] == sym]
            if len(sub) == 0:
                added += self.fetch_range_with_checkpoint(
                    sym,
                    req_start_aligned,
                    latest_closed_ms,
                    tag="首次存量全量拉取",
                    allow_soft_fail=False,
                )
            elif backfill_early_gap:
                min_ts = int(sub["ts_1m"].min())
                if min_ts > req_start_aligned + 120 * TF_MS:
                    added += self.fetch_range_with_checkpoint(
                        sym,
                        req_start_aligned,
                        min_ts - TF_MS,
                        tag="向前补齐历史存量缺口",
                        allow_soft_fail=True,
                    )
        return added

    def get_local_max_ts(self, symbol: str = TARGET_SYMBOL) -> int | None:
        self.load_local_csv_if_needed()
        if len(self.cached_df) == 0:
            return None
        sub = self.cached_df[self.cached_df["symbol"] == symbol]
        if len(sub) == 0:
            return None
        return int(sub["ts_1m"].max())

    def compute_fingerprint(self) -> str:
        if len(self.cached_df) == 0:
            return "empty"
        parts = []
        for sym in CONTEXT_SYMBOLS:
            sub = self.cached_df[self.cached_df["symbol"] == sym]
            if len(sub) == 0:
                parts.append(f"{sym}:0:0")
            else:
                first = sub.iloc[0]
                last = sub.iloc[-1]
                parts.append(
                    f"{sym}:{len(sub)}:{int(first['ts_1m'])}:{int(last['ts_1m'])}:{float(last['close']):.6f}"
                )
        return "|".join(parts)

    def get_active_window_df(self, required_start_ms: int) -> pd.DataFrame:
        req_start_aligned = (required_start_ms // TF_MS) * TF_MS
        active_df = self.cached_df[
            (self.cached_df["symbol"].isin(CONTEXT_SYMBOLS)) & (self.cached_df["ts_1m"] >= req_start_aligned)
        ].copy()
        if len(active_df) == 0:
            # 若本地数据时间早于动态起算点，退回使用本地全部可用数据，防止报错
            active_df = self.cached_df[self.cached_df["symbol"].isin(CONTEXT_SYMBOLS)].copy()
        if len(active_df) == 0:
            raise RuntimeError(f"未能获取到任何 1m K 线数据，请检查 CSV ({self.csv_path})。")
        return active_df
