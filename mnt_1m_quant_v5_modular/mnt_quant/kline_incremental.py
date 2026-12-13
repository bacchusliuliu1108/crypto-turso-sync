"""
增量补齐 K 线模块 (kline_incremental.py)：
严格只针对本地已加载存量数据的末尾 (`local_max_ts + 1m`) 到当前最新闭合分钟 (`latest_closed_ms`)
进行极速增量补齐，绝不触碰已有存量历史。若网络不通，秒级自动降级直接使用本地已有数据。
"""

import time
import pandas as pd

from .config import CONTEXT_SYMBOLS, TF_MS
from .kline_storage import KlineStorageManager


class KlineIncrementalSyncer:
    """增量 K 线追平同步器（依赖 KlineStorageManager 提供的本地存量缓存）。"""

    def __init__(self, storage: KlineStorageManager):
        self.storage = storage

    def patch_missing_tail(self) -> int:
        """仅补齐本地最新一条记录之后缺失的分钟线。返回本次新增写入的 K 线总条数。"""
        self.storage.load_local_csv_if_needed()
        now_ms = int(time.time() * 1000)
        latest_closed_ms = ((now_ms // TF_MS) - 1) * TF_MS
        total_patched = 0

        for sym in CONTEXT_SYMBOLS:
            sub = self.storage.cached_df[self.storage.cached_df["symbol"] == sym]
            if len(sub) == 0:
                continue
            local_max_ts = int(sub["ts_1m"].max())
            missing_start_ms = local_max_ts + TF_MS
            if missing_start_ms <= latest_closed_ms:
                total_patched += self.storage.fetch_range_with_checkpoint(
                    symbol=sym,
                    start_ms=missing_start_ms,
                    end_ms=latest_closed_ms,
                    tag="增量补齐最新缺口",
                    allow_soft_fail=True,
                )
        return total_patched

    def sync_and_get_latest(
        self,
        required_start_ms: int,
        force_return: bool = False,
        no_sync: bool = False,
        backfill_early_gap: bool = False,
    ) -> tuple[bool, pd.DataFrame]:
        """
        统一协调入口：
        1) 直接加载本地存量 CSV；
        2) 若非 `--no-sync`，仅对空库初始化或对末尾未闭合前的新增分钟做增量补齐；
        3) 返回 (数据是否有更新, 截取时间窗口后的活跃 DataFrame)。
        """
        disk_reloaded = self.storage.load_local_csv_if_needed()
        total_fetched = 0

        if not no_sync:
            total_fetched += self.storage.ensure_initial_history(
                required_start_ms,
                no_sync=False,
                backfill_early_gap=backfill_early_gap,
            )
            total_fetched += self.patch_missing_tail()
        else:
            if force_return:
                print("  - [--no-sync 离线直读] 已跳过联网补齐，100% 使用本地存量 CSV 数据。", flush=True)

        fp = self.storage.compute_fingerprint()
        changed = force_return or disk_reloaded or (total_fetched > 0) or (fp != self.storage.last_fingerprint)
        self.storage.last_fingerprint = fp

        active_df = self.storage.get_active_window_df(required_start_ms)
        return changed, active_df
