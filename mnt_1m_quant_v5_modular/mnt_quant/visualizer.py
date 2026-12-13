"""
可视化与本地热更新服务模块 (visualizer.py)：
1. LiveStateStore 内存态版本管理与按需历史切片查询；
2. 15天分块离线历史懒加载 JS 生成；
3. 首屏30天左键动态加载全年的交互式 Canvas K线看板 HTML/JS 生成；
4. 127.0.0.1:8766 多线程热更新 HTTP 服务。
"""

import http.server
import json
import os
import socketserver
import threading
import urllib.parse
import numpy as np
import pandas as pd

from .config import (
    BEIJING_TZ,
    ENABLE_LOCAL_HTTP,
    FRONTEND_POLL_MS,
    HTML_PRELOAD_BARS,
    HTTP_HOST,
    HTTP_PORT,
    INITIAL_CAPITAL_U,
    LAZY_LOAD_CHUNK_BARS,
    OUT_CHUNKS_SUBDIR,
    OUT_HTML_FILE,
    OUT_LIVE_JS_FILE,
    atomic_write_text,
)


CHART_COLS = [
    "ts_1m",
    "candle_period_beijing",
    "mnt_open",
    "mnt_high",
    "mnt_low",
    "mnt_close",
    "mnt_volume",
    "vol_ma20",
    "atr_14",
    "sar_dot",
    "sar_bull",
    "ema_7",
    "boll_mid",
    "ema_28",
    "ma_96_1d",
    "ma_288_3d",
    "boll_up",
    "boll_dn",
    "btc_regime",
    "eth_regime",
    "wave_segment_type",
    "wave_segment_id",
    "is_critical_point",
    "critical_reason",
    "next_bar_up_prob_pct",
    "next_bar_pred_dir",
    "next_bar_confidence",
    "buy_confidence",
    "sell_confidence",
    "buy_conf_detail",
    "sell_conf_detail",
    "cand_signal",
    "timing_pre_buy",
    "timing_pre_sell",
    "is_actual_exec",
    "signal_confidence",
    "trade_tier",
    "trade_engine",
    "trade_action",
    "exit_tag",
    "trade_reason",
    "wave_id",
    "wave_pnl_u",
    "wave_ret_pct",
    "is_losing_wave",
    "exec_price",
    "trade_u",
    "pos_ratio_pct",
    "avg_cost_price",
    "cash_u",
    "total_equity_u",
    "cum_pnl_u",
    "script_pnl_u",
    "coin_price_pnl_u",
    "gross_hold_pnl_u",
    "fees_paid_u",
]


def fast_df_to_records(df: pd.DataFrame) -> list[dict]:
    cols = [c for c in dict.fromkeys(CHART_COLS) if c in df.columns]
    sub = df[cols].copy()
    sub = sub.replace({np.nan: None})
    return sub.to_dict(orient="records")


class LiveStateStore:
    def __init__(self):
        self.lock = threading.Lock()
        self.version = 0
        self.all_records: list[dict] = []
        self.all_ts: np.ndarray = np.array([], dtype=np.int64)
        self.meta_obj: dict = {}
        self.meta_json_bytes: bytes = b"{}"
        self.preload_json_bytes: bytes = b"{}"

    def update(
        self,
        all_records: list[dict],
        summary: dict,
        monthly_rows: list[dict],
        daily_rows: list[dict],
        latest_period_beijing: str,
        source_label: str,
        factor_weights: dict[str, float],
        chunk_manifest: list[dict],
    ) -> tuple[dict, list[dict]]:
        now_bj = pd.Timestamp.now(tz=BEIJING_TZ)
        preload_records = all_records[-HTML_PRELOAD_BARS:] if len(all_records) > HTML_PRELOAD_BARS else all_records
        earliest_all_ts = int(all_records[0]["ts_1m"]) if all_records else 0
        earliest_preload_ts = int(preload_records[0]["ts_1m"]) if preload_records else 0

        with self.lock:
            self.version += 1
            self.all_records = all_records
            self.all_ts = (
                np.array([int(r["ts_1m"]) for r in all_records], dtype=np.int64)
                if all_records
                else np.array([], dtype=np.int64)
            )
            meta_obj = {
                "version": self.version,
                "table": source_label,
                "updated_at_beijing": now_bj.strftime("%Y-%m-%d %H:%M:%S"),
                "latest_period_beijing": latest_period_beijing or "-",
                "total_year_bars": len(all_records),
                "preload_bar_count": len(preload_records),
                "earliest_available_ts": earliest_all_ts,
                "earliest_available_beijing": all_records[0]["candle_period_beijing"] if all_records else "-",
                "earliest_preload_ts": earliest_preload_ts,
                "has_older_history": len(all_records) > len(preload_records),
                "lazy_chunk_bars": LAZY_LOAD_CHUNK_BARS,
                "chunk_manifest": chunk_manifest,
                "summary": summary,
                "monthly": monthly_rows,
                "daily": daily_rows,
                "factor_weights": factor_weights,
            }
            self.meta_obj = meta_obj
            self.meta_json_bytes = json.dumps(meta_obj, ensure_ascii=False).encode("utf-8")
            self.preload_json_bytes = json.dumps(
                {"meta": meta_obj, "records": preload_records}, ensure_ascii=False
            ).encode("utf-8")
            return meta_obj, preload_records

    def query_history_before(self, before_ts: int, limit: int) -> dict:
        with self.lock:
            if len(self.all_ts) == 0:
                return {"records": [], "has_more": False, "earliest_available_ts": 0}
            end_idx = int(np.searchsorted(self.all_ts, before_ts, side="left"))
            if end_idx <= 0:
                return {
                    "records": [],
                    "has_more": False,
                    "earliest_available_ts": int(self.all_ts[0]),
                }
            start_idx = max(0, end_idx - max(1, limit))
            sliced = self.all_records[start_idx:end_idx]
            return {
                "records": sliced,
                "has_more": start_idx > 0,
                "remaining_bars": start_idx,
                "earliest_available_ts": int(self.all_ts[0]),
            }


LIVE_STORE = LiveStateStore()



def write_offline_history_chunks(older_records: list[dict], chunks_dir: str, force_rewrite: bool = False) -> list[dict]:
    os.makedirs(chunks_dir, exist_ok=True)
    manifest = []
    if not older_records:
        return manifest

    total = len(older_records)
    chunk_idx = 0
    for start in range(0, total, LAZY_LOAD_CHUNK_BARS):
        part = older_records[start : start + LAZY_LOAD_CHUNK_BARS]
        if not part:
            continue
        start_ts = int(part[0]["ts_1m"])
        end_ts = int(part[-1]["ts_1m"])
        fname = f"chunk_{chunk_idx:03d}_{start_ts}_{end_ts}.js"
        fpath = os.path.join(chunks_dir, fname)
        if force_rewrite or not (os.path.exists(fpath) and os.path.getsize(fpath) > 64):
            payload = json.dumps({"start_ts": start_ts, "end_ts": end_ts, "records": part}, ensure_ascii=False)
            js_code = (
                f"if (typeof window.__onMntHistoryChunk === 'function') {{\n"
                f"  window.__onMntHistoryChunk({payload});\n"
                f"}}\n"
            )
            atomic_write_text(fpath, js_code)
        manifest.append(
            {
                "file": f"{OUT_CHUNKS_SUBDIR}/{fname}",
                "start_ts": start_ts,
                "end_ts": end_ts,
                "count": len(part),
            }
        )
        chunk_idx += 1
    return manifest


def write_live_html_and_js(preload_records: list[dict], meta_obj: dict, html_path: str, live_js_path: str) -> None:
    payload_obj = {"meta": meta_obj, "records": preload_records}
    payload_json = json.dumps(payload_obj, ensure_ascii=False)

    js_content = (
        f"window.__MNT_LIVE_PAYLOAD__ = {payload_json};\n"
        f"if (typeof window.__onMntLivePayload === 'function') {{ window.__onMntLivePayload(window.__MNT_LIVE_PAYLOAD__); }}\n"
    )
    atomic_write_text(live_js_path, js_content)

    live_js_filename = os.path.basename(live_js_path)
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<title>MNT/USDT 1m Walk-Forward v5 全天候三引擎高频看板</title>
<style>
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    overscroll-behavior: none; touch-action: none; user-select: none;
    background: #0b0e14; color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .topbar {{
    min-height: 54px; box-sizing: border-box; padding: 6px 14px;
    background: #161b26; border-bottom: 1px solid #2d3748;
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; gap: 8px; flex-wrap: wrap;
  }}
  .ma-group {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .ma-chip {{
    border: 1px solid #334155; background: rgba(15, 23, 42, 0.75);
    border-radius: 5px; padding: 3px 7px; font-size: 11.5px; font-weight: 600;
    cursor: pointer; display: inline-flex; align-items: center; gap: 4px;
  }}
  .ma-chip.off {{ opacity: 0.32; border-color: #1e293b; text-decoration: line-through; }}
  .dot-swatch {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
  .live-pill {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
    background: rgba(16, 185, 129, 0.14); border: 1px solid #10b981; color: #6ee7b7;
  }}
  .live-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #10b981; box-shadow: 0 0 8px #10b981; }}
  .live-pill.flash {{ background: rgba(56, 189, 248, 0.28); border-color: #38bdf8; color: #e0f2fe; }}
  .badge-green {{ color: #4ade80; font-weight: 700; border: 1.5px solid #22c55e; border-radius: 4px; padding: 1px 6px; background: rgba(34, 197, 94, 0.14); }}
  .badge-white {{ color: #ffffff; font-weight: 700; border: 2px solid #ffffff; border-radius: 4px; padding: 1px 6px; background: rgba(255, 255, 255, 0.12); }}
  .badge-sell-y {{ color: #facc15; font-weight: 700; border: 1px solid #eab308; border-radius: 4px; padding: 1px 6px; background: rgba(250, 204, 21, 0.12); }}
  .badge-loss {{ color: #ff4d4f; font-weight: 700; border: 2px solid #ff2222; border-radius: 4px; padding: 1px 6px; background: rgba(255, 34, 34, 0.14); }}
  .btn-toggle {{ background: #1e293b; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 4px 9px; font-size: 11.5px; cursor: pointer; font-weight: 600; }}
  .btn-toggle.active {{ background: rgba(255, 255, 255, 0.18); border-color: #ffffff; color: #ffffff; }}
  .btn-toggle.green-on {{ background: rgba(34, 197, 94, 0.18); border-color: #22c55e; color: #86efac; }}
  #wrap {{ position: relative; width: 100vw; height: calc(100vh - 54px); overflow: hidden; touch-action: none; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: crosshair; outline: none; touch-action: none; }}
  #lazyToast {{
    position: fixed; top: 66px; left: 18px; z-index: 96; display: none;
    background: rgba(14, 116, 144, 0.94); border: 1px solid #38bdf8; color: #e0f2fe;
    padding: 6px 12px; border-radius: 6px; font-size: 12px; font-weight: 700;
    box-shadow: 0 6px 18px rgba(0,0,0,0.45);
  }}
  #monthlyPanel {{
    position: fixed; top: 62px; right: 16px; display: none; z-index: 95;
    background: rgba(15, 23, 42, 0.97); border: 1px solid #475569; border-radius: 8px;
    padding: 10px 14px; font-size: 12px; box-shadow: 0 12px 28px rgba(0,0,0,0.65);
    max-height: 82vh; overflow-y: auto; width: 575px; max-width: 95vw;
  }}
  #monthlyPanel table {{ border-collapse: collapse; width: 100%; font-family: monospace; font-size: 11px; }}
  #monthlyPanel th, #monthlyPanel td {{ padding: 4px 5px; text-align: right; border-bottom: 1px solid #1e293b; }}
  #monthlyPanel th:first-child, #monthlyPanel td:first-child {{ text-align: left; }}
  #tooltip {{ position: fixed; pointer-events: none; display: none; max-width: 540px; max-height: 85vh; overflow-y: auto; background: rgba(15, 23, 42, 0.96); border: 1px solid #475569; border-radius: 8px; padding: 10px 12px; font-size: 12px; line-height: 1.45; box-shadow: 0 10px 25px rgba(0,0,0,0.55); z-index: 99; }}
  .dual-conf-box {{ margin-bottom: 8px; padding: 7px 9px; border-radius: 6px; background: #0f172a; border: 1px solid #334155; }}
  .conf-row {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 4px; }}
  .meter-bg {{ flex: 1; height: 7px; background: #1e293b; border-radius: 4px; overflow: hidden; }}
  .meter-fill-buy {{ height: 100%; background: linear-gradient(90deg, #2563eb, #38bdf8); }}
  .meter-fill-sell {{ height: 100%; background: linear-gradient(90deg, #eab308, #fde047); }}
  .banner-green-pre {{ margin-bottom: 6px; padding: 6px 8px; border-radius: 5px; background: rgba(34, 197, 94, 0.16); border: 1.5px solid #22c55e; color: #bbf7d0; font-weight: 700; }}
  .banner-actual-win {{ margin-bottom: 6px; padding: 6px 8px; border-radius: 5px; background: rgba(255, 255, 255, 0.14); border: 1.5px solid #ffffff; color: #ffffff; font-weight: 700; }}
  .banner-actual-loss {{ margin-bottom: 6px; padding: 6px 8px; border-radius: 5px; background: rgba(239, 68, 68, 0.22); border: 2px solid #ff2222; outline: 2px solid #ffffff; color: #fecaca; font-weight: 700; }}
  .banner-cand-win {{ margin-bottom: 6px; padding: 5px 8px; border-radius: 5px; background: rgba(59, 130, 246, 0.16); border: 1px solid #60a5fa; color: #dbeafe; font-weight: 700; }}
  .banner-cand-loss {{ margin-bottom: 6px; padding: 5px 8px; border-radius: 5px; background: rgba(239, 68, 68, 0.18); border: 1.5px solid #ff2222; color: #fecaca; font-weight: 700; }}
  .k {{ color: #94a3b8; }} .v {{ color: #f8fafc; font-weight: 600; }}
</style>
</head>
<body>
<div class="topbar" id="topbar">
  <div class="ma-group">
    <b>MNT 1m (Walk-Forward v5 全天候三引擎)</b>
    <span id="livePill" class="live-pill">
      <span class="live-dot"></span>
      <span id="liveStatusText">实时监听中</span>
    </span>
    <span class="badge-green">绿箭头=择时预警</span>
    <span class="badge-white">白框=三引擎实盘</span>
    <span class="badge-sell-y">无白框=候选观察</span>
    <span class="badge-loss">红边=亏损</span>
    <span style="color:#64748b;">|</span>
    <button class="ma-chip" data-layer="ema_7" style="color:#f97316;"><span class="dot-swatch" style="background:#f97316;"></span>EMA60(1h)</button>
    <button class="ma-chip" data-layer="boll_mid" style="color:#fb923c;"><span class="dot-swatch" style="background:#fb923c;"></span>MA60</button>
    <button class="ma-chip" data-layer="ema_28" style="color:#e879f9;"><span class="dot-swatch" style="background:#e879f9;"></span>EMA240(4h)</button>
    <button class="ma-chip" data-layer="ma_96_1d" style="color:#2dd4bf;"><span class="dot-swatch" style="background:#2dd4bf;"></span>EMA1440(1d)</button>
    <button class="ma-chip" data-layer="boll_band" style="color:#60a5fa;"><span class="dot-swatch" style="background:#60a5fa;"></span>BOLL轨</button>
  </div>
  <div style="display:flex; align-items:center; gap:6px;">
    <button id="monthlyBtn" class="btn-toggle" type="button">📊 365天日度 & 月度</button>
    <button id="timingArrowBtn" class="btn-toggle green-on" type="button">择时绿箭头: 开</button>
    <button id="filterModeBtn" class="btn-toggle" type="button">显示: 全部看涨候选+实盘</button>
    <button id="confLabelBtn" class="btn-toggle active" type="button">箭头置信度: 开</button>
    <span id="info">加载中...</span>
  </div>
</div>
<div id="wrap"><canvas id="c" tabindex="0"></canvas></div>
<div id="lazyToast"></div>
<div id="monthlyPanel"></div>
<div id="tooltip"></div>
<script>
const INITIAL_PAYLOAD = {payload_json};
let DATA = INITIAL_PAYLOAD.records || [];
let META = INITIAL_PAYLOAD.meta || {{ version: 0 }};

const POLL_MS = {FRONTEND_POLL_MS};
const LIVE_JS_FILE = "{live_js_filename}";
const LAZY_CHUNK_BARS = META.lazy_chunk_bars || 21600;

const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const tip = document.getElementById("tooltip");
const lazyToast = document.getElementById("lazyToast");
const monthlyPanel = document.getElementById("monthlyPanel");
const monthlyBtn = document.getElementById("monthlyBtn");
const timingArrowBtn = document.getElementById("timingArrowBtn");
const infoEl = document.getElementById("info");
const livePill = document.getElementById("livePill");
const liveStatusText = document.getElementById("liveStatusText");
const filterModeBtn = document.getElementById("filterModeBtn");
const confLabelBtn = document.getElementById("confLabelBtn");
const topbarEl = document.getElementById("topbar");
const wrapEl = document.getElementById("wrap");

const MIN_BARS = 24;
let viewCount = Math.min(240, Math.max(MIN_BARS, DATA.length));
let viewStart = Math.max(0, DATA.length - viewCount);
let dragging = false, dragX = 0, dragStart = 0;
let filterMode = 0;
let showConfLabel = true;
let showTimingArrow = true;
let showMonthly = false;
let lastMouseX = null;
let lastPlotState = null;

let isFetchingOlder = false;
let noMoreOlderHistory = !Boolean(META.has_older_history);
let pendingStepAfterLoad = 0;

function showToast(msg, autoHideMs = 0) {{
  lazyToast.textContent = msg;
  lazyToast.style.display = "block";
  if (autoHideMs > 0) {{
    setTimeout(() => {{
      if (lazyToast.textContent === msg) lazyToast.style.display = "none";
    }}, autoHideMs);
  }}
}}

function prependOlderRecords(olderRows, desiredPanBars) {{
  if (!Array.isArray(olderRows) || !olderRows.length) {{
    noMoreOlderHistory = true;
    showToast("已到达近一年最早历史起点 (" + (DATA[0]?.candle_period_beijing || "-") + ")", 2200);
    return;
  }}
  const currentEarliestTs = DATA.length ? DATA[0].ts_1m : Infinity;
  const cleanOlder = olderRows.filter(r => r && r.ts_1m < currentEarliestTs);
  if (!cleanOlder.length) {{
    noMoreOlderHistory = true;
    showToast("已到达近一年最早历史起点", 2000);
    return;
  }}
  const addedCount = cleanOlder.length;
  DATA = cleanOlder.concat(DATA);
  viewStart = Math.max(0, viewStart + addedCount - Math.max(0, desiredPanBars));
  if (META.earliest_available_ts && DATA[0].ts_1m <= META.earliest_available_ts) {{
    noMoreOlderHistory = true;
  }}
  clampView();
  draw();
  showToast(`⬅️ 已动态加载更早 ${{addedCount}} 根 1m K线（已载 ${{DATA.length}} / ${{META.total_year_bars || DATA.length}} 根）`, 2200);
}}

window.__onMntHistoryChunk = function(chunkPayload) {{
  isFetchingOlder = false;
  if (!chunkPayload || !Array.isArray(chunkPayload.records)) return;
  prependOlderRecords(chunkPayload.records, pendingStepAfterLoad);
  pendingStepAfterLoad = 0;
}};

async function requestOlderHistory(stepBarsToContinue = 30) {{
  if (isFetchingOlder || !DATA.length) return;
  if (noMoreOlderHistory || (META.earliest_available_ts && DATA[0].ts_1m <= META.earliest_available_ts)) {{
    noMoreOlderHistory = true;
    showToast("已到达近一年最早历史起点 (" + (DATA[0]?.candle_period_beijing || "-") + ")", 1800);
    return;
  }}

  isFetchingOlder = true;
  pendingStepAfterLoad = stepBarsToContinue;
  const earliestTs = DATA[0].ts_1m;
  showToast("⏳ 正在按需加载 1 个月以前的更早 1m 历史 K 线...");

  if (window.location.protocol.startsWith("http")) {{
    try {{
      const resp = await fetch(`/api/history?before_ts=${{earliestTs}}&limit=${{LAZY_CHUNK_BARS}}&t=${{Date.now()}}`, {{ cache: "no-store" }});
      if (resp.ok) {{
        const payload = await resp.json();
        isFetchingOlder = false;
        if (!payload.has_more) noMoreOlderHistory = true;
        prependOlderRecords(payload.records || [], stepBarsToContinue);
        return;
      }}
    }} catch (err) {{}}
  }}

  const manifest = META.chunk_manifest || [];
  let targetChunk = null;
  for (let i = manifest.length - 1; i >= 0; i--) {{
    if (manifest[i].start_ts < earliestTs) {{
      targetChunk = manifest[i];
      break;
    }}
  }}
  if (!targetChunk) {{
    isFetchingOlder = false;
    noMoreOlderHistory = true;
    showToast("已到达最早历史起点", 2000);
    return;
  }}
  const oldTag = document.getElementById("__mnt_hist_chunk_loader");
  if (oldTag) oldTag.remove();
  const s = document.createElement("script");
  s.id = "__mnt_hist_chunk_loader";
  s.src = `${{targetChunk.file}}?t=${{Date.now()}}`;
  s.onerror = () => {{
    isFetchingOlder = false;
    showToast("❌ 历史分块加载失败，请通过 [http://127.0.0.1:8766](http://127.0.0.1:8766) 访问看板", 3000);
  }};
  document.body.appendChild(s);
}}

const LAYERS = {{
  ema_7:     {{ visible: true,  color: "#f97316", width: 1.65, dash: [] }},
  boll_mid:  {{ visible: false, color: "#fb923c", width: 1.30, dash: [] }},
  ema_28:    {{ visible: true,  color: "#e879f9", width: 1.50, dash: [] }},
  ma_96_1d:  {{ visible: true,  color: "#2dd4bf", width: 1.95, dash: [] }},
  boll_band: {{ visible: true,  color: "rgba(96, 165, 250, 0.35)", width: 1.1, dash: [3, 3] }},
}};

document.querySelectorAll(".ma-chip").forEach(btn => {{
  const key = btn.getAttribute("data-layer");
  if (LAYERS[key] && !LAYERS[key].visible) btn.classList.add("off");
  btn.addEventListener("click", () => {{
    if (!LAYERS[key]) return;
    LAYERS[key].visible = !LAYERS[key].visible;
    btn.classList.toggle("off", !LAYERS[key].visible);
    canvas.focus();
    draw();
  }});
}});

timingArrowBtn.addEventListener("click", () => {{
  showTimingArrow = !showTimingArrow;
  timingArrowBtn.textContent = showTimingArrow ? "择时绿箭头: 开" : "择时绿箭头: 关";
  timingArrowBtn.classList.toggle("green-on", showTimingArrow);
  canvas.focus();
  draw();
}});

function renderMonthlyPanel() {{
  const mRows = META.monthly || [];
  const allDaily = META.daily || [];
  const dRows = allDaily.slice().reverse();

  let tot365 = 0, scr365 = 0, coin365 = 0, gross365 = 0, fees365 = 0, winDays = 0, lossDays = 0;
  for (const r of allDaily) {{
    tot365 += (r.day_total_pnl_u || 0);
    scr365 += (r.day_script_pnl_u || 0);
    coin365 += (r.day_coin_pnl_u || 0);
    gross365 += (r.day_gross_hold_u || 0);
    fees365 += (r.day_fees_u || 0);
    if ((r.day_total_pnl_u || 0) > 0) winDays++;
    else if ((r.day_total_pnl_u || 0) < 0) lossDays++;
  }}
  const dayWr = ((winDays / Math.max(1, winDays + lossDays)) * 100).toFixed(1);

  const mTrs = mRows.map(r => {{
    const col = r.pnl_u >= 0 ? "#34d399" : "#f87171";
    const s = r.pnl_u >= 0 ? "+" : "";
    const sc = (r.script_pnl_u ?? 0) >= 0 ? "+" : "";
    const cc = (r.coin_pnl_u ?? 0) >= 0 ? "+" : "";
    return `<tr>
      <td>${{r.month}}</td>
      <td style="color:${{col}};font-weight:700;">${{s}}${{r.pnl_u.toFixed(1)}}</td>
      <td style="color:#60a5fa;">${{sc}}${{(r.script_pnl_u ?? 0).toFixed(1)}}</td>
      <td style="color:#94a3b8;">${{cc}}${{(r.coin_pnl_u ?? 0).toFixed(1)}}</td>
      <td style="color:#cbd5e1;">-${{(r.fees_u ?? 0).toFixed(1)}}</td>
      <td>${{r.end_equity_u.toFixed(0)}}</td>
    </tr>`;
  }}).join("");

  const dTrs = dRows.map(r => {{
    const col = r.day_total_pnl_u >= 0 ? "#34d399" : "#f87171";
    const s = r.day_total_pnl_u >= 0 ? "+" : "";
    const sc = r.day_script_pnl_u >= 0 ? "+" : "";
    const cc = r.day_coin_pnl_u >= 0 ? "+" : "";
    return `<tr>
      <td>${{r.date}}</td>
      <td style="color:${{col}};font-weight:700;">${{s}}${{r.day_total_pnl_u.toFixed(1)}}</td>
      <td style="color:#60a5fa;">${{sc}}${{r.day_script_pnl_u.toFixed(1)}}</td>
      <td style="color:#94a3b8;">${{cc}}${{r.day_coin_pnl_u.toFixed(1)}}</td>
      <td>${{r.end_equity_u.toFixed(0)}}</td>
    </tr>`;
  }}).join("");

  monthlyPanel.innerHTML = `
    <div style="padding:7px 9px;background:#0f172a;border:1px solid #334155;border-radius:6px;margin-bottom:8px;font-family:monospace;line-height:1.5;">
      <div style="font-weight:700;color:#fde047;">🏆 近 365 天（盈利 ${{winDays}} 天 / 亏损 ${{lossDays}} 天 | 交易日胜率 ${{dayWr}}%）</div>
      <div>总净利: <b style="color:${{tot365>=0?'#34d399':'#f87171'}};">${{tot365>=0?'+':''}}${{tot365.toFixed(2)}} U</b> = 脚本择时收益 <b style="color:#60a5fa;">${{scr365>=0?'+':''}}${{scr365.toFixed(2)}} U</b> + 币价涨跌 <b>${{coin365>=0?'+':''}}${{coin365.toFixed(2)}} U</b></div>
      <div style="color:#94a3b8;">交易内账: 捕获波段毛利 ${{gross365>=0?'+':''}}${{gross365.toFixed(2)}} U - 累计手续费 ${{fees365.toFixed(2)}} U</div>
    </div>
    <div style="font-weight:700;margin-bottom:6px;color:#f8fafc;">📊 各月 1m 收益拆分（总净利 = 脚本收益 + 币价涨跌）</div>
    <table>
      <thead><tr style="color:#94a3b8;"><th>月份</th><th>总净利</th><th>脚本收益</th><th>币价涨跌</th><th>手续费</th><th>权益</th></tr></thead>
      <tbody>${{mTrs}}</tbody>
    </table>
    <div style="font-weight:700;margin:10px 0 6px;color:#38bdf8;">📅 近 365 天每日收益全表（共 ${{allDaily.length}} 天，可滚动）</div>
    <table>
      <thead><tr style="color:#94a3b8;"><th>日期</th><th>日总利</th><th>脚本收益</th><th>币价涨跌</th><th>日末权益</th></tr></thead>
      <tbody>${{dTrs}}</tbody>
    </table>
  `;
}}

monthlyBtn.addEventListener("click", () => {{
  showMonthly = !showMonthly;
  monthlyBtn.classList.toggle("active", showMonthly);
  renderMonthlyPanel();
  monthlyPanel.style.display = showMonthly ? "block" : "none";
  canvas.focus();
}});

function updateLiveBadge(flashed) {{
  const per = META.latest_period_beijing || "-";
  const sum = META.summary || {{}};
  const pnl = (sum.cum_pnl_u != null) ? ((sum.cum_pnl_u >= 0 ? "+" : "") + sum.cum_pnl_u.toFixed(1) + "U") : "";
  const scr = (sum.script_pnl_u != null) ? ((sum.script_pnl_u >= 0 ? "+" : "") + sum.script_pnl_u.toFixed(1) + "U") : "";
  const coin = (sum.coin_price_pnl_u != null) ? ((sum.coin_price_pnl_u >= 0 ? "+" : "") + sum.coin_price_pnl_u.toFixed(1) + "U") : "";
  liveStatusText.textContent = `最新: ${{per}} ${{pnl ? "| 365d总 " + pnl : ""}} ${{scr ? "| 脚本 " + scr : ""}} ${{coin ? "| 币价 " + coin : ""}}`;
  renderMonthlyPanel();
  if (flashed) {{
    livePill.classList.add("flash");
    setTimeout(() => livePill.classList.remove("flash"), 1200);
  }}
}}

function applyNewPayload(payload) {{
  if (!payload || !Array.isArray(payload.records) || !payload.meta) return;
  const incomingRows = payload.records;
  const newMeta = payload.meta;
  if (!incomingRows.length) return;

  const oldLastTs = DATA.length ? DATA[DATA.length - 1].ts_1m : null;
  const newLastTs = incomingRows[incomingRows.length - 1].ts_1m;
  const wasAtRightEdge = (viewStart + viewCount) >= (DATA.length - 2);
  const anchorTs = (DATA[viewStart] && DATA[viewStart].ts_1m) ? DATA[viewStart].ts_1m : null;

  const changed = (newMeta.version !== META.version) || (oldLastTs !== newLastTs);
  if (!changed) return;

  const incomingFirstTs = incomingRows[0].ts_1m;
  const olderLoaded = DATA.filter(r => r.ts_1m < incomingFirstTs);
  DATA = olderLoaded.concat(incomingRows);
  META = newMeta;
  if (META.earliest_available_ts && DATA[0].ts_1m > META.earliest_available_ts) {{
    noMoreOlderHistory = false;
  }}

  if (wasAtRightEdge) {{
    viewStart = Math.max(0, DATA.length - viewCount);
  }} else if (anchorTs != null) {{
    const foundIdx = DATA.findIndex(r => r.ts_1m >= anchorTs);
    if (foundIdx >= 0) viewStart = foundIdx;
  }}
  clampView();
  updateLiveBadge(true);
  draw();
}}

window.__onMntLivePayload = applyNewPayload;

async function pollUpdates() {{
  if (window.location.protocol.startsWith("http")) {{
    try {{
      const vResp = await fetch(`/api/version?t=${{Date.now()}}`, {{ cache: "no-store" }});
      if (vResp.ok) {{
        const vMeta = await vResp.json();
        if (vMeta.version !== META.version) {{
          const dResp = await fetch(`/api/data?v=${{vMeta.version}}&t=${{Date.now()}}`, {{ cache: "no-store" }});
          if (dResp.ok) {{
            applyNewPayload(await dResp.json());
          }}
        }}
        return;
      }}
    }} catch (err) {{}}
  }}
  const oldScript = document.getElementById("__mnt_live_js_loader");
  if (oldScript) oldScript.remove();
  const s = document.createElement("script");
  s.id = "__mnt_live_js_loader";
  s.src = `${{LIVE_JS_FILE}}?t=${{Date.now()}}`;
  s.async = true;
  document.body.appendChild(s);
}}

setInterval(pollUpdates, POLL_MS);

filterModeBtn.addEventListener("click", () => {{
  filterMode = (filterMode + 1) % 3;
  const labels = ["显示: 全部看涨候选+实盘", "显示: 仅实际成交(白框)", "显示: 仅亏损波段(红边)"];
  filterModeBtn.textContent = labels[filterMode];
  filterModeBtn.classList.toggle("active", filterMode !== 0);
  canvas.focus();
  draw();
}});

confLabelBtn.addEventListener("click", () => {{
  showConfLabel = !showConfLabel;
  confLabelBtn.textContent = showConfLabel ? "箭头置信度: 开" : "箭头置信度: 关";
  confLabelBtn.classList.toggle("active", showConfLabel);
  canvas.focus();
  draw();
}});

function clampView() {{
  const maxBars = Math.max(MIN_BARS, DATA.length);
  viewCount = Math.max(MIN_BARS, Math.min(maxBars, Math.round(viewCount)));
  const maxStart = Math.max(0, DATA.length - viewCount);
  viewStart = Math.max(0, Math.min(maxStart, Math.round(viewStart)));
}}

function panByBars(deltaBars) {{
  if (!DATA.length) return;
  if (deltaBars < 0 && viewStart === 0 && !noMoreOlderHistory) {{
    requestOlderHistory(Math.abs(deltaBars));
    return;
  }}
  viewStart += deltaBars;
  clampView();
  if (deltaBars < 0 && viewStart === 0 && !noMoreOlderHistory) {{
    showToast("💡 已到当前预载左边界，再按一次 ← 左箭头即可加载更早历史 K 线", 2000);
  }}
  tip.style.display = "none";
  draw();
}}

function zoomAtRatio(factor, anchorRatio) {{
  if (!DATA.length) return;
  const maxBars = Math.max(MIN_BARS, DATA.length);
  const r = Math.max(0, Math.min(1, anchorRatio));
  const anchorBar = viewStart + r * viewCount;
  const nextCount = Math.max(MIN_BARS, Math.min(maxBars, Math.round(viewCount * factor)));
  if (nextCount === viewCount) return;
  viewCount = nextCount;
  viewStart = Math.round(anchorBar - r * viewCount);
  clampView();
  draw();
}}

function resize() {{
  wrapEl.style.height = (window.innerHeight - topbarEl.offsetHeight) + "px";
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}}

function drawGreenPreTimingArrow(cx, ty, isDown, isNextActual) {{
  ctx.save();
  ctx.beginPath();
  if (!isDown) {{
    ctx.moveTo(cx, ty - 10);
    ctx.lineTo(cx - 7.5, ty + 4.2);
    ctx.lineTo(cx + 7.5, ty + 4.2);
  }} else {{
    ctx.moveTo(cx, ty + 10);
    ctx.lineTo(cx - 7.5, ty - 4.2);
    ctx.lineTo(cx + 7.5, ty - 4.2);
  }}
  ctx.closePath();
  ctx.lineJoin = "round";
  if (isNextActual) {{
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 5.4;
    ctx.stroke();
  }}
  ctx.fillStyle = "#22c55e";
  ctx.fill();
  ctx.strokeStyle = isNextActual ? "#0b0e14" : "#dcfce7";
  ctx.lineWidth = isNextActual ? 1.6 : 1.1;
  ctx.stroke();
  ctx.restore();
}}

function drawLayeredTradeArrow(cx, ty, isBuy, isLosing, isActual, confScore) {{
  ctx.save();
  const buildTrianglePath = () => {{
    ctx.beginPath();
    if (isBuy) {{
      ctx.moveTo(cx, ty - 10);
      ctx.lineTo(cx - 7.8, ty + 4.2);
      ctx.lineTo(cx + 7.8, ty + 4.2);
    }} else {{
      ctx.moveTo(cx, ty + 10);
      ctx.lineTo(cx - 7.8, ty - 4.2);
      ctx.lineTo(cx + 7.8, ty - 4.2);
    }}
    ctx.closePath();
    ctx.lineJoin = "round";
  }};

  if (isActual) {{
    buildTrianglePath();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = isLosing ? 8.8 : 5.6;
    ctx.stroke();
    if (!isLosing) {{
      buildTrianglePath();
      ctx.strokeStyle = "#0b0e14";
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }}
  }}
  if (isLosing) {{
    buildTrianglePath();
    ctx.strokeStyle = "#ff2222";
    ctx.lineWidth = 4.4;
    ctx.stroke();
  }}
  buildTrianglePath();
  ctx.globalAlpha = isActual ? 1.0 : 0.76;
  ctx.fillStyle = isBuy ? "#3b82f6" : "#facc15";
  ctx.fill();
  ctx.globalAlpha = 1.0;

  if (!isLosing && !isActual) {{
    ctx.strokeStyle = isBuy ? "rgba(219,234,254,0.72)" : "rgba(254,249,195,0.72)";
    ctx.lineWidth = 1.1;
    ctx.stroke();
  }}
  if (showConfLabel && confScore != null) {{
    ctx.font = isActual ? "bold 10.5px monospace" : "9.5px monospace";
    ctx.textAlign = "center";
    ctx.fillStyle = isActual ? "#ffffff" : (isLosing ? "#fca5a5" : (isBuy ? "#93c5fd" : "#fde047"));
    const labelY = isBuy ? (ty + 15) : (ty - 12);
    ctx.fillText(`${{Math.round(confScore)}}`, cx, labelY);
  }}
  ctx.restore();
}}

function draw() {{
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);
  if (!DATA.length) return;
  clampView();
  const end = Math.min(DATA.length, viewStart + viewCount);
  const slice = DATA.slice(viewStart, end);
  if (!slice.length) return;

  const p0 = slice[0].candle_period_beijing || "";
  const p1 = slice[slice.length - 1].candle_period_beijing || "";
  const totalYear = META.total_year_bars || DATA.length;
  const leftHint = (!noMoreOlderHistory && viewStart === 0) ? " [按←加载更早]" : "";
  infoEl.textContent = `${{p0}} ~ ${{p1}} (已载${{DATA.length}}/${{totalYear}}根)${{leftHint}}`;

  let lo = Infinity, hi = -Infinity;
  const activeKeys = ["ema_7", "boll_mid", "ema_28", "ma_96_1d"].filter(k => LAYERS[k] && LAYERS[k].visible);
  for (const r of slice) {{
    if (r.mnt_low < lo) lo = r.mnt_low;
    if (r.mnt_high > hi) hi = r.mnt_high;
    if (r.sar_dot != null) {{
      if (r.sar_dot < lo) lo = r.sar_dot;
      if (r.sar_dot > hi) hi = r.sar_dot;
    }}
    if (LAYERS.boll_band.visible) {{
      if (r.boll_dn != null && r.boll_dn < lo) lo = r.boll_dn;
      if (r.boll_up != null && r.boll_up > hi) hi = r.boll_up;
    }}
    for (const k of activeKeys) {{
      if (r[k] != null) {{
        if (r[k] < lo) lo = r[k];
        if (r[k] > hi) hi = r[k];
      }}
    }}
  }}
  const padY = 50, plotH = Math.max(60, h - padY * 2), plotW = Math.max(60, w - 84);
  const priceToY = p => padY + (1 - (p - lo) / ((hi - lo) || 1e-9)) * plotH;
  const stepX = plotW / slice.length;
  const bodyW = Math.max(1.5, Math.min(13, stepX * 0.65));
  lastPlotState = {{ lo, hi, padY, plotH, plotW, stepX, bodyW }};

  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1; ctx.fillStyle = "#94a3b8"; ctx.font = "11px monospace";
  for (let g = 0; g <= 5; g++) {{
    const pr = lo + ((hi - lo) * g) / 5;
    const y = priceToY(pr);
    ctx.beginPath(); ctx.moveTo(10, y); ctx.lineTo(plotW + 10, y); ctx.stroke();
    ctx.fillText(pr.toFixed(4), plotW + 16, y + 4);
  }}

  const drawSeriesLine = (key, color, width, dash) => {{
    ctx.save();
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash);
    ctx.beginPath();
    let started = false;
    slice.forEach((r, idx) => {{
      if (r[key] == null) {{ started = false; return; }}
      const cx = 10 + (idx + 0.5) * stepX;
      const cy = priceToY(r[key]);
      if (!started) {{ ctx.moveTo(cx, cy); started = true; }}
      else ctx.lineTo(cx, cy);
    }});
    ctx.stroke();
    ctx.restore();
  }};

  if (LAYERS.boll_band.visible) {{
    drawSeriesLine("boll_up", LAYERS.boll_band.color, LAYERS.boll_band.width, LAYERS.boll_band.dash);
    drawSeriesLine("boll_dn", LAYERS.boll_band.color, LAYERS.boll_band.width, LAYERS.boll_band.dash);
  }}
  for (const k of ["ma_96_1d", "ema_28", "boll_mid", "ema_7"]) {{
    if (LAYERS[k] && LAYERS[k].visible) {{
      drawSeriesLine(k, LAYERS[k].color, LAYERS[k].width, LAYERS[k].dash);
    }}
  }}

  const dotRadius = Math.max(1.8, Math.min(3.3, stepX * 0.22));
  slice.forEach((r, idx) => {{
    const cx = 10 + (idx + 0.5) * stepX;
    const up = r.mnt_close >= r.mnt_open;
    const col = up ? "#10b981" : "#ef4444";
    ctx.strokeStyle = col; ctx.fillStyle = col;
    ctx.beginPath(); ctx.moveTo(cx, priceToY(r.mnt_high)); ctx.lineTo(cx, priceToY(r.mnt_low)); ctx.stroke();
    const yO = priceToY(r.mnt_open), yC = priceToY(r.mnt_close);
    ctx.fillRect(cx - bodyW / 2, Math.min(yO, yC), bodyW, Math.max(1.5, Math.abs(yC - yO)));

    if (r.sar_dot != null) {{
      ctx.fillStyle = r.sar_bull ? "#38bdf8" : "#64748b";
      ctx.beginPath();
      ctx.arc(cx, priceToY(r.sar_dot), dotRadius, 0, Math.PI * 2);
      ctx.fill();
    }}

    const isLoss = Boolean(r.is_losing_wave);
    const isActual = Boolean(r.is_actual_exec);
    const nextRow = (viewStart + idx + 1 < DATA.length) ? DATA[viewStart + idx + 1] : null;
    const nextActual = nextRow ? Boolean(nextRow.is_actual_exec) : false;
    const nextLoss = nextRow ? Boolean(nextRow.is_losing_wave) : false;

    if (showTimingArrow && r.timing_pre_buy) {{
      if (!(filterMode === 1 && !nextActual) && !(filterMode === 2 && !nextLoss)) {{
        const gy = Math.min(padY + plotH + 10, Math.max(padY + 14, priceToY(r.mnt_low) + 17));
        drawGreenPreTimingArrow(cx, gy, false, nextActual);
      }}
    }}
    if (showTimingArrow && r.timing_pre_sell) {{
      if (!(filterMode === 1 && !nextActual) && !(filterMode === 2 && !nextLoss)) {{
        const gy = Math.max(padY - 10, Math.min(padY + plotH - 14, priceToY(r.mnt_high) - 17));
        drawGreenPreTimingArrow(cx, gy, true, nextActual);
      }}
    }}
    if (r.cand_signal === "BUY" || r.cand_signal === "SELL") {{
      if (filterMode === 1 && !isActual) return;
      if (filterMode === 2 && !isLoss) return;
      const isBuy = r.cand_signal === "BUY";
      const dispConf = r.signal_confidence != null ? r.signal_confidence : (isBuy ? r.buy_confidence : r.sell_confidence);
      const ty = isBuy
        ? Math.min(padY + plotH + 10, Math.max(padY + 14, priceToY(r.mnt_low) + 17))
        : Math.max(padY - 10, Math.min(padY + plotH - 14, priceToY(r.mnt_high) - 17));
      drawLayeredTradeArrow(cx, ty, isBuy, isLoss, isActual, dispConf);
    }}
  }});
}}

window.addEventListener("keydown", e => {{
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  const step = Math.max(1, Math.round(viewCount * (e.shiftKey ? 0.5 : 0.15)));
  if (e.key === "ArrowLeft") {{ e.preventDefault(); panByBars(-step); }}
  else if (e.key === "ArrowRight") {{ e.preventDefault(); panByBars(step); }}
  else if (e.key === "ArrowUp" || e.key === "+" || e.key === "=") {{
    e.preventDefault();
    const plotW = Math.max(60, canvas.clientWidth - 84);
    zoomAtRatio(0.82, lastMouseX != null ? (lastMouseX - 10) / plotW : 0.5);
  }} else if (e.key === "ArrowDown" || e.key === "-") {{
    e.preventDefault();
    const plotW = Math.max(60, canvas.clientWidth - 84);
    zoomAtRatio(1.22, lastMouseX != null ? (lastMouseX - 10) / plotW : 0.5);
  }} else if (e.key === "Home") {{
    e.preventDefault();
    if (viewStart === 0 && !noMoreOlderHistory) requestOlderHistory(Math.round(viewCount * 0.5));
    else {{ viewStart = 0; clampView(); draw(); }}
  }} else if (e.key === "End") {{
    e.preventDefault();
    viewStart = Math.max(0, DATA.length - viewCount);
    clampView();
    draw();
  }}
}}, {{ passive: false }});

window.addEventListener("wheel", e => {{
  if ((tip.style.display === "block" && tip.contains(e.target)) || (monthlyPanel.style.display === "block" && monthlyPanel.contains(e.target))) return;
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const plotW = Math.max(60, rect.width - 84);
  if (!e.ctrlKey && Math.abs(e.deltaX) > Math.abs(e.deltaY) && Math.abs(e.deltaX) > 2) {{
    const deltaBars = Math.round((e.deltaX / plotW) * viewCount * 0.4);
    if (deltaBars !== 0) panByBars(deltaBars);
    return;
  }}
  if (e.deltaY === 0) return;
  const ratio = (mx >= 10 && mx <= plotW + 10) ? (mx - 10) / plotW : 0.5;
  const intensity = e.ctrlKey ? Math.min(0.35, Math.abs(e.deltaY) * 0.015) : 0.18;
  zoomAtRatio(e.deltaY < 0 ? (1 - intensity) : (1 + intensity), ratio);
}}, {{ passive: false }});

canvas.addEventListener("mousemove", e => {{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  lastMouseX = mx;
  if (dragging) {{
    const deltaBars = Math.round(((dragX - mx) / Math.max(1, rect.width - 84)) * viewCount);
    if (dragStart + deltaBars < 0 && viewStart === 0 && !noMoreOlderHistory) {{
      dragging = false;
      requestOlderHistory(Math.round(viewCount * 0.3));
      return;
    }}
    viewStart = dragStart + deltaBars;
    clampView();
    draw();
    return;
  }}
  if (!lastPlotState) {{ tip.style.display = "none"; return; }}
  const end = Math.min(DATA.length, viewStart + viewCount);
  const slice = DATA.slice(viewStart, end);
  const {{ lo, hi, padY, plotH, stepX, bodyW }} = lastPlotState;
  const idx = Math.floor((mx - 10) / stepX);
  if (idx >= 0 && idx < slice.length) {{
    const r = slice[idx];
    const cx = 10 + (idx + 0.5) * stepX;
    const priceToY = p => padY + (1 - (p - lo) / ((hi - lo) || 1e-9)) * plotH;
    const yHigh = priceToY(r.mnt_high);
    const yLow = priceToY(r.mnt_low);
    const halfHitW = Math.max(bodyW / 2, 3);
    if (Math.abs(mx - cx) > halfHitW || my < (Math.min(yHigh, yLow) - 2) || my > (Math.max(yHigh, yLow) + 2)) {{
      tip.style.display = "none";
      return;
    }}
    const bConf = r.buy_confidence ?? 0;
    const sConf = r.sell_confidence ?? 0;
    const nConf = r.next_bar_confidence ?? 50;
    const nDir = r.next_bar_pred_dir || "FLAT";

    let topHtml = `
      <div class="dual-conf-box">
        <div style="color:#cbd5e1;font-weight:700;margin-bottom:4px;">🕒 1m 分钟: ${{r.candle_period_beijing || "-"}} | 引擎: <b>${{r.trade_engine || r.wave_segment_type || "-"}}</b></div>
        <div style="color:#38bdf8;font-size:11.5px;margin-bottom:4px;font-family:monospace;">
          🔮 波段预测: <b>${{nDir}}</b> (胜率 <b>${{(r.next_bar_up_prob_pct ?? 50).toFixed(1)}}%</b> | 置信 <b>${{nConf}}</b>) | 事件: <b>${{r.is_critical_point ? r.critical_reason : "非临界点"}}</b>
        </div>
        <div style="color:#6ee7b7;font-size:11.5px;margin-bottom:6px;font-family:monospace;">
          💰 权益: <b>${{(r.total_equity_u ?? 7500).toFixed(1)}} U</b> | 仓位: <b>${{(r.pos_ratio_pct ?? 0).toFixed(1)}}%</b> | 脚本收益: <b>${{(r.script_pnl_u ?? 0).toFixed(1)}} U</b> | 币价收益: <b>${{(r.coin_price_pnl_u ?? 0).toFixed(1)}} U</b>
        </div>
        <div class="conf-row">
          <span style="color:#60a5fa;font-weight:700;width:98px;">▲ 买入置信度: ${{bConf}}</span>
          <div class="meter-bg"><div class="meter-fill-buy" style="width:${{bConf}}%;"></div></div>
        </div>
        <div style="color:#93c5fd;font-size:11px;margin-bottom:6px;">${{r.buy_conf_detail || "-"}}</div>
        <div class="conf-row">
          <span style="color:#fde047;font-weight:700;width:98px;">▼ 卖出置信度: ${{sConf}}</span>
          <div class="meter-bg"><div class="meter-fill-sell" style="width:${{sConf}}%;"></div></div>
        </div>
        <div style="color:#fef08a;font-size:11px;">${{r.sell_conf_detail || "-"}}</div>
      </div>
    `;
    if (r.timing_pre_buy) topHtml += `<div class="banner-green-pre">🟢 [绿箭头·买入前择时预警] 下一分钟进入实盘买入</div>`;
    if (r.timing_pre_sell) topHtml += `<div class="banner-green-pre">🟢 [绿箭头·卖出前择时预警] 下一分钟触发锁利/风控出场</div>`;
    if (r.cand_signal === "BUY" || r.cand_signal === "SELL") {{
      const sign = (r.wave_pnl_u || 0) >= 0 ? "+" : "";
      const isAct = Boolean(r.is_actual_exec);
      const isLoss = Boolean(r.is_losing_wave);
      const amtAbs = Math.abs(r.trade_u || 0).toFixed(1);
      const dirTxt = r.cand_signal === "BUY" ? `买入 ${{amtAbs}}U [${{r.trade_engine || "-"}}] [${{r.trade_engine || "-"}}]` : `卖出 ${{amtAbs}}U [${{r.exit_tag || "-"}}]`;
      if (isAct && !isLoss) topHtml += `<div class="banner-actual-win">⬜ [实盘盈利·白框] #${{r.wave_id}} (${{dirTxt}}): ${{sign}}${{r.wave_pnl_u}} U (${{sign}}${{r.wave_ret_pct}}%)</div>`;
      else if (isAct && isLoss) topHtml += `<div class="banner-actual-loss">⬜+🔴 [风控止损·外白内红] #${{r.wave_id}} (${{dirTxt}}): ${{sign}}${{r.wave_pnl_u}} U (${{sign}}${{r.wave_ret_pct}}%)</div>`;
      else if (!isAct && !isLoss) topHtml += `<div class="banner-cand-win">🔹 [候选观察·无白框] #${{r.wave_id}}: ${{sign}}${{r.wave_pnl_u}} U (${{sign}}${{r.wave_ret_pct}}%)</div>`;
      else topHtml += `<div class="banner-cand-loss">🔴 [候选观察亏损·无白框] #${{r.wave_id}}: ${{sign}}${{r.wave_pnl_u}} U (${{sign}}${{r.wave_ret_pct}}%)</div>`;
    }}
    const rowsHtml = Object.entries(r)
      .filter(([k]) => !["buy_conf_detail", "sell_conf_detail"].includes(k))
      .map(([k, v]) => `<div><span class="k">${{k}}:</span> <span class="v">${{v}}</span></div>`)
      .join("");
    tip.innerHTML = topHtml + rowsHtml;
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 555, e.clientX + 14) + "px";
    tip.style.top = Math.min(window.innerHeight - tip.offsetHeight - 12, Math.max(12, e.clientY + 14)) + "px";
  }} else {{
    tip.style.display = "none";
  }}
}});

canvas.addEventListener("mousedown", e => {{
  canvas.focus();
  dragging = true;
  dragX = e.clientX - canvas.getBoundingClientRect().left;
  dragStart = viewStart;
}});
window.addEventListener("mouseup", () => {{ dragging = false; }});
canvas.addEventListener("mouseleave", () => {{ lastMouseX = null; tip.style.display = "none"; }});
window.addEventListener("resize", resize);

updateLiveBadge(false);
resize();
canvas.focus();
</script>
</body>
</html>"""
    atomic_write_text(html_path, html_doc)


class LiveChartHttpHandler(http.server.BaseHTTPRequestHandler):
    html_file_path = ""

    def log_message(self, format, *args):
        return

    def _send_bytes(self, data: bytes, content_type: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path_only = parsed.path
        if path_only in ("/", "/index.html", f"/{OUT_HTML_FILE}"):
            try:
                with open(self.html_file_path, "rb") as f:
                    self._send_bytes(f.read(), "text/html; charset=utf-8")
            except FileNotFoundError:
                self.send_error(404, "HTML not ready")
        elif path_only == "/api/version":
            with LIVE_STORE.lock:
                body = LIVE_STORE.meta_json_bytes
            self._send_bytes(body, "application/json; charset=utf-8")
        elif path_only == "/api/data":
            with LIVE_STORE.lock:
                body = LIVE_STORE.preload_json_bytes
            self._send_bytes(body, "application/json; charset=utf-8")
        elif path_only == "/api/history":
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                before_ts = int(qs.get("before_ts", ["0"])[0])
                limit = min(100000, max(100, int(qs.get("limit", [str(LAZY_LOAD_CHUNK_BARS)])[0])))
            except ValueError:
                self.send_error(400, "Bad query params")
                return
            res_obj = LIVE_STORE.query_history_before(before_ts, limit)
            body = json.dumps(res_obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8")
        elif path_only == f"/{OUT_LIVE_JS_FILE}":
            js_path = os.path.join(os.path.dirname(self.html_file_path), OUT_LIVE_JS_FILE)
            if os.path.exists(js_path):
                with open(js_path, "rb") as f:
                    self._send_bytes(f.read(), "application/javascript; charset=utf-8")
            else:
                self.send_error(404, "Live JS not found")
        elif path_only.startswith(f"/{OUT_CHUNKS_SUBDIR}/") and path_only.endswith(".js"):
            rel_name = os.path.basename(path_only)
            chunk_path = os.path.join(os.path.dirname(self.html_file_path), OUT_CHUNKS_SUBDIR, rel_name)
            if os.path.exists(chunk_path):
                with open(chunk_path, "rb") as f:
                    self._send_bytes(f.read(), "application/javascript; charset=utf-8")
            else:
                self.send_error(404, "Chunk JS not found")
        else:
            self.send_error(404, "Not Found")


class ReusableThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_background_http_server(html_path: str) -> str | None:
    if not ENABLE_LOCAL_HTTP:
        return None
    LiveChartHttpHandler.html_file_path = os.path.abspath(html_path)
    for p in range(HTTP_PORT, HTTP_PORT + 15):
        try:
            httpd = ReusableThreadingTCPServer((HTTP_HOST, p), LiveChartHttpHandler)
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            return f"http://{HTTP_HOST}:{p}"
        except OSError:
            continue
    return None



def publish_visualization(
    sim_df: pd.DataFrame,
    daily_rows: list[dict],
    monthly_rows: list[dict],
    factor_weights: dict[str, float],
    out_html_path: str,
    out_js_path: str,
    source_label: str,
    force_rewrite_chunks: bool = False,
) -> None:
    """将回测结果一键发布至内存热更新仓库、历史懒加载分块与 HTML/JS 看板文件。"""
    last_row = sim_df.iloc[-1]
    eq = sim_df["total_equity_u"].to_numpy(dtype=float)
    mdd_pct = round(float(((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)).min() * 100.0), 2)
    summary = {
        "cand_wave_total": sim_df.attrs.get("cand_wave_total", 0),
        "cand_win_rate": sim_df.attrs.get("cand_win_rate", 0.0),
        "actual_buy_count": sim_df.attrs.get("actual_buy_count", 0),
        "actual_sell_count": sim_df.attrs.get("actual_sell_count", 0),
        "actual_win_rate": sim_df.attrs.get("actual_win_rate", 0.0),
        "mdd_pct": mdd_pct,
        "cum_pnl_u": float(last_row["cum_pnl_u"]),
        "script_pnl_u": float(last_row["script_pnl_u"]),
        "coin_price_pnl_u": float(last_row["coin_price_pnl_u"]),
        "gross_hold_pnl_u": float(last_row["gross_hold_pnl_u"]),
        "fees_paid_u": float(last_row["fees_paid_u"]),
        "latest_cash_u": float(last_row["cash_u"]),
        "latest_pos_ratio_pct": float(last_row["pos_ratio_pct"]),
        "min_cash_seen": sim_df.attrs.get("min_cash_seen", INITIAL_CAPITAL_U),
        "latest_close": float(last_row["mnt_close"]),
        "latest_buy_conf": int(last_row["buy_confidence"]),
        "latest_sell_conf": int(last_row["sell_confidence"]),
        "latest_next_bar_dir": str(last_row["next_bar_pred_dir"]),
        "latest_next_bar_conf": int(last_row["next_bar_confidence"]),
    }

    all_records = fast_df_to_records(sim_df)
    older_records = all_records[:-HTML_PRELOAD_BARS] if len(all_records) > HTML_PRELOAD_BARS else []
    chunks_dir = os.path.join(os.path.dirname(os.path.abspath(out_html_path)), OUT_CHUNKS_SUBDIR)
    chunk_manifest = write_offline_history_chunks(older_records, chunks_dir, force_rewrite=force_rewrite_chunks)

    meta_obj, preload_records = LIVE_STORE.update(
        all_records,
        summary,
        monthly_rows,
        daily_rows,
        str(last_row["candle_period_beijing"]),
        source_label,
        factor_weights,
        chunk_manifest,
    )
    write_live_html_and_js(preload_records, meta_obj, out_html_path, out_js_path)
