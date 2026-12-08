# 多币种 K 线（OHLCV）自动上云与 Turso 查询技术文档

本仓库用于自动拉取多个加密货币（默认 ETH/USDT、BTC/USDT，可自由扩展）的 1d、1h、15m 已收盘 K 线数据，并通过 GitHub Actions 每 15 分钟增量写入 Turso（libSQL）云数据库。

---

## 一、 Turso CLI 安装、建库与 Token 管理速查

### 1. 安装与登录（macOS）
- 安装 CLI：`brew install tursodatabase/tap/turso`
- 登录账号：`turso auth login`

### 2. 创建数据库与查看地址
- 创建数据库：`turso db create eth-sniffer`
- 查看详情与 URL：`turso db show eth-sniffer`（将 libsql:// 替换为 https:// 即可用于 Python HTTP 连接）
- 查看所有数据库：`turso db list`

### 3. 生成与吊销 Token
- 生成读写 Token：`turso db tokens create eth-sniffer`
- 吊销旧 Token（泄露时使用）：`turso db tokens invalidate eth-sniffer`

---

## 二、 如何查看与查询云端 K 线数据

### 方式 1：Turso 命令行交互式 SQL Shell
终端执行：`turso db shell eth-sniffer`

1. 查看各币种、各周期总条数及起止 UTC 时间：
```sql
SELECT symbol, timeframe, COUNT(*) AS row_count,
       strftime("%Y-%m-%d %H:%M:%S", MIN(timestamp) / 1000, "unixepoch") AS start_utc,
       strftime("%Y-%m-%d %H:%M:%S", MAX(timestamp) / 1000, "unixepoch") AS end_utc
FROM eth_ohlcv
GROUP BY symbol, timeframe
ORDER BY symbol, timeframe;
```

2. 查看某个币种（如 ETH/USDT）15m 周期最新收盘的 10 根 K 线：
```sql
SELECT symbol, timeframe,
       strftime("%Y-%m-%d %H:%M:%S", timestamp / 1000, "unixepoch") AS time_utc,
       open, high, low, close, volume
FROM eth_ohlcv
WHERE symbol = "ETH/USDT" AND timeframe = "15m"
ORDER BY timestamp DESC
LIMIT 10;
```

3. 退出 Shell：输入 `.quit`

### 方式 2：Turso 网页可视化查看
打开 https://app.turso.tech/ -> 点击 `eth-sniffer` -> 点击 **Data / Studio** 页签直接浏览表格。

### 方式 3：本地运行 Python 体检脚本（自动检测断档）
```bash
export TURSO_DATABASE_URL="[https://eth-sniffer-bacchusliuliu1108.aws-eu-west-1.turso.io](https://eth-sniffer-bacchusliuliu1108.aws-eu-west-1.turso.io)"
export TURSO_AUTH_TOKEN="你的_TURSO_TOKEN"
python3 check_crypto_turso.py
```

---

## 三、 如何新增监控的币种？

打开 `.github/workflows/sync-crypto-turso.yml`，修改 `SYMBOLS` 环境变量并提交推送即可（用英文逗号分隔）：
`SYMBOLS: "ETH/USDT,BTC/USDT,SOL/USDT,MNT/USDT"`

---

## 四、 技术文档推荐存放平台（支持一键复制 Markdown）

1. **GitHub 仓库首页（当前 README.md）**：打开仓库即自动渲染排版。
2. **飞书云文档 / Notion / 语雀**：全选复制本 README.md 的源码文本，粘贴进空白文档页面即可一键自动排版成型。
