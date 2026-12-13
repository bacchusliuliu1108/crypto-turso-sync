"""
MNT/USDT 1m 全天候三引擎量化系统（模块化架构 v5.2）
模块划分：
- config.py            : 全局参数配置与原子文件读写工具
- kline_storage.py     : 存量 K 线本地读取、标准化、断点存盘与初始全量拉取模块
- kline_incremental.py : 增量补齐 K 线模块（原生轻量REST直拉，代理/直连自动回退，断网秒级降级）
- features.py          : 多周期技术指标与 8 维顺势动量特征工程模块
- model_trainer.py     : Walk-Forward 滚动模型训练与 JSON 权重持久化模块
- model_loader.py      : 模型读取、有效期校验与毫秒级样本外推理打分模块
- strategy_engine.py   : 全天候三引擎回测执行、双账本归因与买卖点审计 CSV 导出模块
- visualizer.py        : 首屏30天懒加载交互看板生成与本地热更新 HTTP 服务模块
"""

__version__ = "5.2.0"
