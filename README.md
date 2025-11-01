# 公主连结 深域作弊检测工具

这是一个用于《公主连结》（Princess Connect）深域/天赋数据的异常检测与可视化工具。项目通过从 SQLite 数据库读取玩家数据，对目标指标（如 `pk_total_exp`、各类型天赋值）进行可视化与多方法异常检测（z-score、IQR、kNN、LOF、IsolationForest、残差回归等），并将检测结果保存为 CSV 与 PNG 以便人工排查。

主要特点
- 交互式命令行（轻量，方便快速探索）
- 多种异常检测方法，可按需选择
- 支持只检测「偏大异常」（关注作弊/异常提升）或「偏小异常」（可能代表流失）
- 将结果输出到 `output/` 目录（CSV + PNG）
- 扩展性：`analysis/` 目录下每个 Python 模块代表一种检测实现，主程序动态加载

注意：本工具用于数据分析与检测辅助，不包含任何攻击性/作弊实施代码。仅用于研究、风控与数据验证。

---

## 目录结构（关键信息）
```
.
├─ mian.py               # 命令行入口（交互式）
├─ util.py               # 数据读取、可视化与异常检测主流程
├─ common.py             # 枚举与默认常量
├─ analysis/             # 各种异常检测实现（插件式）
│   ├─ zscore.py
│   ├─ iqr.py
│   ├─ knn.py
│   ├─ lof.py
│   ├─ residual.py
│   └─ isolation_forest.py
├─ visualization/        # 绘图工具
└─ README.md
```

---

## 快速开始

建议使用 Python 3.8+ 的虚拟环境。

1. 安装（示例）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib sqlmodel sqlalchemy aiosqlite
```

如果你的环境中已有数据库驱动或不同的 ORM，请按项目实际依赖调整。

2. 准备数据库

把你的 SQLite 数据库放在项目可访问的位置（默认 `./20251101.db`），或在运行时通过 `--db-path` 指定。

3. 运行（交互式）

```powershell
python mian.py
```

进入交互后，你可以输入命令：

- 可视化：
  可视化 <target> <show_type> <x_log> <y_log>
  - 示例：`可视化 pk_total_exp trend n n`（按 total_power 分箱绘制 pk_total_exp 的中位数/95分位）

- 异常检测：
  异常 <target> <method> <threshold> [direction]
  - 示例（默认检测偏大异常）：`异常 pk_total_exp residual 3.0`
  - 示例（检测偏小异常，用于玩家退坑场景）：`异常 pk_total_exp zscore 3.0 low`
  - 参数说明：
    - `target`：可为 `pk_total_exp, fire_talent, water_talent, wind_talent, light_talent, dark_talent` 等
    - `method`：可为 `zscore, iqr, knn, lof, residual, isolation_forest`
    - `threshold`：z-score 或方法对应的阈值（某些方法忽略该值）
    - `direction`：`high`（仅检测偏大异常，默认），`low`（仅检测偏小异常），`both`（两端）

检测完成后，结果 CSV 和 PNG 会写入 `output/`：文件名格式如 `pk_total_exp vs total_power_anomalies_residual.csv`。
---

## 分析方法说明（简要）
- zscore（按组 z-score）：对每组（目前实现会创建临时分组）计算 z-score，超过阈值标记为异常
- iqr：基于 IQR 的上下界标记异常（非参数方法）
- knn：基于 kNN 距离（k-distance）检测孤立点
- lof：Local Outlier Factor
- isolation_forest：IsolationForest
- residual：在 log-log 空间拟合（RANSAC 或 LinearRegression）并用残差的 z-score 进行检测；若 RANSAC 失败会自动回退到普通线性回归

这些方法都放在 `analysis/` 下作为独立模块。要添加新方法，只需在 `analysis/` 下新增模块并实现相应接口，主流程会自动加载。

---

## 输出
- CSV：每种方法会在 `output/` 生成 `*_anomalies_<method>.csv`，包含 `viewer_id`, `total_power`, 目标列（如 `pk_total_exp`）和诊断列（如 `residual`, `zscore` 等）
- PNG：每种方法会保存一张标注了异常点的散点/hexbin 图，方便人工复核

---

## 调试与常见问题
- 如果看到 RANSAC 找不到共识集的错误，程序会打印警告并回退到普通线性回归以保证流程不中断。你可以在 `analysis/residual.py` 中调整 RANSAC 参数（`min_samples`, `max_trials`）以获取更鲁棒的拟合。
- 在无显示（headless）服务器上运行时，Matplotlib 的 `plt.show()` 可能会阻塞或报错。建议在入口处设置后端：
  ```python
  import matplotlib
  matplotlib.use('Agg')
  ```
- 如果出现 `ModuleNotFoundError: 'analysis' is not a package`，请确保 `analysis/__init__.py` 文件存在（本仓库已创建）。

---

## 扩展与贡献
- 要添加新的分析方法，请在 `analysis/` 下创建新模块，参考已有模块的接口：
  - grouped 标记型：`grouped_z_flags(df, group_col, val_col, ...)` 或 `grouped_iqr_flags(...)`
  - compute_* 风格：`compute_knn_kdist(features, ...)`, `compute_lof(...)`, `compute_isolation_forest(...)`
  - residual 风格：`loglog_residual(df, xcol, ycol)` 返回 `(residual_array, model)`

主流程有一份适配器逻辑，会尝试识别模块暴露的函数并作相应调用。