# 多因子选股与回测（A 股 · 掘金量化）

基于 [掘金量化（GoldMiner）](https://www.myquant.cn/) `gm.api` 的 A 股多因子选股与回测研究代码，覆盖「取数 → 因子计算 → 单因子 IC 检验 → 因子分层回测 → 排序法选股 → 组合回测」完整链路。

## 目录结构

| 文件 | 作用 |
| --- | --- |
| `数据获取.py` | 掘金取数：量价 + 市值，对齐成宽表 `aligned_data.csv` |
| `因子值以及收益率计算.py` | 计算因子值与未来收益率 |
| `因子构造函数大全.py` | 常用因子构造函数集合 |
| `single_factor_ic.py` | 单因子 IC / ICIR 检验 |
| `因子分层回测.py` | 按因子分层做分组回测 |
| `排序法选股.py` | 名次之和法多因子选股 |
| `回测.py` | 组合回测与绩效评估 |

## 环境依赖

- Python 3.x
- `gm`（掘金量化 SDK）
- `numpy`、`pandas`、`matplotlib`

## 使用前提

1. 安装并登录 [掘金量化终端](https://www.myquant.cn/)，保持终端打开（取数走网络请求）。
2. 在掘金「用户 - 密钥管理」中复制你的 token，通过环境变量传入，**不要硬编码到代码里**：

   ```bash
   # Windows（PowerShell）
   $env:GM_TOKEN = "你的token"

   # macOS / Linux
   export GM_TOKEN="你的token"
   ```

3. 运行顺序：先 `python 数据获取.py` 取数，再依次运行因子计算与回测脚本。

## 说明

- 运行产生的数据与结果（`factor_result/`、`ic_result/`、`backtest_result/`、`selection_result/`、`分层回测结果/` 等）默认不入库。
- 本仓库仅供学习研究，不构成投资建议。
