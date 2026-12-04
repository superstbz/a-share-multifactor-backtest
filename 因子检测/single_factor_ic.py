# -*- coding: utf-8 -*-
"""
单因子 IC 检测程序
==================
功能：给定「因子的多期截面数据」+「同一批股票同期的收益率截面数据」，
      计算因子与未来收益之间的 IC（信息系数）、ICIR、t 值。

【数据格式】两份文件都必须是 wide 宽表（UTF-8 CSV）：
    - 第一列是日期（列名任意，如 date / trade_date）；
    - 其余每一列是一只股票，列名就是股票代码（如 SHSE.600000）；
    - 单元格 = 该股票在该日期的数值。
  因子文件：值 = 因子值（如 ROC60 的 60 日涨跌幅）。
  收益文件：值 = 当日收益率（0.01 表示 +1%）。

【用法】改下方【配置区】的路径 / 起止时间 / 持有期，然后直接运行：
    python single_factor_ic.py
  也支持命令行临时覆盖（不改配置区也能试）：
    python single_factor_ic.py --factor ROC60_wide.csv --ret ret_1d_wide.csv --start 2021-04-06 --end 2023-12-29 --periods 1 5 20

【核心概念】
    IC_t       = 第 t 期截面上，corr(因子值_t, 未来收益_t) —— 衡量单期「因子→收益」的排序能力。
    IC 均值     = 各期 IC 的算术平均，符号代表因子方向（>0 正向因子，<0 反向因子），绝对值越大预测力越强。
    ICIR       = mean(IC) / std(IC) —— 衡量 IC 的稳定性（收益/波动，越高越稳）。
    t 值        = ICIR * sqrt(N) —— 检验「IC 是否显著不为 0」，|t|>2 可认为显著。
    t 值(NW)   = Newey-West 调整 t 值 —— 校正 IC 序列的自相关（日频采样 + 长持有期会重叠、使 t 值虚高），持有期较长时应以它为准。
    rank IC    = Spearman 相关，只看排序、抗极端值；Pearson IC = 普通线性相关。两者都会输出。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 项目根目录的共用归档模块：写结果前把旧结果移入 结果归档/，换参数重跑不丢失
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from 结果归档 import archive_outputs, make_tag  # noqa: E402


# 注意：matplotlib 仅用于画图，已改为惰性导入（见 setup_chinese_font / _plot）。
# 未安装 matplotlib 时，用 --no-plot 也能正常跑核心 IC 检测。

# ============================================================
# 【配置区】—— 一般只改这里即可
# ============================================================

BASE_DIR = Path(__file__).resolve().parent  # 程序所在目录，文件默认从这里读

# 1) 输入文件（放同目录写文件名即可；也可写绝对路径）
FACTOR_FILE = "../因子构造/factor_result/26日指数移动均线_wide.csv"     # 因子宽表：date + 股票，值=因子值（换成你要测的因子文件名即可）
RETURN_FILE = "../因子构造/factor_result/ret_1d_wide.csv"  # 收益率宽表：date + 股票，值=当日收益率

# 2) 检测区间（写 "YYYY-MM-DD" 字符串；None 表示不限、测全区间）
START_DATE = "2022-01-04"   # 检测起点（例 "2022-01-04"；不限则写 None）
END_DATE = "2023-12-29"     # 检测终点（例 "2023-12-29"；不限则写 None）

# 3) 未来持有期（交易日）。想测几个写几个，例如 [1, 5, 20, 60]
FORWARD_PERIODS = [5,30,60,90,120,150]

# 4) IC 口径：pearson=普通IC，spearman=rank IC
IC_METHODS = ["pearson", "spearman"]

# 5) 采样步长：每 N 个交易日取一个截面。日频因子取 1；想减少相邻截面重叠可设成持有期大小
SAMPLE_STEP = 1

# 6) 输出
OUTPUT_DIR = "ic_result"  # 结果输出子目录（相对程序所在目录）
SAVE_CSV = True            # 是否导出逐期 IC 序列 + 汇总表
PLOT = True                # 是否画图

# ============================================================
# 核心函数
# ============================================================


def load_wide(path: str) -> pd.DataFrame:
    """读取 wide 宽表：第一列作为日期索引，其余列为股票，全部转成数值。

    Args:
        path: CSV 文件路径。

    Returns:
        DataFrame，index=日期(DatetimeIndex，升序)，columns=股票代码，值=数值。
    """
    df = pd.read_csv(path, encoding="utf-8-sig")  # utf-8-sig 自动去掉 BOM
    date_col = df.columns[0]                      # 宽表约定：第一列是日期
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")  # 非数值一律转 NaN
    return df


def compute_forward_return(ret: pd.DataFrame, period: int) -> pd.DataFrame:
    """由日收益率宽表计算「未来 period 个交易日」的累计收益率。

    原理：先把简单收益转成对数收益（可加），再借助累加和求未来区间和：
        future_ret[t] = cumlog[t+period] - cumlog[t]
                      = 未来第 1~period 天的对数收益之和（不含今天）。
    最后 expm1 还原成简单收益率。

    Args:
        ret: 日收益率宽表（index=日期升序，columns=股票）。
        period: 持有期（未来交易日数）。

    Returns:
        与 ret 同形状的 DataFrame，末段未来数据不足处为 NaN。
    """
    log_ret = np.log1p(ret.clip(lower=-0.9999))       # 防 log1p(-1) 得 -inf
    cumlog = log_ret.cumsum()
    fwd_log = cumlog.shift(-period) - cumlog          # 未来 period 期对数收益之和
    return np.expm1(fwd_log)


def ic_series(factor: pd.DataFrame, fwd_ret: pd.DataFrame, method: str) -> pd.Series:
    """逐期（逐行）计算因子与未来收益的截面相关系数，得到 IC 时间序列。

    Args:
        factor: 因子宽表，index 与 fwd_ret 对齐。
        fwd_ret: 未来收益宽表，index 与 factor 对齐。
        method: 'pearson' 或 'spearman'。

    Returns:
        Series，index=日期，值=当期 IC（无法计算的截面为 NaN）。

    说明：pandas 的 corrwith(method='spearman') 需要依赖 scipy（scipy.stats.spearmanr）。
    为避免额外依赖，这里对每个截面先做排名（rank），再用 pearson 相关 ——
    数学上 spearman 相关 == rank 后的 pearson 相关，结果等价且零依赖。
    """
    if method == "spearman":
        factor = factor.rank(axis=1)      # 每个截面内排名（ties 取平均秩）
        fwd_ret = fwd_ret.rank(axis=1)
        method = "pearson"
    return factor.corrwith(fwd_ret, axis=1, method=method)


def newey_west_t(ic: pd.Series, max_lag: int | None = None) -> float:
    """Newey-West(HAC) 调整后的 t 值，校正 IC 序列的自相关。

    普通 t 值假设 IC 各期独立；但「日频采样 + 长持有期」时相邻截面未来收益高度重叠，
    IC 序列强自相关 → 有效样本数远小于 N → 普通 t 值会显著虚高（假显著）。
    本函数用 Bartlett 核估计长期方差，得到更稳健的 t 值。

    Args:
        ic: IC 序列。
        max_lag: 最大滞后阶数，默认按 Bartlett 规则 4*(N/100)^(2/9)。

    Returns:
        Newey-West 调整后的 t 值。
    """
    x = ic.dropna().to_numpy(dtype=float)
    n = x.size
    if n < 3:
        return float("nan")
    if max_lag is None:
        max_lag = int(4 * (n / 100) ** (2 / 9))
    max_lag = min(max_lag, n - 1)
    mean = x.mean()
    dev = x - mean
    var = (dev * dev).sum() / n                       # gamma(0)
    for lag in range(1, max_lag + 1):
        gamma_l = (dev[:-lag] * dev[lag:]).sum() / n  # 自协方差
        w = 1 - lag / (max_lag + 1)                   # Bartlett 核权重
        var += 2 * w * gamma_l
    var = max(var, 0.0)
    se = np.sqrt(var / n)
    return float(mean / se) if se > 0 else float("nan")


def ic_summary(ic: pd.Series, max_lag: int | None = None) -> dict[str, float]:
    """对一条 IC 序列做统计汇总。

    Args:
        ic: 已剔除 NaN 的 IC 序列。
        max_lag: Newey-West 最大滞后阶数；None 时按 Bartlett 规则自动选择。

    Returns:
        含 n / mean / std / icir / t / t_nw / pos_ratio 的字典。
    """
    ic = ic.dropna()
    n = int(ic.size)
    mean = float(ic.mean())
    std = float(ic.std(ddof=1))          # 样本标准差
    icir = mean / std if std > 0 else float("nan")
    t = icir * np.sqrt(n)                # t = mean/(std/sqrt(n)) = ICIR*sqrt(n)
    t_nw = newey_west_t(ic, max_lag=max_lag)  # 自相关校正后的 t 值
    pos_ratio = float((ic > 0).mean())   # IC>0 的占比
    return {"n": n, "mean": mean, "std": std, "icir": icir,
            "t": t, "t_nw": t_nw, "pos_ratio": pos_ratio}


def setup_chinese_font() -> bool:
    """配置 matplotlib 中文字体（跨平台候选），返回是否找到可用中文字体。"""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = ["Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC", "Noto Sans CJK SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = "sans-serif"   # 必须显式指定 family，否则 serif 下候选列表失效
    hit = next((f for f in candidates if f in available), None)
    if hit:
        plt.rcParams["font.sans-serif"] = [hit] + candidates
        plt.rcParams["axes.unicode_minus"] = False
        return True
    return False


def run(
    factor_file: str,
    return_file: str,
    start: str | None,
    end: str | None,
    periods: list[int],
    methods: list[str],
    sample_step: int,
    output_dir: str,
    save_csv: bool,
    plot: bool,
) -> None:
    """主流程：读数据 → 算未来收益 → 逐期求 IC → 汇总输出。"""
    factor_path = Path(factor_file)
    return_path = Path(return_file)
    if not factor_path.is_absolute():
        factor_path = BASE_DIR / factor_path
    if not return_path.is_absolute():
        return_path = BASE_DIR / return_path
    if not factor_path.exists():
        raise FileNotFoundError(f"因子文件不存在: {factor_path}")
    if not return_path.exists():
        raise FileNotFoundError(
            f"收益文件不存在: {return_path}\n"
            "请准备一份「收益率宽表」(date + 股票，值=当日收益率)，"
            "放到同目录并改 RETURN_FILE，或用 --ret 指定。"
        )

    factor = load_wide(str(factor_path))
    ret = load_wide(str(return_path))

    # 股票池对齐：取因子与收益都有的股票
    common_cols = factor.columns.intersection(ret.columns)
    if common_cols.empty:
        raise ValueError(
            "因子文件与收益文件没有共同的股票代码，请检查股票池是否一致。\n"
            f"  因子文件（{factor.shape[1]} 只）样例: {list(factor.columns[:5])}\n"
            f"  收益文件（{ret.shape[1]} 只）样例: {list(ret.columns[:5])}\n"
            "  常见原因：两个文件用的不是同一股票池，或股票代码格式不一致（如是否带 SHSE./SZSE. 前缀）。"
        )
    factor = factor[common_cols]
    ret = ret[common_cols]

    # 时间过滤（因子按 [start, end]；收益保留完整序列以便算未来收益）
    if start is not None:
        factor = factor.loc[pd.Timestamp(start):]
    if end is not None:
        factor = factor.loc[:pd.Timestamp(end)]

    # 采样步长：每隔 sample_step 个交易日取一个截面
    if sample_step > 1:
        factor = factor.iloc[::sample_step]

    print("=" * 78)
    print("单因子 IC 检测")
    print("=" * 78)
    print(f"因子文件 : {factor_path.name}")
    print(f"收益文件 : {return_path.name}")
    print(f"检测区间 : {factor.index.min().date()} ~ {factor.index.max().date()}（{len(factor)} 期截面）")
    print(f"股票数量 : {len(common_cols)}")
    print(f"持有期   : {periods}（交易日）")
    print(f"IC 口径  : {methods}")
    print("-" * 78)

    out_root = Path(output_dir)
    if not out_root.is_absolute():
        out_root = BASE_DIR / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []          # 汇总表
    series_store = {}  # 逐期 IC 序列，供画图/导出

    for period in periods:
        fwd = compute_forward_return(ret, period)
        for method in methods:
            ic = ic_series(factor, fwd, method)
            series_store[(period, method)] = ic
            # NW 滞后阶数对齐持有期：重叠主要来自未来 period 期收益的窗口
            s = ic_summary(ic, max_lag=period)
            rows.append(
                {
                    "持有期": f"{period}日",
                    "口径": method,
                    "N": s["n"],
                    "IC均值": round(s["mean"], 4),
                    "IC标准差": round(s["std"], 4),
                    "ICIR": round(s["icir"], 4),
                    "t值": round(s["t"], 3),
                    "t值(NW)": round(s["t_nw"], 3),
                    "IC>0占比": f"{s['pos_ratio']:.1%}",
                    "显著(|t|>2)": "是" if abs(s["t_nw"]) > 2 else "否",
                }
            )

    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    print("-" * 78)
    print("说明：IC 均值>0 表示因子值越大未来收益越高（正向因子），<0 为反向因子；")
    print("      ICIR 越大越稳定，|t|>2 可认为 IC 显著不为 0；")
    print("      t值(NW) 校正了重叠采样造成的自相关，持有期较长时看它更可靠。")

    prefix = factor_path.stem
    # 写之前先把上次的同名结果归档，避免换参数重跑时覆盖丢失
    archive_outputs(str(out_root),
                    [prefix + '_ic_summary.csv', prefix + '_ic_series.csv', prefix + '_ic_plot.png'],
                    tag=make_tag(prefix, start or '', end or '', 'P' + '-'.join(str(p) for p in periods)),
                    params={'因子文件': factor_path.name,
                            '区间': '%s ~ %s' % (start or '不限', end or '不限'),
                            '持有期': list(periods), 'IC口径': list(methods),
                            '采样步长': sample_step},
                    script='single_factor_ic.py')
    if save_csv:
        summary_path = out_root / f"{prefix}_ic_summary.csv"
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        series_path = out_root / f"{prefix}_ic_series.csv"
        series_df = pd.DataFrame({f"P{p}_{m}": s for (p, m), s in series_store.items()})
        series_df.to_csv(series_path, encoding="utf-8-sig")
        print(f"\n已导出: {summary_path}")
        print(f"已导出: {series_path}")

    if plot:
        _plot(summary, series_store, prefix, out_root)


def _plot(summary: pd.DataFrame, series_store: dict, prefix: str, out_root: Path) -> None:
    """画两张图：各持有期 IC 均值对比 + 逐期 IC 序列（累计曲线）。"""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[提示] 未安装 matplotlib，已跳过画图。运行 `pip install matplotlib` 可开启画图。")
        return
    has_cjk = setup_chinese_font()

    if has_cjk:
        t_mean = "各持有期 IC 均值"
        t_series = "逐期 IC 序列（rank IC）"
        lbl_cum = "累计"
        lbl_period = {1: "1日", 5: "5日", 20: "20日", 60: "60日"}
    else:
        t_mean = "IC mean by horizon"
        t_series = "IC time series (rank IC)"
        lbl_cum = "cumsum"
        lbl_period = {}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 图1：IC 均值柱状（按口径分组）
    ax = axes[0]
    for i, method in enumerate(summary["口径"].unique()):
        sub = summary[summary["口径"] == method]
        x = np.arange(len(sub))
        ax.bar(x + i * 0.35, sub["IC均值"], width=0.35, label=method)
        ax.set_xticks(x + 0.175)
        ax.set_xticklabels(sub["持有期"])
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(t_mean)
    ax.set_xlabel("持有期" if has_cjk else "horizon")
    ax.set_ylabel("IC")
    ax.legend()

    # 图2：spearman（rank IC）逐期序列 + 累计曲线
    ax = axes[1]
    for (p, m), s in series_store.items():
        if m == "spearman":
            label = lbl_period.get(p, f"{p}日" if has_cjk else f"{p}d")
            ax.plot(s.index, s.cumsum(), label=f"{label} {lbl_cum}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(t_series)
    ax.set_xlabel("日期" if has_cjk else "date")
    ax.set_ylabel("IC" if has_cjk else "cumsum IC")
    ax.legend()

    fig.tight_layout()
    fig_path = out_root / f"{prefix}_ic_plot.png"
    fig.savefig(fig_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"已导出图表: {fig_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="单因子 IC 检测")
    parser.add_argument("--factor", default=FACTOR_FILE)
    parser.add_argument("--ret", default=RETURN_FILE)
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=END_DATE)
    parser.add_argument("--periods", nargs="+", type=int, default=FORWARD_PERIODS)
    parser.add_argument("--methods", nargs="+", default=IC_METHODS)
    parser.add_argument("--step", type=int, default=SAMPLE_STEP)
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    run(
        factor_file=args.factor,
        return_file=args.ret,
        start=args.start or None,
        end=args.end or None,
        periods=args.periods,
        methods=args.methods,
        sample_step=args.step,
        output_dir=OUTPUT_DIR,
        save_csv=not args.no_csv,
        plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()
