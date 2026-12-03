# -*- coding: utf-8 -*-
"""
排序法选股 —— 回测（按实际持仓，含强制持有期，区间/基准可配）
==============================================================
功能：读取「排序法选股.py」产出的 换仓明细.csv（实际买入/卖出/强制持有动作），
      重建每个换仓日的真实持仓（含 10 天强制持有期内「跌出名单但未卖出」的股票），
      按等权做组合回测，对标一个或多个基准指数，按常规 A 股交易成本扣费，
      输出净值曲线、绩效指标与图表。可反复使用：回测区间、基准都可在下方配置区改。

【数据来源】
  - 换仓明细：选股回测/selection_result/换仓明细.csv（列：换仓日, 动作, 股票代码, 说明；
              动作 ∈ 买入 / 卖出 / 强制持有）
  - 个股日收益：因子构造/factor_result/ret_1d_wide.csv（后复权收盘价的单日涨跌幅 pct_change）
  - 基准：见下方 BENCHMARKS 列表，可配多个；每个基准可走本地 CSV（date+ret/close）
          或掘金 history 接口（csv 留空时，需打开掘金终端）。

【回测约定】
  - 持仓按「等权」：每期实际持有 N 只，每只权重 1/N（N 因强制持有期在 60~65 间浮动）。
  - 换仓日 T 收盘换仓，从 T+1 起持有到下一换仓日（含）。
  - 交易成本只按「实际成交」扣：买入×(佣金+滑点)，卖出×(佣金+印花税+滑点)；
    强制持有（未成交）不计成本。
  - 个股用后复权收益，基准用指数价格收益，rf=0 计算夏普。

【用法】改下方【配置区】后直接运行：
    python 回测.py
"""

import os
import numpy as np
import pandas as pd

# ====================================================================
# 【配置区】—— 每次只改这里即可
# =====================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1) 输入文件
TRADE_FILE = 'selection_result/换仓明细.csv'  # 实际换仓动作（含强制持有期）
RETURN_FILE = '../因子构造/factor_result/ret_1d_wide.csv'  # 个股日收益宽表（date + 股票，值=当日收益）

# 2) 回测区间（'YYYY-MM-DD'；留空=自动：起点取首个换仓日，终点取收益表最后一日）
START_DATE = ''
END_DATE = ''

# 3) 基准（可多个，想加几个加几个）
#    name   基准名（用于列名 / 图例）
#    symbol 掘金代码（仅当 csv 为空、走掘金取数时需要）
#    csv    本地基准收益表路径（date + ret/close 列）；
#    留空则走掘金接口实时取 symbol
BENCHMARKS = [
    {'name': '中证1000', 'symbol': 'SHSE.000852', 'csv': ''},
    # 加基准照抄一行即可，csv 留空就走掘金实时取（需开掘金终端）：
    # {'name': '沪深300', 'symbol': 'SHSE.000300', 'csv': ''},
    # {'name': '中证500', 'symbol': 'SHSE.000905', 'csv': ''},
]

# 掘金 token（仅在某个基准 csv 为空、走掘金取数时需要，需打开掘金终端）
# 从环境变量 GM_TOKEN 读取，避免明文入库
GM_TOKEN = os.environ.get('GM_TOKEN', '')

# 4) 交易成本（常规 A 股）
COMMISSION_RATE = 0.0003   # 佣金：万 3，买卖双边
STAMP_TAX_RATE = 0.001     # 印花税：千 1，卖出单边（2023-08-28 后降为万 5，这里统一用千 1 偏保守）
SLIPPAGE_RATE = 0.001      # 滑点：千 1，买卖双边

# 5) 输出
OUTPUT_DIR = 'backtest_result'  # 结果输出子目录（相对本脚本所在目录）
PLOT = True                      # 是否画图
ANNUALIZE = 252                  # 年化交易日数

# =====================================================================
# 工具函数
# =====================================================================


def _abspath(p):
    """把相对路径解析到本脚本所在目录下（绝对路径原样返回）。"""
    if not p:
        return p
    if os.path.isabs(p):
        return p
    return os.path.join(BASE_DIR, p)


def load_trades(path):
    """读取换仓明细，返回 DataFrame（换仓日、动作、股票代码均为字符串）。"""
    df = pd.read_csv(path, encoding='utf-8-sig')
    df['换仓日'] = df['换仓日'].astype(str).str[:10]
    df['动作'] = df['动作'].astype(str).str.strip()
    df['股票代码'] = df['股票代码'].astype(str).str.strip()
    return df


def load_returns(path):
    """读取个股日收益宽表，返回 DataFrame（index=日期字符串升序，columns=股票代码）。"""
    df = pd.read_csv(path, encoding='utf-8-sig')
    date_col = df.columns[0]
    df[date_col] = df[date_col].astype(str).str[:10]
    df = df.set_index(date_col).sort_index()
    df = df.apply(pd.to_numeric, errors='coerce')
    return df


def reconstruct_holdings(trades):
    """按换仓明细重建每个换仓日的实际持仓与成交统计。

    买入 → 加入持仓；卖出 → 移出持仓；强制持有 → 不动（仍持有）。

    Returns:
        holdings_map: {换仓日: set(持仓股票)}（处理完当日动作后的持仓）
        trade_map:    {换仓日: (买入数, 卖出数, 强制持有数, 前一期持仓数, 当期持仓数)}
    """
    dates = sorted(trades['换仓日'].unique())
    holdings = set()
    holdings_map = {}
    trade_map = {}
    for d in dates:
        sub = trades[trades['换仓日'] == d]
        prev_n = len(holdings)
        buys = sells = forces = 0
        for a, sym in zip(sub['动作'], sub['股票代码']):
            if a == '买入':
                holdings.add(sym)
                buys += 1
            elif a == '卖出':
                holdings.discard(sym)
                sells += 1
            elif a == '强制持有':
                forces += 1
            # 其余未知动作忽略
        holdings_map[d] = set(holdings)
        trade_map[d] = (buys, sells, forces, prev_n, len(holdings))
    return holdings_map, trade_map


def fetch_benchmark_returns(name, symbol, start, end, benchmark_csv):
    """获取单个基准指数的日收益，返回 Series（index=日期字符串，值=当日收益）。

    优先走本地 csv（date + ret/close 列）；否则走掘金 history 接口。
    """
    if benchmark_csv:
        b = pd.read_csv(_abspath(benchmark_csv), encoding='utf-8-sig')
        date_col = b.columns[0]
        b[date_col] = b[date_col].astype(str).str[:10]
        b = b.set_index(date_col).sort_index()
        if 'ret' in b.columns:
            ret = pd.to_numeric(b['ret'], errors='coerce')
        elif 'close' in b.columns:
            ret = pd.to_numeric(b['close'], errors='coerce').pct_change()
        else:
            raise ValueError('基准 [%s] 的 csv 需含 ret 列（当日收益）或 close 列（收盘价）' % name)
        return ret.dropna()

    # 走掘金接口（惰性导入，避免未开终端时直接 import 报错）
    from gm.api import set_token, history, ADJUST_NONE
    set_token(GM_TOKEN)
    df = history(symbol=symbol, frequency='1d',
                 start_time=start + ' 09:00:00', end_time=end + ' 16:00:00',
                 fields='eob,close', adjust=ADJUST_NONE, df=True)
    if df is None or len(df) == 0:
        raise RuntimeError('基准 [%s](%s) 无数据，请检查掘金终端 / token / 时间范围' % (name, symbol))
    df = df.sort_values('eob')
    df['date'] = pd.to_datetime(df['eob']).dt.strftime('%Y-%m-%d')
    ret = df.set_index('date')['close'].astype(float).pct_change()
    return ret.dropna()


def _annualized(nav_from, nav_to, years):
    """由首末净值与年数计算年化收益。"""
    if nav_from <= 0 or years <= 0:
        return np.nan
    return float(nav_to / nav_from) ** (1.0 / years) - 1.0


# =====================================================================
# 回测核心
# =====================================================================


def run():
    """主流程：读换仓明细重建持仓 → 构建权重 → 算净值 → 扣成本 → 出指标与图表。"""
    print('=' * 78)
    print('排序法选股 —— 回测（实际持仓 · 含强制持有期）')
    print('=' * 78)

    # 1) 读数据（全量）
    trades = load_trades(_abspath(TRADE_FILE))
    ret = load_returns(_abspath(RETURN_FILE))
    dates = ret.index.tolist()
    date_idx = {d: i for i, d in enumerate(dates)}

    holdings_map, trade_map = reconstruct_holdings(trades)
    rebalance_dates = sorted(holdings_map.keys())
    n_drop = sum(1 for d in rebalance_dates if d not in date_idx)
    rebalance_dates = [d for d in rebalance_dates if d in date_idx]
    if n_drop:
        print('⚠️ 有 %d 个换仓日不在收益表日历内，已忽略' % n_drop)
    if not rebalance_dates:
        raise RuntimeError('换仓明细的换仓日与收益表日期完全对不上，请检查文件')

    # 2) 基准收益（全部基准，对齐到收益表日历）
    bench_rets = {}
    for bm in BENCHMARKS:
        r = fetch_benchmark_returns(bm['name'], bm['symbol'], dates[0], dates[-1], bm.get('csv', ''))
        bench_rets[bm['name']] = r.reindex(dates).fillna(0.0)
        print('  基准 [%s] 已就绪（%d 个交易日）' % (bm['name'], len(dates)))

    # 3) 构建持仓权重矩阵 W（全量日历，date × 股票）
    #    W[d, s] = 交易日 d「期初」持有的权重；换仓日 T 收盘换仓，故 T+1 起才持有 T 期组合
    symbols = ret.columns.tolist()
    col_pos = {s: ret.columns.get_loc(s) for s in symbols}
    W = pd.DataFrame(0.0, index=dates, columns=symbols)
    for k, Rk in enumerate(rebalance_dates):
        held = [s for s in holdings_map[Rk] if s in col_pos]
        if not held:
            continue
        w = 1.0 / len(held)
        start = date_idx[Rk] + 1
        end = date_idx[rebalance_dates[k + 1]] if k + 1 < len(rebalance_dates) else len(dates) - 1
        W.iloc[start:end + 1, [col_pos[s] for s in held]] = w

    # 4) 组合毛收益 + 换仓成本（按实际成交计）
    port_ret = (W * ret.fillna(0.0)).sum(axis=1)   # 停牌按 0 收益处理

    cost = pd.Series(0.0, index=dates)
    turn_rows = []          # 每期成交统计（用于报告）
    for Rk in rebalance_dates:
        buys, sells, forces, prev_n, cur_n = trade_map[Rk]
        sell_ratio = sells / prev_n if prev_n else 0.0
        buy_ratio = buys / cur_n if cur_n else 0.0
        cost[Rk] = (sell_ratio * (COMMISSION_RATE + STAMP_TAX_RATE + SLIPPAGE_RATE)
                    + buy_ratio * (COMMISSION_RATE + SLIPPAGE_RATE))
        turn_rows.append([Rk, buys, sells, forces, cur_n, sell_ratio, buy_ratio,
                          (sell_ratio + buy_ratio) / 2.0])

    # 5) 净值（全量）：先算毛收益累计，再按换仓日扣减成本
    nav = (1.0 + port_ret).cumprod() * (1.0 - cost).cumprod()
    bench_navs = {name: (1.0 + r).cumprod() for name, r in bench_rets.items()}

    # 6) 窗口裁剪
    start = (START_DATE or '').strip()
    end = (END_DATE or '').strip()
    if not start:
        start = rebalance_dates[0]
    if not end:
        end = dates[-1]
    if start > end:
        raise ValueError('START_DATE 不能晚于 END_DATE')
    nav_inv = nav.loc[start:end]
    if len(nav_inv) == 0:
        raise ValueError('回测区间 [%s, %s] 内无交易日，请检查 START_DATE/END_DATE' % (start, end))

    ret_net = nav.pct_change().fillna(0.0).loc[start:end]
    n_days = len(nav_inv)
    years = n_days / ANNUALIZE
    turn_in_window = [r for r in turn_rows if start <= r[0] <= end]

    # 7) 指标（ret_net / bench_net 都在全序列上算 pct_change 再切片，保证口径一致）
    bench_net_inv = {name: bench_navs[name].pct_change().fillna(0.0).loc[start:end]
                     for name in bench_navs}
    metrics = _portfolio_metrics(nav_inv, ret_net, turn_in_window, n_days, years)
    bench_metrics = [_benchmark_metrics(nav_inv, bench_navs[name].loc[start:end],
                                        ret_net, bench_net_inv[name], n_days, years)
                     for name in bench_navs]

    # 8) 输出
    _report(metrics, bench_metrics, start, end, nav_inv, bench_navs, turn_in_window)

    return nav, bench_navs, metrics


def _portfolio_metrics(nav_inv, ret_net, turn_in_window, n_days, years):
    """组合自身绩效指标。"""
    ann_ret = _annualized(nav_inv.iloc[0], nav_inv.iloc[-1], years)
    vol = float(ret_net.std(ddof=1)) * np.sqrt(ANNUALIZE)
    sharpe = float(ret_net.mean() / ret_net.std(ddof=1) * np.sqrt(ANNUALIZE)) if ret_net.std(ddof=1) > 0 else np.nan
    dd = nav_inv / nav_inv.cummax() - 1.0
    max_dd = float(dd.min())

    single_side = np.array([r[7] for r in turn_in_window])
    avg_turn = float(single_side.mean()) if len(single_side) else np.nan
    ann_turn = float(single_side.sum() / years) if years > 0 else np.nan

    return {
        '回测起点': nav_inv.index[0],
        '回测终点': nav_inv.index[-1],
        '交易日数': n_days,
        '年化收益': ann_ret,
        '年化波动率': vol,
        '夏普比率': sharpe,
        '最大回撤': max_dd,
        '平均每期换手(单边)': avg_turn,
        '年化换手率(单边)': ann_turn,
    }


def _benchmark_metrics(nav_inv, bench_inv, ret_net, bench_net, n_days, years):
    """组合 vs 单个基准的对比指标。"""
    bench_ann = _annualized(bench_inv.iloc[0], bench_inv.iloc[-1], years)
    bench_dd = float((bench_inv / bench_inv.cummax() - 1.0).min())
    excess = ret_net - bench_net
    ann_ret = _annualized(nav_inv.iloc[0], nav_inv.iloc[-1], years)
    ann_alpha = ann_ret - bench_ann
    ir = float(excess.mean() / excess.std(ddof=1) * np.sqrt(ANNUALIZE)) if excess.std(ddof=1) > 0 else np.nan
    win_rate = float((ret_net > bench_net).mean())
    return {
        '基准年化收益': bench_ann,
        '基准最大回撤': bench_dd,
        '年化alpha': ann_alpha,
        '信息比率': ir,
        '日度胜率': win_rate,
    }


def _report(metrics, bench_metrics, start, end, nav_inv, bench_navs, turn_in_window):
    """输出控制台汇总 + CSV + 图表。"""
    out_dir = _abspath(OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    # 净值曲线 CSV（组合 + 各基准净值）
    curve = pd.DataFrame({
        '日期': nav_inv.index.tolist(),
        '组合净值': nav_inv.values,
        '组合日收益': nav_inv.pct_change().fillna(0.0).values,
        '组合回撤': (nav_inv / nav_inv.cummax() - 1.0).values,
    })
    for name in bench_navs:
        curve[name + '净值'] = bench_navs[name].loc[start:end].values
    curve_path = os.path.join(out_dir, '回测净值曲线.csv')
    curve.to_csv(curve_path, index=False, encoding='utf-8-sig')

    # 绩效汇总 CSV（组合自身指标，key-value）
    perf = pd.DataFrame({'指标': list(metrics.keys()), '数值': list(metrics.values())})
    perf_path = os.path.join(out_dir, '回测绩效汇总.csv')
    perf.to_csv(perf_path, index=False, encoding='utf-8-sig')

    # 基准对比 CSV（每个基准一行）
    bench_df = pd.DataFrame([{'基准': name, **bm} for name, bm in zip(bench_navs.keys(), bench_metrics)])
    bench_path = os.path.join(out_dir, '回测基准对比.csv')
    bench_df.to_csv(bench_path, index=False, encoding='utf-8-sig')

    # 换手明细 CSV
    turn_df = pd.DataFrame(turn_in_window,
                           columns=['换仓日', '买入数', '卖出数', '强制持有数', '持仓数',
                                    '卖出比例', '买入比例', '单边换手'])
    turn_path = os.path.join(out_dir, '回测换手明细.csv')
    turn_df.to_csv(turn_path, index=False, encoding='utf-8-sig')

    # 控制台打印
    pct = ['年化收益', '年化波动率', '最大回撤', '平均每期换手(单边)', '年化换手率(单边)']
    print('-' * 78)
    print('【组合绩效】  %s ~ %s  （%d 个交易日）' % (start, end, metrics['交易日数']))
    print('-' * 78)
    for k, v in metrics.items():
        if k in pct:
            print('  %-16s %8.2f%%' % (k, v * 100.0))
        elif k in ('夏普比率',):
            print('  %-16s %8.2f' % (k, v))
        else:
            print('  %-16s %s' % (k, v))
    print('-' * 78)
    print('【基准对比】')
    bpct = ['基准年化收益', '基准最大回撤', '年化alpha', '日度胜率']
    for name, bm in zip(bench_navs.keys(), bench_metrics):
        line = '  %-10s' % name
        line += '  基准年化 %7.2f%%' % (bm['基准年化收益'] * 100.0)
        line += '  年化alpha %7.2f%%' % (bm['年化alpha'] * 100.0)
        line += '  信息比率 %6.2f' % bm['信息比率']
        line += '  基准回撤 %7.2f%%' % (bm['基准最大回撤'] * 100.0)
        line += '  胜率 %6.2f%%' % (bm['日度胜率'] * 100.0)
        print(line)
    print('-' * 78)
    print('已导出：\n  %s\n  %s\n  %s\n  %s' % (curve_path, perf_path, bench_path, turn_path))

    if PLOT:
        _plot(curve, out_dir)


def _plot(curve, out_dir):
    """画净值对比（组合 + 各基准）+ 回撤两张图。"""
    try:
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError:
        print('[提示] 未安装 matplotlib，已跳过画图')
        return

    candidates = ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Heiti SC', 'Noto Sans CJK SC']
    available = {f.name for f in font_manager.fontManager.ttflist}
    hit = next((f for f in candidates if f in available), None)
    plt.rcParams['font.family'] = 'sans-serif'   # ★ 必须显式指定，否则 serif 下候选字体失效
    if hit:
        plt.rcParams['font.sans-serif'] = [hit] + candidates
        plt.rcParams['axes.unicode_minus'] = False
        cn = True
    else:
        cn = False

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax = axes[0]
    ax.plot(curve['日期'], curve['组合净值'], label='组合' if cn else 'Portfolio', lw=1.8, color='#d62728')
    bench_cols = [c for c in curve.columns if c.endswith('净值')]
    colors = ['#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e', '#8c564b', '#17becf']
    for i, c in enumerate(bench_cols):
        label = c[:-2] if cn else c[:-2]
        ax.plot(curve['日期'], curve[c], label=label, lw=1.1, alpha=0.85, color=colors[i % len(colors)])
    ax.set_ylabel('净值' if cn else 'NAV')
    ax.set_title('策略净值 vs 基准' if cn else 'Strategy NAV vs Benchmarks')
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.fill_between(curve['日期'], curve['组合回撤'] * 100.0, 0, color='#d62728', alpha=0.5)
    ax.set_ylabel('回撤(%)' if cn else 'Drawdown(%)')
    ax.set_title('组合回撤' if cn else 'Portfolio Drawdown')
    ax.grid(alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()
    fig_path = os.path.join(out_dir, '回测净值曲线.png')
    fig.savefig(fig_path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print('已导出图表：\n  %s' % fig_path)


# =====================================================================
# 入口
# =====================================================================

if __name__ == '__main__':
    run()
