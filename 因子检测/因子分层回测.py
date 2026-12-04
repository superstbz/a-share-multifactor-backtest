# -*- coding: utf-8 -*-
"""
因子分层回测
============
检验因子的有效性：按因子值把股票从大到小等分为 N 组，回测各组等权组合的
历史收益，输出年化收益率、年化波动率、夏普比率、最大回撤等指标与净值曲线。
可一次指定多个被测因子，逐个因子回测并输出。

核心逻辑（按需求）：
  1. 每个截面期（默认自然月）最后一个交易日，读入当日样本内股票的因子值，
     剔除缺失值。
  2. 按因子值从大到小排序，等分为 N 组（N 在配置区可调）。
  3. 下一截面期首个交易日以当日收盘价换仓；当日剔除停牌、涨停等无法成交的股票。
  4. 股改股票复牌当月（不受涨跌停限制、易现极端涨幅）同样从股票池剔除。
  5. 等权回测各组，计算年化收益、波动率、夏普比率等指标。

数据来源（全部本地 CSV，无需掘金终端）：
  - 因子值：因子构造/factor_result/alpha158_factor_values_long.csv
    （长表：trade_date, symbol, factor_name, factor_category, factor_value，
      一个文件含 158 个 alpha158 因子，按 factor_name 筛选）
  - 个股日收益：因子构造/factor_result/ret_1d_wide.csv（宽表：date + 股票，值=当日收益）
  - 量价数据：因子构造/factor_result/raw_cache_1d_20200816_20231231_5df8c706.csv
    （symbol, open, high, low, close, volume, amount, eob, free_shr，用于判停牌/涨停）

回测约定：
  - 截面期默认自然月。第 k 期最后一个交易日收盘后按因子排序分组；
    第 k+1 期第一个交易日收盘换仓（买卖均按该日收盘成交）；
    持仓自第 k+1 期第二个交易日起，至第 k+2 期第一个交易日（含）卖出。
  - 等权持仓；持有期内停牌按 0 收益处理；不计交易成本。
  - rf = 0 计算夏普；年化 252 个交易日。

用法：改下方【配置区】后运行
    python 因子分层回测.py
"""

import os
import sys
import time

import numpy as np
import pandas as pd

# 项目根目录的共用归档模块：写结果前把旧结果移入 结果归档/，换参数重跑不丢失
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from 结果归档 import archive_outputs, make_tag  # noqa: E402


# =====================================================================
# 【配置区】—— 每次只改这里即可
# =====================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1) 数据文件（相对路径解析到本脚本目录下；也可写绝对路径）
FACTOR_FILE = '../因子构造/factor_result/alpha158_factor_values_long.csv'  # 长表，含 158 个因子
RETURN_FILE = '../因子构造/factor_result/ret_1d_wide.csv'  # 个股日收益宽表
PRICE_FILE = '../因子构造/factor_result/raw_cache_1d_20200816_20231231_5df8c706.csv'  # 量价（判停牌/涨停）

# 2) 被测因子：可填多个，需与 factor_name 列完全一致（如 BETA10 / ROC20 / ...）
# 2) 被测因子：可填多个，需与 factor_name 列完全一致（如 BETA10 / ROC20 / ...）
FACTORS = [
    'BETA10', 'BETA20', 'BETA30', 'BETA5', 'BETA60',
    'CNTD10', 'CNTD20', 'CNTD30', 'CNTD5', 'CNTD60',
    'CNTN10', 'CNTN20', 'CNTN30', 'CNTN5', 'CNTN60',
    'CNTP10', 'CNTP20', 'CNTP30', 'CNTP5', 'CNTP60',
    'CORD10', 'CORD20', 'CORD30', 'CORD5', 'CORD60',
    'CORR10', 'CORR20', 'CORR30', 'CORR5', 'CORR60',
    'HIGH0', 'IMAX10', 'IMAX20', 'IMAX30', 'IMAX5', 'IMAX60',
    'IMIN10', 'IMIN20', 'IMIN30', 'IMIN5', 'IMIN60',
    'IMXD10', 'IMXD20', 'IMXD30', 'IMXD5', 'IMXD60',
    'KLEN', 'KLOW', 'KLOW2', 'KMID', 'KMID2',
    'KSFT', 'KSFT2', 'KUP', 'KUP2', 'LOW0',
    'MA10', 'MA20', 'MA30', 'MA5', 'MA60',
    'MAX10', 'MAX20', 'MAX30', 'MAX5', 'MAX60',
    'MIN10', 'MIN20', 'MIN30', 'MIN5', 'MIN60',
    'OPEN0', 'QTLD10', 'QTLD20', 'QTLD30', 'QTLD5', 'QTLD60',
    'QTLU10', 'QTLU20', 'QTLU30', 'QTLU5', 'QTLU60',
    'RANK10', 'RANK20', 'RANK30', 'RANK5', 'RANK60',
    'RESI10', 'RESI20', 'RESI30', 'RESI5', 'RESI60',
    'ROC10', 'ROC20', 'ROC30', 'ROC5', 'ROC60',
    'RSQR10', 'RSQR20', 'RSQR30', 'RSQR5', 'RSQR60',
    'RSV10', 'RSV20', 'RSV30', 'RSV5', 'RSV60',
    'STD10', 'STD20', 'STD30', 'STD5', 'STD60',
    'SUMD10', 'SUMD20', 'SUMD30', 'SUMD5', 'SUMD60',
    'SUMN10', 'SUMN20', 'SUMN30', 'SUMN5', 'SUMN60',
    'SUMP10', 'SUMP20', 'SUMP30', 'SUMP5', 'SUMP60',
    'VMA10', 'VMA20', 'VMA30', 'VMA5', 'VMA60',
    'VSTD10', 'VSTD20', 'VSTD30', 'VSTD5', 'VSTD60',
    'VSUMD10', 'VSUMD20', 'VSUMD30', 'VSUMD5', 'VSUMD60',
    'VSUMN10', 'VSUMN20', 'VSUMN30', 'VSUMN5', 'VSUMN60',
    'VSUMP10', 'VSUMP20', 'VSUMP30', 'VSUMP5', 'VSUMP60',
    'VWAP0',
    'WVMA10', 'WVMA20', 'WVMA30', 'WVMA5', 'WVMA60',
]


# 3) 分组数 N：按因子值从大到小等分为 N 组
N_GROUPS = 5

# 4) 回测区间（'YYYY-MM-DD'；留空 = 全区间）
START_DATE = ''
END_DATE = ''

# 5) 截面期划分：'M' = 自然月（默认，最常用）；整数（如 21）= 每 N 个交易日一个截面期
PERIOD = 'M'

# 6) 交易过滤
FILTER_SUSPEND = True        # 剔除换仓日停牌（当日无成交）的股票
FILTER_LIMIT_UP = True       # 剔除换仓日涨停（买不到）的股票
LIMIT_UP_TOL = 0.005         # 判断涨停的收益容差：当日收益 >= 涨跌停幅度 - 该值 即视为涨停
# 股改复牌剔除：可选 CSV，列为 symbol, resume_date（复牌日）。
# 填了之后，股票在其复牌所在自然月内从股票池剔除；留空则不启用。
SHARE_REFORM_FILE = ''

# 7) 输出
OUTPUT_DIR = '分层回测结果'   # 结果输出子目录（相对本脚本目录）
PLOT = True                      # 是否画净值图
ANNUALIZE = 252                  # 年化交易日数
CSV_ENCODING = 'utf-8-sig'       # 输出 CSV 编码（Excel 打开中文不乱码）


# =====================================================================
# 工具函数
# =====================================================================


def _abspath(p):
    """相对路径解析到本脚本目录下，绝对路径原样返回。"""
    if not p:
        return p
    if os.path.isabs(p):
        return p
    return os.path.join(BASE_DIR, p)


_CHUNK_SIZE = 5000000   # 因子长表分块读取的行数


def load_returns():
    """读个股日收益宽表，返回 DataFrame（index=日期字符串升序，columns=股票代码）。"""
    df = pd.read_csv(_abspath(RETURN_FILE), encoding='utf-8-sig')
    date_col = df.columns[0]
    df[date_col] = df[date_col].astype(str).str[:10]
    df = df.set_index(date_col).sort_index()
    df = df.apply(pd.to_numeric, errors='coerce')
    return df


def load_factors_wide(factor_names):
    """从长表流式读取多个因子，返回 {因子名: 宽表}（index=日期字符串，columns=股票代码）。

    文件很大（约 1 亿行），分块读取、只保留目标因子，一次遍历取出全部被测因子。
    """
    wanted = set(factor_names)
    parts = {name: [] for name in factor_names}
    reader = pd.read_csv(
        _abspath(FACTOR_FILE),
        usecols=['trade_date', 'symbol', 'factor_name', 'factor_value'],
        dtype={'symbol': str, 'factor_name': str},
        encoding='utf-8-sig',
        chunksize=_CHUNK_SIZE,
    )
    n_rows = 0
    t0 = time.time()
    for chunk in reader:
        n_rows += len(chunk)
        print('\r  读取因子数据：%d 万行（%d 秒）' % (n_rows // 10000, int(time.time() - t0)),
              end='', flush=True)
        chunk = chunk[chunk['factor_name'].isin(wanted)]
        if len(chunk) == 0:
            continue
        chunk = chunk.copy()
        chunk['trade_date'] = chunk['trade_date'].astype(str).str[:10]
        chunk['factor_value'] = pd.to_numeric(chunk['factor_value'], errors='coerce')
        chunk = chunk.dropna(subset=['factor_value'])
        for name in factor_names:
            sub = chunk[chunk['factor_name'] == name][['trade_date', 'symbol', 'factor_value']]
            if len(sub):
                parts[name].append(sub)
    print()   # 结束进度行
    wide_dict = {}
    for name in factor_names:
        if not parts[name]:
            raise RuntimeError('因子 [%s] 无数据，请检查 FACTORS 是否与 factor_name 列一致' % name)
        df = pd.concat(parts[name], ignore_index=True)
        df = df.drop_duplicates(subset=['trade_date', 'symbol'], keep='last')
        wide_dict[name] = df.pivot(index='trade_date', columns='symbol',
                                   values='factor_value').sort_index()
    return wide_dict


def load_price(dates, symbols):
    """读量价长表，返回 (close, high, volume, ret) 四张宽表，对齐到 dates × symbols。

    未交易日（停牌）对应单元格为 NaN；ret 为「相对上一实际成交日」的涨跌幅，
    用于判断涨停（含复牌首日，其相对收益按上一成交日计算）。
    """
    raw = pd.read_csv(
        _abspath(PRICE_FILE),
        usecols=['symbol', 'high', 'close', 'volume', 'eob'],
        dtype={'symbol': str},
        encoding='utf-8-sig',
    )
    raw['date'] = pd.to_datetime(raw['eob']).dt.strftime('%Y-%m-%d')
    raw = raw.drop(columns=['eob']).sort_values(['symbol', 'date'])
    raw['ret'] = raw.groupby('symbol')['close'].pct_change()

    close = raw.pivot_table(index='date', columns='symbol', values='close', aggfunc='last')
    high = raw.pivot_table(index='date', columns='symbol', values='high', aggfunc='last')
    volume = raw.pivot_table(index='date', columns='symbol', values='volume', aggfunc='last')
    ret = raw.pivot_table(index='date', columns='symbol', values='ret', aggfunc='last')

    # 对齐到收益表日历与股票池（未对齐的补齐为 NaN）
    for df in (close, high, volume, ret):
        df.index = df.index.astype(str)
    close = close.reindex(index=dates, columns=symbols)
    high = high.reindex(index=dates, columns=symbols)
    volume = volume.reindex(index=dates, columns=symbols)
    ret = ret.reindex(index=dates, columns=symbols)
    return close, high, volume, ret


def _limit_ratio(symbol):
    """按板块返回涨跌停幅度：科创板 688 / 创业板 300、301 为 20%，其余主板 10%。"""
    code = symbol.split('.')[-1]
    if code.startswith(('688', '300', '301')):
        return 0.20
    return 0.10


def tradable_on(date, close, high, volume, price_ret, limit_ratio_s):
    """返回 date 当日可正常买入（非停牌、非涨停）的股票集合。"""
    if date not in close.index:
        return set()
    c = close.loc[date]
    h = high.loc[date]
    v = volume.loc[date]
    r = price_ret.loc[date]

    trading = v.notna() & (v > 0)                       # 停牌：当日无成交
    closed_high = c.notna() & h.notna() & np.isclose(c, h, rtol=1e-6, atol=1e-6)
    if FILTER_LIMIT_UP:
        limit_up = closed_high & r.notna() & (r >= limit_ratio_s - LIMIT_UP_TOL)
    else:
        limit_up = pd.Series(False, index=v.index)
    ok = trading if FILTER_SUSPEND else v.notna()
    ok = ok & (~limit_up)
    return set(ok[ok].index.tolist())


def load_share_reform():
    """读股改复牌清单，返回 {symbol: 复牌所在月 'YYYY-MM'}；未配置则返回空。"""
    if not SHARE_REFORM_FILE:
        return {}
    df = pd.read_csv(_abspath(SHARE_REFORM_FILE), encoding='utf-8-sig', dtype=str)
    sym_col = next((c for c in df.columns if c.strip().lower() == 'symbol'), df.columns[0])
    date_col = next((c for c in df.columns if c.strip().lower() in
                     ('resume_date', 'date', '复牌日期', '复牌日')), None)
    if date_col is None:
        raise RuntimeError('股改清单需含 resume_date（复牌日）列')
    out = {}
    for _, row in df.iterrows():
        s = str(row[sym_col]).strip().upper()
        d = str(row[date_col]).strip()
        if s and len(d) >= 7:
            out[s] = d[:7]
    return out


def build_periods(dates, period):
    """把交易日序列切成截面期，返回 [(首日索引, 末日索引), ...] 的列表（升序）。

    period = 'M' 时按自然月划分；整数时按每 N 个交易日划分。
    """
    n = len(dates)
    if period == 'M':
        keys = pd.to_datetime(dates).strftime('%Y-%m').tolist()
        periods = []
        start = 0
        for i in range(1, n + 1):
            if i == n or keys[i] != keys[start]:
                periods.append((start, i - 1))
                start = i
        return periods
    step = int(period)
    return [(i, min(i + step - 1, n - 1)) for i in range(0, n, step)]


def _annualized(nav_from, nav_to, years):
    if nav_from <= 0 or years <= 0:
        return np.nan
    return float(nav_to / nav_from) ** (1.0 / years) - 1.0


def compute_metrics(ret_series):
    """由一组日收益序列（按回测窗口切片后）计算绩效指标。"""
    r = ret_series.dropna()
    if len(r) == 0:
        return {'累计收益': np.nan, '年化收益率': np.nan, '年化波动率': np.nan,
                '夏普比率': np.nan, '最大回撤': np.nan, '卡玛比率': np.nan}
    nav = (1.0 + r).cumprod()
    years = len(r) / ANNUALIZE
    vol = float(r.std(ddof=1)) * np.sqrt(ANNUALIZE)
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(ANNUALIZE)) if r.std(ddof=1) > 0 else np.nan
    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())
    ann_ret = _annualized(1.0, nav.iloc[-1], years)
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else np.nan
    return {'累计收益': float(nav.iloc[-1] - 1.0), '年化收益率': ann_ret,
            '年化波动率': vol, '夏普比率': sharpe, '最大回撤': max_dd, '卡玛比率': calmar}


# =====================================================================
# 主流程
# =====================================================================


def run():
    print('=' * 78)
    print('因子分层回测')
    print('=' * 78)
    print('  因子: %s | 分组数: %d | 截面期: %s' % (', '.join(FACTORS), N_GROUPS, PERIOD))

    # 写之前先把上次的同名结果归档，避免换参数重跑时覆盖丢失
    archive_outputs(_abspath(OUTPUT_DIR),
                    ['*_N%d_分组绩效.csv' % N_GROUPS,
                     '*_N%d_分组净值.csv' % N_GROUPS,
                     '*_N%d_分组净值.png' % N_GROUPS],
                    tag=make_tag('%s等%d个因子' % (FACTORS[0], len(FACTORS)) if len(FACTORS) > 1 else FACTORS[0],
                                 'N%d' % N_GROUPS, PERIOD, START_DATE, END_DATE),
                    params={'因子': ', '.join(FACTORS), '分组数': N_GROUPS, '截面期': PERIOD,
                            '区间': '%s ~ %s' % (START_DATE or '全区间', END_DATE or '全区间'),
                            '剔除停牌': FILTER_SUSPEND, '剔除涨停': FILTER_LIMIT_UP},
                    script='因子分层回测.py')

    # 1) 收益表（日历 + 股票池）
    ret = load_returns()
    dates = ret.index.tolist()
    symbols = ret.columns.tolist()
    col_pos = {s: ret.columns.get_loc(s) for s in symbols}
    print('  收益表: %d 个交易日 × %d 只股票' % (len(dates), len(symbols)))

    # 2) 量价数据（判停牌/涨停）与涨跌停幅度
    close, high, volume, price_ret = load_price(dates, symbols)
    limit_ratio_s = pd.Series([_limit_ratio(s) for s in symbols], index=symbols)

    # 3) 股改复牌清单
    share_reform = load_share_reform()

    # 4) 截面期划分
    periods = build_periods(dates, PERIOD)
    if len(periods) < 2:
        raise RuntimeError('截面期不足 2 个，无法回测，请检查回测区间 / 截面期设置')
    first_idx = [p[0] for p in periods]
    last_idx = [p[1] for p in periods]
    print('  截面期: %d 个（首期 %s ~ 末期 %s）'
          % (len(periods), dates[first_idx[0]], dates[last_idx[-1]]))

    # 5) 一次读入全部被测因子
    factors_wide = load_factors_wide(FACTORS)

    ctx = (ret, dates, symbols, col_pos, close, high, volume, price_ret,
           limit_ratio_s, share_reform, first_idx, last_idx)

    # 6) 逐个因子回测并输出
    for name in FACTORS:
        factor_wide = factors_wide[name]
        factor_wide = factor_wide[[c for c in factor_wide.columns if c in col_pos]]
        print('  [%s] 因子表: %d 个交易日 × %d 只股票' % (name, factor_wide.shape[0], factor_wide.shape[1]))
        summary, navs, start_dt, end_dt, n_rebalance = _backtest_factor(name, factor_wide, ctx)
        _report(name, summary, navs, start_dt, end_dt, n_rebalance)


def _backtest_factor(name, factor_wide, ctx):
    """对单个因子执行分层回测，返回 (绩效表, 各组净值, 起点, 终点, 换仓期数)。"""
    (ret, dates, symbols, col_pos, close, high, volume, price_ret,
     limit_ratio_s, share_reform, first_idx, last_idx) = ctx

    W = {g: pd.DataFrame(0.0, index=dates, columns=symbols) for g in range(N_GROUPS)}
    n_rebalance = 0
    empty_group_terms = 0

    for k in range(len(first_idx) - 1):
        rank_date = dates[last_idx[k]]               # 第 k 期末日（排序日）
        rebalance_idx = first_idx[k + 1]             # 第 k+1 期首日（换仓日）
        rebalance_date = dates[rebalance_idx]

        if rank_date not in factor_wide.index:
            continue
        row = factor_wide.loc[rank_date].dropna()    # 剔除当日因子缺失的股票
        if row.empty:
            continue

        # 按因子值从大到小排序，等分为 N 组
        groups = np.array_split(row.sort_values(ascending=False).index.to_numpy(), N_GROUPS)

        # 换仓日可交易股票 / 股改复牌当月剔除
        tradable = tradable_on(rebalance_date, close, high, volume, price_ret, limit_ratio_s)
        excluded = {s for s, m in share_reform.items() if m == rebalance_date[:7]}

        # 持仓窗口：换仓日 T 收盘买入，自 T+1 持有至下一换仓日（含）
        start = rebalance_idx + 1
        end = first_idx[k + 2] if k + 2 < len(first_idx) else len(dates) - 1
        if start > end:
            continue
        n_rebalance += 1

        for g in range(N_GROUPS):
            members = [s for s in groups[g] if s in tradable and s not in excluded]
            if not members:
                empty_group_terms += 1
                continue
            w = 1.0 / len(members)
            idxs = [col_pos[s] for s in members]
            W[g].iloc[start:end + 1, idxs] = w

    # 各组日收益与净值（全日历）
    ret0 = ret.fillna(0.0)   # 持有期内停牌按 0 收益处理
    group_rets = {g: (W[g] * ret0).sum(axis=1) for g in range(N_GROUPS)}

    # 回测窗口裁剪
    start_dt = (START_DATE or '').strip()
    end_dt = (END_DATE or '').strip()
    if not start_dt:
        start_dt = dates[first_idx[1]]          # 首个换仓日
    if not end_dt:
        end_dt = dates[-1]
    if start_dt > end_dt:
        raise ValueError('START_DATE 不能晚于 END_DATE')

    navs = {g: (1.0 + group_rets[g]).cumprod() for g in range(N_GROUPS)}
    win_rets = {g: group_rets[g].loc[start_dt:end_dt] for g in range(N_GROUPS)}

    rows = []
    for g in range(N_GROUPS):
        m = compute_metrics(win_rets[g])
        rows.append({'分组': 'G%d' % (g + 1), **m})
    ls = group_rets[0] - group_rets[N_GROUPS - 1]        # 多空：G1 - GN
    rows.append({'分组': '多空(G1-GN)', **compute_metrics(ls.loc[start_dt:end_dt])})
    summary = pd.DataFrame(rows)

    print('  [%s] 有效换仓期: %d 期；空组期数: %d' % (name, n_rebalance, empty_group_terms))
    return summary, navs, start_dt, end_dt, n_rebalance


def _report(factor_name, summary, navs, start_dt, end_dt, n_rebalance):
    out_dir = _abspath(OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    prefix = '%s_N%d' % (factor_name, N_GROUPS)

    # 分组绩效 CSV
    perf_path = os.path.join(out_dir, '%s_分组绩效.csv' % prefix)
    summary.to_csv(perf_path, index=False, encoding=CSV_ENCODING)

    # 分组净值 CSV
    curve = pd.DataFrame({'日期': list(navs[0].index)})
    for g in range(N_GROUPS):
        curve['G%d' % (g + 1)] = navs[g].values
    curve = curve[(curve['日期'] >= start_dt) & (curve['日期'] <= end_dt)]
    curve_path = os.path.join(out_dir, '%s_分组净值.csv' % prefix)
    curve.to_csv(curve_path, index=False, encoding=CSV_ENCODING)

    # 控制台打印
    print('-' * 78)
    print('【分组绩效】  %s ~ %s  （%d 个换仓期）' % (start_dt, end_dt, n_rebalance))
    print('-' * 78)
    disp = summary.copy()
    for col in ['累计收益', '年化收益率', '年化波动率', '最大回撤', '卡玛比率']:
        disp[col] = disp[col].map(lambda x: '%.2f%%' % (x * 100.0) if pd.notna(x) else 'nan')
    disp['夏普比率'] = disp['夏普比率'].map(lambda x: '%.2f' % x if pd.notna(x) else 'nan')
    print(disp.to_string(index=False))
    print('-' * 78)
    print('已导出：\n  %s\n  %s' % (perf_path, curve_path))

    if PLOT:
        _plot(curve, prefix, out_dir)


def _plot(curve, prefix, out_dir):
    """画分组净值曲线 + 分组年化收益柱状图。"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from matplotlib import font_manager
    except ImportError:
        print('[提示] 未安装 matplotlib，已跳过画图')
        return

    candidates = ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Heiti SC', 'Noto Sans CJK SC']
    available = {f.name for f in font_manager.fontManager.ttflist}
    hit = next((f for f in candidates if f in available), None)
    plt.rcParams['font.family'] = 'sans-serif'
    cn = bool(hit)
    if hit:
        plt.rcParams['font.sans-serif'] = [hit] + candidates
        plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4', '#9467bd',
              '#8c564b', '#17becf', '#bcbd22', '#7f7f7f', '#e377c2']

    x = pd.to_datetime(curve['日期'])

    # 左图：分组净值
    ax = axes[0]
    for g in range(N_GROUPS):
        col = 'G%d' % (g + 1)
        ax.plot(x, curve[col], label=col, lw=1.4, color=colors[g % len(colors)])
    ax.set_title('分组净值' if cn else 'Group NAV')
    ax.set_ylabel('净值' if cn else 'NAV')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)

    # 右图：分组年化收益（由净值末端反推）
    ax = axes[1]
    ann = []
    for g in range(N_GROUPS):
        col = 'G%d' % (g + 1)
        nav = curve[col].values
        years = len(nav) / ANNUALIZE
        ann.append((nav[-1] / nav[0]) ** (1.0 / years) - 1.0)
    x = np.arange(N_GROUPS)
    ax.bar(x, [a * 100.0 for a in ann], color=[colors[i % len(colors)] for i in range(N_GROUPS)])
    ax.set_xticks(x)
    ax.set_xticklabels(['G%d' % (g + 1) for g in range(N_GROUPS)])
    ax.axhline(0, color='grey', lw=0.8)
    ax.set_title('分组年化收益' if cn else 'Group Annualized Return')
    ax.set_ylabel('年化收益(%)' if cn else 'Ann. Return (%)')
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig_path = os.path.join(out_dir, '%s_分组净值.png' % prefix)
    fig.savefig(fig_path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print('已导出图表：\n  %s' % fig_path)


if __name__ == '__main__':
    run()
