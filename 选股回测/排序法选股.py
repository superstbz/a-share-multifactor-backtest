# coding=utf-8
from __future__ import print_function, absolute_import
from gm.api import *

# 掘金终端需要打开，接口取数是通过网络请求的方式
# 设置token：从环境变量 GM_TOKEN 读取（在用户-密钥管理里查看获取），避免明文入库
import os
set_token(os.environ.get('GM_TOKEN', ''))

# =====================================================================
#  排序法多因子选股（名次之和法）
#  --------------------------------------------------------------------
#  核心思路：
#    1) 对每个交易日、每个因子，对全池股票做横截面排名，得到每只股票在该
#       因子上的「名次」（名次 1 = 最好）。
#    2) 把一只股票在所有因子上的名次相加，得到该股票的「名次之和」。
#    3) 按名次之和从小到大排序（和越小越靠前），得到一个序列。
#    4) 把这个序列按股票总市值（tot_mv）等分为 GROUP_NUM 组（默认 3：大/中/小）。
#    5) 每个市值组内，按名次之和取前 TOP_N 只，共 GROUP_NUM * TOP_N 只
#       （默认 3 * 20 = 60 只），作为当期选股结果。
#  --------------------------------------------------------------------
#  调仓规则：
#    - 排序 + 选股 + 换仓 每 REBALANCE_INTERVAL 个交易日进行一次（默认 5，
#      约等于每周一次）。注意：需求里"每天都排序一次"与"每 5 个交易日排序
#      一次"实际是同一件事——排序天天都算、但只在调仓日落地换仓；这里统一
#      按"每 REBALANCE_INTERVAL 个交易日"执行，想每天排序就把该值改成 1。
#    - 每只股票有强制持有期 HOLDING_PERIOD 个交易日（默认 10）：买入后即使
#      跌出选股名单，也必须持有满该天数才允许卖出。
#  --------------------------------------------------------------------
#  数据来源：
#    - 因子值：来自本地单一数据源 CSV（long 格式，含 factor_name 列，一个
#      文件包含全部因子），见下方 DATA_CSV 与 FACTORS。
#    - 市值（tot_mv）：来自掘金接口 stk_get_daily_mktvalue_pt（需打开掘金
#      终端）；也可把 MKT_CAP_CSV 指向一份本地市值表离线跑（便于自测）。
# =====================================================================

import os
import sys

import numpy as np
import pandas as pd

# 项目根目录的共用归档模块：写结果前把旧结果移入 结果归档/，换参数重跑不丢失
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from 结果归档 import archive_outputs, make_tag  # noqa: E402


# =====================================================================
#  【接口 1】因子数据配置 —— 想选几个因子就填几个
#  DATA_CSV 是唯一数据源：一份 long 格式 CSV，必需列：
#    trade_date, symbol, factor_name, factor_value
#  其中 factor_name 是因子标识，一个文件包含全部因子。
# =====================================================================
DATA_CSV = r'../因子构造/factor_result\alpha158_factor_values_long.csv'

# 从 DATA_CSV 中挑选哪些因子参与排名（name 需与 factor_name 列完全一致）。
#  direction 排名方向：'desc' = 因子值越大名次越靠前（越大越好）；
#              'asc'  = 因子值越小名次越靠前（越小越好）。
'''IC为负：asc,
IC为正，dasc
'''
#  ⚠️ direction 请务必按你的因子语义设置，下面是示例，不是标准答案。
FACTORS = [
    {'name': 'MAX10', 'direction': 'dasc'},
{'name': 'QTLU10', 'direction': 'dasc'},{'name': 'RESI20', 'direction': 'asc'},
{'name': 'CNTP20', 'direction': 'dasc'},

]
# ====================================================================
#  【接口 2】选股逻辑的起止时间
#  不同因子的表格起止时间可能不同，这里统一设置「选股逻辑」的运行窗口。
#  实际参与选股的交易日 = 各因子表格日期的并集 ∩ [START_DATE, END_DATE]。
# =====================================================================
START_DATE = '2022-01-06'
END_DATE = '2023-10-01'

# =====================================================================
#  其他可调参数
# =====================================================================
REBALANCE_INTERVAL = 21   # 排序/选股/换仓频率：每 N 个交易日一次（5 ≈ 一周）
HOLDING_PERIOD = 0        # 强制持有期（交易日数）：买入后至少持有 N 天才允许卖出
GROUP_NUM = 3              # 按市值分组的组数（3 = 大/中/小）
TOP_N = 20                 # 每组选取的股票数（最终共 GROUP_NUM * TOP_N 只）
OUTPUT_DIR = 'selection_result'  # 输出目录（相对本脚本所在目录）

# 市值来源：默认 '' 用掘金接口取总市值 tot_mv（需打开掘金终端）；
# 若填本地市值表路径则离线读取（格式同因子表：trade_date, symbol, factor_value=市值）。
MKT_CAP_CSV = ''

# 输出 CSV 的编码：utf-8-sig 让 Excel 打开中文不乱码（推荐保留）。
CSV_ENCODING = 'utf-8-sig'

# =====================================================================
#  内部工具函数
# =====================================================================

_HERE = os.path.dirname(os.path.abspath(__file__))


def _abspath(p):
    """把相对路径解析到本脚本所在目录下（绝对路径原样返回）。"""
    if not p:
        return p
    if os.path.isabs(p):
        return p
    return os.path.join(_HERE, p)


_CHUNK_SIZE = 2000000   # 大数据源分块读取的行数


def load_all_factors(factor_configs):
    """从单一数据源按需加载指定因子，返回 {因子名: (宽表, direction)}。

    数据源为一份 long 格式 CSV（含 factor_name 列，文件可能很大），这里分块
    读取、只保留配置中选中的因子，避免整表载入内存。
    """
    wanted = {cfg['name'] for cfg in factor_configs}
    parts = {name: [] for name in wanted}
    reader = pd.read_csv(
        _abspath(DATA_CSV),
        usecols=['trade_date', 'symbol', 'factor_name', 'factor_value'],
        dtype={'symbol': str, 'factor_name': str},
        encoding='utf-8-sig',
        chunksize=_CHUNK_SIZE,
    )
    for chunk in reader:
        chunk['trade_date'] = chunk['trade_date'].astype(str).str[:10]
        chunk['factor_value'] = pd.to_numeric(chunk['factor_value'], errors='coerce')
        chunk = chunk.dropna(subset=['factor_value'])
        for name in wanted:
            sub = chunk.loc[chunk['factor_name'] == name,
                            ['trade_date', 'symbol', 'factor_value']]
            if len(sub):
                parts[name].append(sub)

    wide_dict = {}
    for cfg in factor_configs:
        name = cfg['name']
        if parts[name]:
            df = pd.concat(parts[name], ignore_index=True)
            df = df.drop_duplicates(subset=['trade_date', 'symbol'], keep='last')
            wide = df.pivot(index='trade_date', columns='symbol', values='factor_value')
        else:
            wide = pd.DataFrame()
        wide_dict[name] = (wide, cfg['direction'])
        print('  已加载因子 [{0}]：{1} 个交易日 × {2} 只股票'.format(
            name, wide.shape[0], wide.shape[1]))
    return wide_dict


def build_trading_calendar(wide_dict, start, end):
    """交易日历 = 各因子日期的并集 ∩ [start, end]，升序。"""
    all_dates = set()
    for wide, _ in wide_dict.values():
        all_dates.update(wide.index.tolist())
    dates = sorted(all_dates)
    dates = [d for d in dates if start <= d <= end]
    return dates


def rank_scores_on_date(date, wide_dict):
    """某交易日的横截面名次之和。

    Args:
        date: 交易日（'YYYY-MM-DD'）
        wide_dict: {因子名: (宽表, direction)}

    Returns:
        Series（index=股票代码, values=名次之和），仅包含「所有因子都有值」的股票。
        若该日期某个因子整体缺失，返回 None（跳过该日）。
    """
    rank_series = {}
    for name, (wide, direction) in wide_dict.items():
        if date not in wide.index:
            return None
        row = wide.loc[date].dropna()
        ascending = (direction == 'asc')
        # method='min'：竞赛排名（并列同分同名次），名次为整数 1、2、3……
        rank_series[name] = row.rank(method='min', ascending=ascending).astype(int)
    rank_df = pd.DataFrame(rank_series)   # 行=股票（按代码对齐），列=因子名
    rank_df = rank_df.dropna(how='any')   # 只保留所有因子都有名次的股票
    score = rank_df.sum(axis=1)
    return score


def group_label(gi, group_num):
    """第 gi 组（0-based，按市值从大到小）的可读标签。"""
    if group_num == 3:
        return ['大市值', '中市值', '小市值'][gi]
    return '组{0}'.format(gi + 1)


def select_by_group(score, tot_mv, group_num, top_n):
    """按市值等分 group_num 组，组内按名次之和取前 top_n。

    Args:
        score: Series（index=股票, values=名次之和）
        tot_mv: Series（index=股票, values=总市值）
        group_num: 分组数
        top_n: 每组选取数量

    Returns:
        (selected_symbols, records)，records 每项为
        (symbol, group_label, rank_sum, group_rank, tot_mv)。
        市值数据缺失导致无法分组时返回 (None, None)。
    """
    mc = tot_mv.reindex(score.index).dropna()
    if mc.empty:
        return None, None
    mc_sorted = mc.sort_values(ascending=False)           # 市值从大到小
    groups = np.array_split(mc_sorted.index.to_numpy(), group_num)
    selected = []
    records = []
    for gi, syms in enumerate(groups):
        gs = score.reindex(syms).sort_values()            # 组内按名次之和升序
        top = gs.head(top_n)
        label = group_label(gi, group_num)
        for rank_pos, sym in enumerate(top.index, start=1):
            selected.append(sym)
            records.append((sym, label, top[sym], rank_pos, mc.get(sym)))
    return selected, records


def get_market_cap(symbols, date, mkt_cap_csv):
    """取某交易日股票的总市值（tot_mv），返回 Series（index=股票代码）。

    离线模式（mkt_cap_csv 非空）读本地市值表；在线模式走掘金接口。
    """
    if mkt_cap_csv:
        mdf = pd.read_csv(
            _abspath(mkt_cap_csv),
            usecols=['trade_date', 'symbol', 'factor_value'],
            dtype={'symbol': str},
            encoding='utf-8-sig',
        )
        mdf['trade_date'] = mdf['trade_date'].astype(str).str[:10]
        mdf['factor_value'] = pd.to_numeric(mdf['factor_value'], errors='coerce')
        row = mdf[mdf['trade_date'] == date]
        return pd.Series(row.set_index('symbol')['factor_value'])
    fin = stk_get_daily_mktvalue_pt(symbols=list(symbols), fields='tot_mv', trade_date=date, df=True)
    if fin is None or len(fin) == 0:
        return pd.Series(dtype=float)
    return pd.Series(fin.set_index('symbol')['tot_mv'].astype(float))


# =====================================================================
#  主流程
# =====================================================================

def run():
    """执行整段选股逻辑，输出「选股结果」与「换仓明细」两个 CSV。"""
    print('=' * 60)
    print('排序法多因子选股 开始运行')
    print('  时间窗口：{0} ~ {1}'.format(START_DATE, END_DATE))
    print('  调仓频率：每 {0} 个交易日；强制持有期：{1} 个交易日'.format(REBALANCE_INTERVAL, HOLDING_PERIOD))
    print('  分组数：{0}；每组取前 {1} 只（共 {2} 只）'.format(GROUP_NUM, TOP_N, GROUP_NUM * TOP_N))
    print('-' * 60)

    # 1) 加载因子
    print('加载因子数据：')
    wide_dict = load_all_factors(FACTORS)
    if not wide_dict:
        raise RuntimeError('FACTORS 为空，请先配置至少一个因子。')

    # 1.5) 覆盖交集诊断（名次之和要求每只股票在所有因子上都有名次）
    symbol_sets = [set(wide.columns) for wide, _ in wide_dict.values()]
    common_symbols = set.intersection(*symbol_sets) if symbol_sets else set()
    print('各因子表股票覆盖交集：{0} 只'.format(len(common_symbols)))
    if len(common_symbols) == 0:
        print('  ⚠️ 各因子表的股票没有任何重叠，选股结果将为空！')
        print('  ⚠️ 请确保所有因子表覆盖「同一池股票」（名次之和法要求每只股票在全部因子上都有值）。')

    # 2) 交易日历与调仓日
    dates = build_trading_calendar(wide_dict, START_DATE, END_DATE)
    if not dates:
        raise RuntimeError('在给定时间窗口内没有可用的交易日，请检查因子表与起止时间。')
    rebalance_dates = dates[::REBALANCE_INTERVAL]
    date_to_idx = {d: i for i, d in enumerate(dates)}
    print('交易日总数：{0}；调仓日数：{1}'.format(len(dates), len(rebalance_dates)))
    print('-' * 60)

    # 3) 主循环
    holdings = {}            # symbol -> 买入日（调仓日）
    sel_records = []         # 选股结果
    trade_records = []       # 换仓明细
    mktcap_fail = 0

    for date in rebalance_dates:
        score = rank_scores_on_date(date, wide_dict)
        if score is None:
            print('  [{0}] 跳过：该日缺少某个因子的数据'.format(date))
            continue
        if score.empty:
            print('  [{0}] 跳过：该日各因子没有共同股票'.format(date))
            continue
        if len(score) < GROUP_NUM * TOP_N:
            print('  [{0}] ⚠️ 当日参与排名的股票仅 {1} 只，不足 {2} 只（各因子表的股票覆盖不一致，见文末说明）'
                  .format(date, len(score), GROUP_NUM * TOP_N))

        try:
            tot_mv = get_market_cap(score.index.tolist(), date, MKT_CAP_CSV)
        except Exception as exc:   # 掘金终端未打开 / 取数失败等
            mktcap_fail += 1
            print('  [{0}] 取市值失败，跳过：{1}'.format(date, exc))
            continue

        selected, records = select_by_group(score, tot_mv, GROUP_NUM, TOP_N)
        if selected is None:
            print('  [{0}] 跳过：该日无有效市值数据'.format(date))
            continue
        target = set(selected)

        # 记录选股结果
        for sym, label, rank_sum, group_rank, mv in records:
            sel_records.append([date, sym, label, rank_sum, group_rank, mv])

        # 换仓：先卖（跌出名单且持有期满），再买（新入选）
        for sym in list(holdings.keys()):
            if sym not in target:
                held_days = date_to_idx[date] - date_to_idx[holdings[sym]]
                if held_days >= HOLDING_PERIOD:
                    trade_records.append([date, '卖出', sym, '跌出选股名单且持有期满'])
                    del holdings[sym]
                else:
                    trade_records.append([date, '强制持有', sym, '跌出名单但持有期未满'])
        for sym in target:
            if sym not in holdings:
                holdings[sym] = date
                trade_records.append([date, '买入', sym, '新入选'])

        print('  [{0}] 选入 {1} 只，当前持仓 {2} 只'.format(date, len(selected), len(holdings)))

    # 4) 写出结果
    factor_names = ('%s等%d个因子' % (FACTORS[0]['name'], len(FACTORS))
                    if len(FACTORS) > 1 else FACTORS[0]['name'])
    archive_outputs(_abspath(OUTPUT_DIR), ['选股结果.csv', '换仓明细.csv'],
                    tag=make_tag(factor_names, 'G%d_TOP%d' % (GROUP_NUM, TOP_N), START_DATE, END_DATE),
                    params={'因子': ', '.join('%s(%s)' % (f['name'], f['direction']) for f in FACTORS),
                            '区间': '%s ~ %s' % (START_DATE, END_DATE),
                            '市值分组数': GROUP_NUM, '每组只数': TOP_N,
                            '换仓间隔': REBALANCE_INTERVAL, '强制持有期': HOLDING_PERIOD,
                            '市值来源': MKT_CAP_CSV or '掘金接口'},
                    script='排序法选股.py')
    os.makedirs(_abspath(OUTPUT_DIR), exist_ok=True)

    sel_df = pd.DataFrame(
        sel_records,
        columns=['换仓日', '股票代码', '市值分组', '名次之和', '组内名次', '总市值(tot_mv)'],
    )
    sel_path = os.path.join(_abspath(OUTPUT_DIR), '选股结果.csv')
    sel_df.to_csv(sel_path, index=False, encoding=CSV_ENCODING)

    trade_df = pd.DataFrame(
        trade_records,
        columns=['换仓日', '动作', '股票代码', '说明'],
    )
    trade_path = os.path.join(_abspath(OUTPUT_DIR), '换仓明细.csv')
    trade_df.to_csv(trade_path, index=False, encoding=CSV_ENCODING)

    print('=' * 60)
    print('运行完成。')
    print('  选股结果：{0}'.format(sel_path))
    print('  换仓明细：{0}'.format(trade_path))
    print('  最终持仓 {0} 只'.format(len(holdings)))
    if mktcap_fail:
        print('  ⚠️ 有 {0} 个调仓日因取市值失败被跳过，请确认掘金终端已打开'.format(mktcap_fail))
    print('=' * 60)


if __name__ == '__main__':
    run()
