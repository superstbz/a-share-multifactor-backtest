# coding=utf-8
"""
================================================================================
 数据获取（掘金量化 gm.api 版）
--------------------------------------------------------------------------------
 职责：只负责「取数」。
   1. 拉取量价数据（open/high/low/close/volume/amount + 自由流通股本 free_shr）
   2. 拉取市值数据（tot_mv / a_mv，供中性化用）
   3. 按交易日历对齐成宽表（停牌价格前值填充限10天，成交量停牌填0）
   4. 把对齐后的数据落成「一张表」aligned_data.csv，供计算程序直接读取

 用法：直接运行本文件（跑一次即可），之后「因子值以及收益率计算.py」读表计算，
       不必再重新拉数。
    python 量价字段数据获取.py
 运行前提：掘金终端已打开并登录；pip install gm。
================================================================================
"""
from __future__ import print_function, absolute_import

import hashlib
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

from gm.api import *

# 项目根目录的共用归档模块：写结果前把旧结果移入 结果归档/，换参数重跑不丢失
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from 结果归档 import archive_outputs, make_tag  # noqa: E402

warnings.filterwarnings('ignore')

# =====================================================================
# 【配置区】—— 数据相关配置
# =====================================================================
# token：掘金终端「用户-密钥管理」里查看；从环境变量 GM_TOKEN 读取，避免明文提交
set_token(os.environ.get('GM_TOKEN', ''))

STOCK_POOL =       'index:SHSE.000852'                   # 股票池：直接写代码列表（交易所.代码）
# 'index:SHSE.000852'      # 中证1000成分股
# 也可以写指数成分股（区间内成分并集，注意幸存者偏差）：
# STOCK_POOL = 'index:SHSE.000300'      # 沪深300成分股

START_TIME = '2021-01-01 09:00:00'      # 起止时间（history 拉量价用，带时分秒）
END_TIME = '2023-12-31 16:00:00'
START_DATE = '2021-01-01'               # 起止日期（交易日历/市值/成分股用）
END_DATE = '2023-12-31'

FREQUENCY = '1d'                        # 数据频率
ADJUST = ADJUST_POST                   # 复权：ADJUST_PREV 前复权 / ADJUST_POST 后复权 / ADJUST_NONE 不复权

MCAP_FIELD = 'tot_mv'                     # 市值字段: a_mv=流通A股市值 / tot_mv=总市值
# INDUSTRY_MAP_FILE = ''                # 行业映射 CSV，暂不启用
WARMUP_DAYS = 90                       # 暖机期（交易日）：在 START_DATE 之前多拉多少历史数据，
                                        # 用于填满长窗口因子（如 240 日）的回看期，避免正式区间开头整段为 NaN
USE_CACHE = True                        # 缓存原始量价数据，避免重复请求网络

OUTPUT_DIR = 'factor_result'            # 结果输出目录
ALIGNED_FILE = os.path.join(OUTPUT_DIR, 'aligned_data.csv')   # 对齐后落成的一张表（date,symbol,open/high/low/close/volume/amount/vwap/free_shr）


# =====================================================================
# 股票池解析：支持代码列表 或 'index:SHSE.000300' 形式的指数成分
#嗷嗷嗷，写指数要加index，写股票代码就不用他直接返回了
# =====================================================================
def resolve_stock_pool():
    pool = STOCK_POOL
    if isinstance(pool, str) and pool.startswith('index:'):
        index_symbol = pool.split(':', 1)[1]
        try:
            # 新版接口 stk_get_index_constituents 只支持「单日」成分股查询，
            # 旧接口 get_history_constituents 已弃用（返回 list，不再可用）。
            # 用 END_DATE 所在区间最后一个交易日做锚点，取该时点成分股。
            anchor = _last_trade_date()
            df = stk_get_index_constituents(index=index_symbol, trade_date=anchor)
            if df is None or len(df) == 0:
                # 锚定日取不到时兜底：默认最新交易日
                df = stk_get_index_constituents(index=index_symbol)
                anchor = '最新交易日'
            col = 'symbol' if 'symbol' in df.columns else df.columns[0]
            pool = sorted(set(df[col].astype(str).tolist()))
            print('从指数 %s 提取成分股 %d 只（锚定 %s，单时点成分，含幸存者偏差，研究时注意）'
                  % (index_symbol, len(pool), anchor))
        except Exception as e:
            print('指数成分获取失败: %s，请改用代码列表' % e)
            pool = []
    return [str(s).upper() for s in pool]


def _last_trade_date():
    """返回 END_DATE（含）之前最后一个交易日，用于锚定指数成分股查询。"""
    try:
        ds = get_trading_dates(exchange='SHSE', start_date=START_DATE, end_date=END_DATE)
        if ds is not None and len(ds):
            return pd.Timestamp(ds[-1]).strftime('%Y-%m-%d')
    except Exception:
        pass
    return END_DATE


def _pool_key(symbols):
    """股票池稳定标识：缓存文件名带上它，避免换股票池后误命中旧缓存。"""
    return hashlib.md5('|'.join(sorted(symbols)).encode('utf-8')).hexdigest()[:8]


def _fetch_start_date():
    """暖机期起点日期：START_DATE 往前推 WARMUP_DAYS 个交易日（按自然日近似换算）。

    长窗口因子（如 240 日平均换手率）在正式区间开头会有一段 NaN 回看期，
    直接把这段 NaN 算进缺失率会导致股票被误剔除。多拉一段历史，让窗口在
    START_DATE 当天就能填满，之后在 main() 里再切回正式区间即可。
    """
    if WARMUP_DAYS <= 0:
        return START_DATE
    # 交易日 -> 自然日：×7/5，再留 10% 余量，宁可多拉一点
    back_days = int(WARMUP_DAYS * 7.0 / 5.0 * 1.1)
    return (pd.Timestamp(START_DATE) - pd.Timedelta(days=back_days)).strftime('%Y-%m-%d')


# =====================================================================
# 拉取量价数据（如需更多字段，如换手率等，在 fields 里追加）
# =====================================================================
def fetch_price_volume(symbols):
    fetch_start_date = _fetch_start_date()
    fetch_start_time = fetch_start_date + ' 09:00:00'
    cache_file = os.path.join(
        OUTPUT_DIR, 'raw_cache_%s_%s_%s_%s.csv'
        % (FREQUENCY, fetch_start_date.replace('-', ''), END_DATE.replace('-', ''),
           _pool_key(symbols)))
    if USE_CACHE and os.path.exists(cache_file):
        print('命中缓存，直接读取: %s' % cache_file)
        return pd.read_csv(cache_file, parse_dates=['eob'])

    frames, total = [], len(symbols)
    for i, sym in enumerate(symbols):
        try:
            df01 = history(symbol=sym, frequency=FREQUENCY,
                           start_time=fetch_start_time, end_time=END_TIME,
                           fields='symbol,eob,open,high,low,close,volume,amount',
                           adjust=ADJUST, adjust_end_time=END_TIME, df=True)
            if df01 is None or df01.empty:
                print('  [%d/%d] %s 无数据' % (i + 1, total, sym))
                continue
            '''修改内容在这里哦'''
            '''修改内容在这里哦'''
            '''修改内容在这里哦'''
            # ---- 基础指标：自由流通股本 free_shr（算换手率用自由流通股本更标准）----
            df02 = stk_get_daily_basic(symbol=sym, fields='free_shr',
                                       start_date=fetch_start_date, end_date=END_DATE, df=True)
            if df02 is not None and not df02.empty:
                df02['symbol'] = sym
                # 两边日期都转成纯 date，避开时区/格式不一致
                df01['date'] = pd.to_datetime(df01['eob']).dt.date
                df02['date'] = pd.to_datetime(df02['trade_date']).dt.date
                df = pd.merge(df01, df02[['symbol', 'date', 'free_shr']],
                              on=['symbol', 'date'], how='left')
                df = df.drop(columns=['date'])
            else:
                df = df01.copy()
                df['free_shr'] = np.nan
                print('  [%d/%d] %s free_shr 为空' % (i + 1, total, sym))
            frames.append(df)
        except Exception as e:
            print('  [%d/%d] %s 拉取失败: %s' % (i + 1, total, sym, e))
        time.sleep(0.05)                    # 控制请求频率
        if (i + 1) % 50 == 0:
            print('  进度 %d/%d' % (i + 1, total))

    if not frames:
        raise RuntimeError('所有股票均未拉到数据，请检查 token / 掘金终端 / 时间范围')
    raw = pd.concat(frames, ignore_index=True)
    if USE_CACHE:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        raw.to_csv(cache_file, index=False)
    return raw



# =====================================================================
# 数据对齐：按交易日历重建宽表，停牌价格前值填充(限10天)，成交量停牌填0
##本质搞定缺失值
# =====================================================================
def align_data(raw):
    raw = raw.copy()
    raw['date'] = pd.to_datetime(raw['eob']).dt.date
    try:
        cal = get_trading_dates(exchange='SHSE', start_date=_fetch_start_date(), end_date=END_DATE)
        calendar = sorted({pd.Timestamp(d).date() for d in cal})
    except Exception:
        calendar = sorted(raw['date'].unique())

    data = {}
    for field in ['open', 'high', 'low', 'close', 'volume', 'amount', 'free_shr']:
        piv = raw.pivot_table(index='date', columns='symbol',
                              values=field, aggfunc='last')
        piv = piv.reindex(calendar)
        if field == 'volume':
            piv = piv.fillna(0.0)           # 停牌日成交量视为 0
        else:
            piv = piv.ffill(limit=10)       # 价格前值填充，超过 10 天仍缺失则保留 NaN
        data[field] = piv

    # ---- VWAP（成交均价）：按成交量加权的平均成交价 = 当日总成交额 / 当日总成交量 ----
    # 原始字段与来源：amount（成交额）、volume（成交量），均来自 gm.api 的 history 日线数据
    #（即 raw_cache_*.csv 的 amount/volume 两列，不复权原始值）。
    # 处理规则：
    #   1) volume 缺失或为 0（停牌 / 无成交）→ 无真实成交均价，vwap 置 NaN；
    #   2) amount 缺失或为 0（数据异常）→ vwap 置 NaN；
    #   3) 其余情况 vwap = amount / volume，四舍五入保留 4 位小数。
    # 注意：open/high/low/close 为 ADJUST_POST 后复权价，而 amount/volume 为不复权原始值，
    #       故 vwap 是不复权的真实成交均价，与复权价不在同一量纲，使用时需留意。
    vol = data['volume'].astype(float)
    amt = data['amount'].astype(float)
    data['vwap'] = ((amt / vol).where((vol > 0) & (amt > 0))).round(4)

    print('数据对齐完成：%d 个交易日 × %d 只股票'
          % (len(calendar), data['close'].shape[1]))
    return data


# =====================================================================
# 行业数据：暂不启用（当前只做市值中性化，账号也无行业接口权限）
# 恢复方法：取消下方 ''' ''' 块注释 + 恢复 INDUSTRY_MAP_FILE + 恢复调用处
# =====================================================================
'''
def fetch_industry_map(symbols):
    """symbol -> 行业。优先读本地映射 CSV，否则调用新版 stk_get_symbol_industry。"""
    # 1) 本地行业映射（账号无行业数据权限时的兜底，放着即生效）
    path = INDUSTRY_MAP_FILE or os.path.join(OUTPUT_DIR, 'industry_map.csv')
    if os.path.exists(path):
        try:
            _df = pd.read_csv(path, dtype=str)
            cols = {str(c).lower(): c for c in _df.columns}
            s_col = cols.get('symbol')
            i_col = next((cols[k] for k in ('industry', 'industry_name',
                                            'industry_code') if k in cols), None)
            if s_col and i_col:
                out = {str(r[s_col]).upper(): r[i_col]
                       for _, r in _df.iterrows() if pd.notna(r[i_col])}
                if out:
                    print('读取本地行业映射 %d 只: %s' % (len(out), path))
                    return out
        except Exception as e:
            print('本地行业映射读取失败: %s' % e)

    # 2) 掘金新版接口（返回列: symbol, sec_name, industry_code, industry_name）
    try:
        res = stk_get_symbol_industry(symbols=symbols, source='zjh2012', level=1)
        if isinstance(res, pd.DataFrame) and not res.empty:
            ind_col = next((c for c in ('industry_code', 'industry_name')
                            if c in res.columns), None)
            if ind_col and 'symbol' in res.columns:
                print('行业数据: %d 只股票' % len(res))
                return {str(k).upper(): v for k, v in zip(res['symbol'], res[ind_col])}
        print('行业数据返回为空，跳过行业中性化')
    except Exception as e:
        print('行业数据获取失败，跳过行业中性化: %s' % e)
        print('[提示] 若报 2001 无权限，可在 %s 目录放 industry_map.csv 兜底' % OUTPUT_DIR)
    return {}
'''


# =====================================================================
# 市值数据：每日市值宽表（新版 stk_get_daily_mktvalue，按交易日出数，无财报期错配）
# =====================================================================
def fetch_mktcap(symbols):
    """返回 日期 × 股票 的市值宽表；MCAP_FIELD 用 a_mv(流通A股) / tot_mv(总市值)。

    带缓存（USE_CACHE 控制）与进度输出，避免每次重跑都逐只请求掘金、长时间无输出而显得像卡住。
    """
    cache_file = os.path.join(
        OUTPUT_DIR, 'mktcap_cache_%s_%s_%s.csv'
        % (START_DATE.replace('-', ''), END_DATE.replace('-', ''), _pool_key(symbols)))
    if USE_CACHE and os.path.exists(cache_file):
        print('命中市值缓存，直接读取: %s' % cache_file)
        piv = pd.read_csv(cache_file, index_col=0)
        piv.index = pd.to_datetime(piv.index).date
        piv.columns = piv.columns.astype(str)
        return piv.ffill(limit=10)

    frames, total = [], len(symbols)
    print('开始拉取市值数据: %d 只股票（约需数分钟，请耐心等待）' % total)
    for i, sym in enumerate(symbols):
        try:
            df = stk_get_daily_mktvalue(symbol=sym, fields=MCAP_FIELD,
                                        start_date=START_DATE, end_date=END_DATE,
                                        df=True)
            if df is not None and not df.empty:
                frames.append(df)
        except Exception as e:
            print('  [%d/%d] %s 市值获取失败: %s' % (i + 1, total, sym, e))
        time.sleep(0.02)                    # 控制请求频率
        if (i + 1) % 50 == 0:
            print('  市值进度 %d/%d' % (i + 1, total))

    if not frames:
        print('[警告] 市值数据未取到，输出将不含市值列（%s）' % MCAP_FIELD)
        return None
    df = pd.concat(frames, ignore_index=True)
    if MCAP_FIELD not in df.columns or 'trade_date' not in df.columns:
        print('[警告] 市值数据缺少 %s / trade_date 列，输出将不含市值列' % MCAP_FIELD)
        return None
    df['date'] = pd.to_datetime(df['trade_date']).dt.date
    piv = df.pivot_table(index='date', columns='symbol',
                         values=MCAP_FIELD, aggfunc='last')
    if USE_CACHE:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        piv.to_csv(cache_file)
        print('市值缓存已保存: %s' % cache_file)
    print('市值数据: %d 个交易日 x %d 只股票（字段 %s）'
          % (piv.shape[0], piv.shape[1], MCAP_FIELD))
    return piv.ffill(limit=10)


# =====================================================================
# 取数入口：拉取 + 对齐 + 落成一张表
# =====================================================================
def save_aligned_data(data):
    """把对齐后的量价宽表合并成一张长表并保存到 ALIGNED_FILE。

    输出列：date, symbol, open, high, low, close, volume, amount, vwap, free_shr
    （一行 = 某股票在某交易日的一条记录）。「因子值以及收益率计算.py」直接读这张表，
    不再重新拉数、不再重新对齐。
    """
    fields = ['open', 'high', 'low', 'close', 'volume', 'amount', 'vwap', 'free_shr']
    parts = [data[f].stack().rename(f) for f in fields]
    long_df = pd.concat(parts, axis=1).reset_index()
    long_df.columns = ['date', 'symbol'] + fields
    # 写之前先把上次的同名结果归档，避免换参数重跑时覆盖丢失
    archive_outputs(OUTPUT_DIR, ['aligned_data.csv'],
                    tag=make_tag(STOCK_POOL, START_DATE, END_DATE, FREQUENCY),
                    params={'股票池': STOCK_POOL, '区间': '%s ~ %s' % (START_DATE, END_DATE),
                            '频率': FREQUENCY, '复权': str(ADJUST), '市值字段': MCAP_FIELD,
                            '暖机天数': WARMUP_DAYS},
                    script='量价字段数据获取.py')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    long_df.to_csv(ALIGNED_FILE, index=False, encoding='utf-8-sig')
    print('对齐数据已保存: %s（%d 行 = %d 天 × %d 股）'
          % (ALIGNED_FILE, len(long_df), data['close'].shape[0], data['close'].shape[1]))
    return long_df


def main():
    """拉取量价数据 → 对齐 → 保存成一张表。跑一次即可，之后计算程序直接读表。"""
    symbols = resolve_stock_pool()
    if not symbols:
        raise RuntimeError('股票池为空')
    raw = fetch_price_volume(symbols)   # 1. 拉取量价数据
    data = align_data(raw)              # 2. 数据对齐
    save_aligned_data(data)             # 3. 落成一张表


if __name__ == '__main__':
    main()
