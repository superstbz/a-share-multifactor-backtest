# coding=utf-8
"""
================================================================================
 财务数据字段获取（掘金量化 gm.api 版）
--------------------------------------------------------------------------------
 职责：只负责「取财务数据字段」。
   1. 拉取指定财务接口的字段数据（如收入、利润、资产负债等）
   2. 按报告期整理成一张面板数据（长表）
   3. 落成「一张表」finance_data.csv，供后续程序直接读取

 用法：直接运行本文件（跑一次即可），之后计算程序直接读表，
       不必再重新拉数。
    python 基础字段数据获取.py
 运行前提：掘金终端已打开并登录；pip install gm。
================================================================================
"""
from __future__ import print_function, absolute_import

import hashlib
import os
import time
import warnings

import pandas as pd

from gm.api import *

warnings.filterwarnings('ignore')

# =====================================================================
# 【配置区】—— 财务数据相关配置
# =====================================================================
# token：掘金终端「用户-密钥管理」里查看；建议用环境变量 GM_TOKEN 覆盖，避免明文提交
set_token('267dc168c0b4172a4420cb3a6b5a86020b604992')

STOCK_POOL =       'index:SHSE.000852'                   # 股票池：直接写代码列表（交易所.代码）
# 'index:SHSE.000852'      # 中证1000成分股
# 也可以写指数成分股（区间内成分并集，注意幸存者偏差）：
# STOCK_POOL = 'index:SHSE.000300'      # 沪深300成分股

START_DATE = '2021-01-01'               # 起止日期（财务接口按报告期过滤）
END_DATE = '2023-12-31'

FIN_API = 'stk_get_finance_prime'       # 财务数据接口：财务主要指标
                                        # 备选：stk_get_fundamentals_income=利润表 / balance=资产负债表 / cash_flow=现金流量表
# 要提取的财务字段（逗号分隔），字段名请对照掘金「财务主要指标」表，按需增删：
#   ttl_inc_oper  营业总收入         inc_oper     营业收入
#   oper_prof     营业利润           ttl_prof     利润总额
#   net_prof_pcom 归母净利润         eps_basic    基本每股收益
#   ttl_ast       总资产             ttl_liab     总负债
#   ttl_eqy_pcom  归母股东权益
FIN_FIELDS = 'ttl_inc_oper,oper_prof,ttl_prof,net_prof_pcom,ttl_ast,ttl_liab'

USE_CACHE = True                        # 缓存原始财务数据，避免重复请求网络

OUTPUT_DIR = 'factor_result'            # 结果输出目录
FIN_FILE = os.path.join(OUTPUT_DIR, 'finance_data.csv')   # 财务数据落成的一张表（date,symbol,各财务字段）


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


# =====================================================================
# 拉取财务数据（如需更多字段，在 FIN_FIELDS 里追加）
# =====================================================================
def fetch_finance(symbols):
    cache_file = os.path.join(
        OUTPUT_DIR, 'finance_raw_cache_%s_%s_%s_%s.csv'
        % (FIN_API, START_DATE.replace('-', ''), END_DATE.replace('-', ''),
           _pool_key(symbols)))
    if USE_CACHE and os.path.exists(cache_file):
        print('命中缓存，直接读取: %s' % cache_file)
        return pd.read_csv(cache_file)

    frames, total = [], len(symbols)
    for i, sym in enumerate(symbols):
        try:
            # 财务主要指标：收入、利润、资产负债、每股指标等字段
            df = stk_get_finance_prime(symbol=sym, fields=FIN_FIELDS,
                                       start_date=START_DATE, end_date=END_DATE,
                                       df=True)
            if df is None or df.empty:
                print('  [%d/%d] %s 无财务数据' % (i + 1, total, sym))
                continue
            if 'symbol' not in df.columns:
                df['symbol'] = sym
            frames.append(df)
        except Exception as e:
            print('  [%d/%d] %s 拉取失败: %s' % (i + 1, total, sym, e))
        time.sleep(0.05)                    # 控制请求频率
        if (i + 1) % 50 == 0:
            print('  进度 %d/%d' % (i + 1, total))

    if not frames:
        raise RuntimeError('所有股票均未拉到财务数据，请检查 token / 掘金终端 / 时间范围 / FIN_API / FIN_FIELDS')
    raw = pd.concat(frames, ignore_index=True)
    if USE_CACHE:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        raw.to_csv(cache_file, index=False)
    return raw


# =====================================================================
# 数据对齐：按报告期整理面板数据
## 财务数据按财报期发布，不像量价数据需要交易日历对齐，这里只做标准化
# =====================================================================
def align_finance(raw):
    df = raw.copy()

    # 报告期列：不同版本接口命名可能不同（end_date / rpt_date），做兼容识别
    rpt_col = next((c for c in df.columns if str(c).lower() in
                    ('end_date', 'rpt_date', 'rptdate', 'report_date')), None)
    if rpt_col is None:
        print('[警告] 未识别到报告期列，可用列: %s' % list(df.columns))
        rpt_col = df.columns[0]
    df['date'] = pd.to_datetime(df[rpt_col]).dt.date

    df['symbol'] = df['symbol'].astype(str).str.upper()
    df = df.sort_values(['symbol', 'date']).reset_index(drop=True)

    print('财务数据对齐完成：%d 条记录，覆盖 %d 只股票、%d 个报告期'
          % (len(df), df['symbol'].nunique(), df['date'].nunique()))
    return df


# =====================================================================
# 取数入口：拉取 + 对齐 + 落成一张表
# =====================================================================
def save_finance_data(data):
    """把财务数据长表落成一张表 FIN_FILE。

    输出列：date, symbol, 以及 FIN_FIELDS 里配置的各财务字段。
    （一行 = 某股票在某报告期的一条财务记录）
    """
    fields = [f.strip() for f in FIN_FIELDS.split(',') if f.strip()]
    missing = [f for f in fields if f not in data.columns]
    if missing:
        print('[提示] 以下字段在数据中不存在，已跳过: %s' % missing)
    out_cols = ['date', 'symbol'] + [f for f in fields if f in data.columns]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data[out_cols].to_csv(FIN_FILE, index=False, encoding='utf-8-sig')
    print('财务数据已保存: %s（%d 条记录）' % (FIN_FILE, len(data)))
    return data


def main():
    """拉取财务数据字段 → 对齐 → 保存成一张表。跑一次即可，之后计算程序直接读表。"""
    symbols = resolve_stock_pool()
    if not symbols:
        raise RuntimeError('股票池为空')
    raw = fetch_finance(symbols)       # 1. 拉取财务数据
    data = align_finance(raw)          # 2. 数据对齐
    save_finance_data(data)            # 3. 落成一张表


if __name__ == '__main__':
    main()
