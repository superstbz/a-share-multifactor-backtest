# coding=utf-8
"""
================================================================================
 财务字段数据获取（掘金量化 gm.api 版）
--------------------------------------------------------------------------------
 职责：只负责「取财务字段数据」。
   1. 掘金全部股票财务字段获取函数都写在本文件（见下方 API_FUNCS 注册表）
   2. 配置 FIN_API 选接口、FIN_FIELDS 选字段，要哪个取哪个
   3. 落成「一张表」finance_data.csv（date, symbol, 各财务字段）
      —— 与量价字段数据表 aligned_data.csv 结构相同（日期 + 股票代码 + 字段列）

 用法：改【配置区】后直接运行（跑一次即可），之后计算程序直接读表：
    python 财务字段数据获取.py
 运行前提：掘金终端已打开并登录；pip install gm。
================================================================================
"""
from __future__ import print_function, absolute_import

import hashlib
import os
import sys
import time
import warnings

import pandas as pd

from gm.api import *

# 股票池统一从 CSV 加载（loader 复用 量价字段数据获取.py 里的实现）
from 量价字段数据获取 import load_stock_pool_from_csv  # noqa: E402

# 项目根目录的共用归档模块：写结果前把旧结果移入 结果归档/，换参数重跑不丢失
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from 结果归档 import archive_outputs  # noqa: E402

warnings.filterwarnings('ignore')

# =====================================================================
# 【配置区】—— 财务数据相关配置
# =====================================================================
# token：掘金终端「用户-密钥管理」里查看；从环境变量 GM_TOKEN 读取，避免明文提交
set_token(os.environ.get('GM_TOKEN', ''))

STOCK_POOL = ''                          # 旧：直接写代码列表或 'index:...'；留空则改用下方 STOCK_POOL_CSV
STOCK_POOL_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              '..', '股票池构建', 'stock_pool_20240628.csv')   # 股票池统一从这里读（列：stock_code）

START_DATE = '2021-01-01'               # 起止日期（财务接口按报告期过滤）
END_DATE = '2023-12-31'

# 用哪个接口（掘金全部股票财务字段获取函数，见下方 API_FUNCS 注册表）：
#   stk_get_finance_prime          财务主要指标（收入/利润/资产负债/每股指标）
#   stk_get_finance_deriv          财务衍生指标（ROE/ROA/毛利率等比率类）
#   stk_get_fundamentals_income    利润表
#   stk_get_fundamentals_balance   资产负债表
#   stk_get_fundamentals_cashflow  现金流量表
#   stk_get_daily_valuation        每日估值指标（日频：pe/pb/ps/pcf 等）
FIN_API = 'stk_get_finance_prime'

# 要提取的财务字段（逗号分隔），字段名对照掘金各接口的字段说明，按需增删：
#   财务主要指标常用：ttl_inc_oper 营业总收入 / oper_prof 营业利润 / ttl_prof 利润总额
#                     net_prof_pcom 归母净利润 / eps_basic 基本每股收益
#                     ttl_ast 总资产 / ttl_liab 总负债 / ttl_eqy_pcom 归母股东权益
#   每日估值指标常用：pe / pb / ps / pcf / total_mv / circ_mv
FIN_FIELDS = 'ttl_inc_oper,oper_prof,ttl_prof,net_prof_pcom,ttl_ast,ttl_liab'

# 报告期 / 数据类型（一般不用改；含义见掘金文档）：
#   rpt_type:  0=合并报表(默认) 1=母公司
#   data_type: 0=本报告期 1=年初至今累计
RPT_TYPE = None
DATA_TYPE = None

USE_CACHE = True                        # 缓存原始财务数据，避免重复请求网络

OUTPUT_DIR = 'factor_result'            # 结果输出目录
FIN_FILE = os.path.join(OUTPUT_DIR, 'finance_data.csv')   # 财务数据落成的一张表（date,symbol,各财务字段）


# =====================================================================
# 股票池解析：支持代码列表 或 'index:SHSE.000300' 形式的指数成分
#嗷嗷嗷，写指数要加index，写股票代码就不用他直接返回了
# =====================================================================
def resolve_stock_pool():
    # 优先从 CSV 读取股票池（统一入口，改文件即可换池）
    if STOCK_POOL_CSV:
        return load_stock_pool_from_csv(STOCK_POOL_CSV)
    pool = STOCK_POOL
    if isinstance(pool, str) and pool.startswith('index:'):
        index_symbol = pool.split(':', 1)[1]
        try:
            # 新版接口 stk_get_index_constituents 只支持「单日」成分股查询，
            # 旧接口 get_history_constituents 已弃用（返回 list，不再可用）。
            # 锚点取 START_DATE 后第一个交易日：只用起点当天已知的成分，避免前视。
            anchor = _first_trade_date()
            df = stk_get_index_constituents(index=index_symbol, trade_date=anchor)
            if df is None or len(df) == 0:
                # 锚定日取不到时兜底：退回最新交易日（含前视，仅应急）
                print('[警告] %s 取不到成分股，兜底改用最新成分（含前视，仅应急）' % anchor)
                df = stk_get_index_constituents(index=index_symbol)
                anchor = '最新交易日（含前视）'
            col = 'symbol' if 'symbol' in df.columns else df.columns[0]
            pool = sorted(set(df[col].astype(str).tolist()))
            print('从指数 %s 提取成分股 %d 只（锚定 %s，起点单时点成分；忽略期间调仓，无前视）'
                  % (index_symbol, len(pool), anchor))
        except Exception as e:
            print('指数成分获取失败: %s，请改用代码列表' % e)
            pool = []
    return [str(s).upper() for s in pool]


def _first_trade_date():
    """返回 START_DATE（含）之后第一个交易日，用于锚定指数成分股查询（无前视）。"""
    try:
        ds = get_trading_dates(exchange='SHSE', start_date=START_DATE, end_date=END_DATE)
        if ds is not None and len(ds):
            return pd.Timestamp(ds[0]).strftime('%Y-%m-%d')
    except Exception:
        pass
    return START_DATE


def _pool_key(symbols):
    """股票池稳定标识：缓存文件名带上它，避免换股票池后误命中旧缓存。"""
    return hashlib.md5('|'.join(sorted(symbols)).encode('utf-8')).hexdigest()[:8]


# =====================================================================
# 拉取财务数据：逐股循环调用掘金接口
# =====================================================================
def _fetch_loop(symbols, api_func, label):
    """逐股调用掘金财务接口，返回拼接长表。

    api_func: 掘金接口函数（下方 API_FUNCS 注册表里那 6 个）
    label:    接口中文名（打印进度用）
    """
    frames, total = [], len(symbols)
    for i, sym in enumerate(symbols):
        try:
            if api_func is stk_get_daily_valuation:
                # 每日估值指标：只有 start/end_date，没有报告期参数
                df = api_func(symbol=sym, fields=FIN_FIELDS,
                              start_date=START_DATE, end_date=END_DATE, df=True)
            else:
                df = api_func(symbol=sym, fields=FIN_FIELDS, rpt_type=RPT_TYPE,
                              data_type=DATA_TYPE, start_date=START_DATE,
                              end_date=END_DATE, df=True)
            if df is None or df.empty:
                print('  [%d/%d] %s 无%s数据' % (i + 1, total, sym, label))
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
        raise RuntimeError('所有股票均未拉到%s数据，请检查 token / 掘金终端 / 时间范围 / FIN_API / FIN_FIELDS' % label)
    return pd.concat(frames, ignore_index=True)


# =====================================================================
# 掘金全部股票财务字段获取函数（配置 FIN_API 选哪个就用哪个）
# =====================================================================
def fetch_finance_prime(symbols):
    """财务主要指标：收入、利润、资产负债、每股指标等"""
    return _fetch_loop(symbols, stk_get_finance_prime, '财务主要指标')


def fetch_finance_deriv(symbols):
    """财务衍生指标：ROE / ROA / 毛利率等比率类"""
    return _fetch_loop(symbols, stk_get_finance_deriv, '财务衍生指标')


def fetch_income(symbols):
    """利润表"""
    return _fetch_loop(symbols, stk_get_fundamentals_income, '利润表')


def fetch_balance(symbols):
    """资产负债表"""
    return _fetch_loop(symbols, stk_get_fundamentals_balance, '资产负债表')


def fetch_cashflow(symbols):
    """现金流量表"""
    return _fetch_loop(symbols, stk_get_fundamentals_cashflow, '现金流量表')


def fetch_daily_valuation(symbols):
    """每日估值指标（日频）：pe / pb / ps / pcf 等"""
    return _fetch_loop(symbols, stk_get_daily_valuation, '每日估值指标')


API_FUNCS = {
    'stk_get_finance_prime':         fetch_finance_prime,
    'stk_get_finance_deriv':         fetch_finance_deriv,
    'stk_get_fundamentals_income':   fetch_income,
    'stk_get_fundamentals_balance':  fetch_balance,
    'stk_get_fundamentals_cashflow': fetch_cashflow,
    'stk_get_daily_valuation':       fetch_daily_valuation,
}


def fetch_finance(symbols):
    """按 FIN_API 调用对应接口拉取，带缓存（接口名进缓存文件名，换接口不会误命中）。"""
    if FIN_API not in API_FUNCS:
        raise RuntimeError('FIN_API 未识别: %s，可选: %s' % (FIN_API, list(API_FUNCS)))
    cache_file = os.path.join(
        OUTPUT_DIR, 'finance_raw_cache_%s_%s_%s_%s.csv'
        % (FIN_API, START_DATE.replace('-', ''), END_DATE.replace('-', ''),
           _pool_key(symbols)))
    if USE_CACHE and os.path.exists(cache_file):
        print('命中缓存，直接读取: %s' % cache_file)
        return pd.read_csv(cache_file)
    raw = API_FUNCS[FIN_API](symbols)
    if USE_CACHE:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        raw.to_csv(cache_file, index=False)
    return raw


# =====================================================================
# 数据对齐：按日期整理面板数据
## 财务报表按报告期发布、每日估值按交易日，这里统一成 date 列
# =====================================================================
def align_finance(raw):
    df = raw.copy()

    # 日期列：不同接口命名不同（报告期 end_date/rpt_date、每日估值 trade_date），做兼容识别
    rpt_col = next((c for c in df.columns if str(c).lower() in
                    ('end_date', 'rpt_date', 'rptdate', 'report_date',
                     'pub_date', 'trade_date', 'date')), None)
    if rpt_col is None:
        print('[警告] 未识别到日期列，可用列: %s' % list(df.columns))
        rpt_col = df.columns[0]
    df['date'] = pd.to_datetime(df[rpt_col]).dt.date

    df['symbol'] = df['symbol'].astype(str).str.upper()
    df = df.sort_values(['symbol', 'date']).reset_index(drop=True)

    print('财务数据对齐完成：%d 条记录，覆盖 %d 只股票、%d 个日期'
          % (len(df), df['symbol'].nunique(), df['date'].nunique()))
    return df


# =====================================================================
# 取数入口：拉取 + 对齐 + 落成一张表
# =====================================================================
def save_finance_data(data):
    """把财务数据长表落成一张表 FIN_FILE。

    输出列：date, symbol, 以及 FIN_FIELDS 里配置的各财务字段。
    （一行 = 某股票在某报告期 / 交易日的一条财务记录；
      与量价表 aligned_data.csv 同构：日期 + 股票代码 + 字段列）
    """
    fields = [f.strip() for f in FIN_FIELDS.split(',') if f.strip()]
    missing = [f for f in fields if f not in data.columns]
    if missing:
        print('[提示] 以下字段在数据中不存在，已跳过: %s' % missing)
    out_cols = ['date', 'symbol'] + [f for f in fields if f in data.columns]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data[out_cols].to_csv(FIN_FILE, index=False, encoding='utf-8-sig')
    archive_outputs(OUTPUT_DIR, ['finance_data.csv'], script='财务字段数据获取.py')
    print('财务数据已保存: %s（%d 条记录）' % (FIN_FILE, len(data)))
    return data


def main():
    """拉取财务字段数据 → 对齐 → 保存成一张表。跑一次即可，之后计算程序直接读表。"""
    symbols = resolve_stock_pool()
    if not symbols:
        raise RuntimeError('股票池为空')
    raw = fetch_finance(symbols)       # 1. 按 FIN_API 拉取财务字段
    data = align_finance(raw)          # 2. 数据对齐
    save_finance_data(data)            # 3. 落成一张表


if __name__ == '__main__':
    main()
