# coding=utf-8
"""
================================================================================
 财务字段数据获取（掘金量化 gm.api 版）
--------------------------------------------------------------------------------
 职责：只负责「取财报因子所需字段」（按基本面因子机理）。
   1. 字段来自四类数据，覆盖盈利 / 成长 / 营运效率 / 盈利质量 / 现金流 / 估值 / 股权因子：
      - 利润表 / 资产负债表 / 现金流量表（财报三表，报告期累计值，算 TTM/同比/环比/SUE 用）
      - 财务衍生指标（ROE/ROA/ROIC/毛利率/周转率/同比/有息负债/EBITDA 等预计算值）
      - 每日估值（pe/pb/ps/pcf/peg/股息率）
      - 每日市值（总/流通市值、企业价值 EV、企业倍数 EV/EBITDA）
   2. 落成两张表（与量价表 aligned_data.csv 同构：日期 + 股票代码 + 字段列）：
      - finance_data.csv    —— 报告期数据（date=报告期, symbol, 三表+衍生字段）
      - valuation_data.csv  —— 交易日数据（date=交易日, symbol, 估值+市值字段）

 用法：改【配置区】后直接运行（跑一次即可），之后因子计算程序直接读表：
    python 财务字段数据获取.py
 运行前提：掘金终端已打开并登录；pip install gm。

 字段 ↔ 因子对应（图片里的基本面因子机理）：
   盈利能力  GROA/ROA/ROE/ROIC/GPM/扣非ROE → 三表 net_prof/ttl_ast/ttl_eqy + 衍生 roe/roa/roic/sale_gpm/roe_cut
   成长能力  EPS/净利/营收/营业利润/利润总额/现金流同比 → 衍生 *_yoy 字段；三表绝对量(算环比 QOQ/SUE)
   营运效率  ATO/CATO/FATO/INVT/RATO/OPTO 周转率 → 衍生 *_turnover_rate 字段
   盈利质量  ACC/CFOA/CFSALE/CF_LIAB/CFOR → 三表 net_prof/net_cf_oper/ttl_ast + 衍生 net_cf_oper_oi/np 等
   现金流    OCF 相关 → 现金流量表 net_cf_oper/net_cf_inv/net_cf_fin
   估值/股权 BP/EP/SP/NCF/OCFP/PEG/股息率/市值/企业价值 → 每日估值 pe_ttm/pb_lyr/ps_ttm/... + 市值 tot_mv/a_mv/ev/ev_ebitda
   一致预期  EEO/EEP/FORE_*/RatingChange → 需另配分析师一致预期数据源，掘金财报接口不提供，不在本脚本范围
================================================================================
"""
from __future__ import print_function, absolute_import

import hashlib
import os
import time
import warnings

import pandas as pd

from gm.api import *

# 股票池统一从 CSV 加载（loader 复用 量价字段数据获取.py 里的实现）
from 量价字段数据获取 import load_stock_pool_from_csv  # noqa: E402

warnings.filterwarnings('ignore')

# =====================================================================
# 【配置区】—— 财务数据相关配置
# =====================================================================
# token：掘金终端「用户-密钥管理」里查看；从环境变量 GM_TOKEN 读取，避免明文提交
set_token(os.environ.get('GM_TOKEN', ''))

STOCK_POOL = ''                          # 旧：直接写代码列表或 'index:...'；留空则改用下方 STOCK_POOL_CSV
STOCK_POOL_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              '..', '股票池构建', 'csi_bank_constituents_2016-2017.csv')   # 股票池统一从这里读（列：stock_code）

START_DATE = '2016-01-01'               # 起止日期（财报接口按报告期过滤；估值/市值按交易日过滤）
END_DATE = '2017-12-31'
WARMUP_YEARS = 5                        # 暖机年数：报告期数据多拉 WARMUP_YEARS 年前的历史，
                                         # 供 TTM(1年)/同比(1年)/SUE(2年)/3Y/5Y复合增速(5年) 回看；
                                         # 只算 TTM/同比可改为 1。估值/市值按交易日，无暖机。

# 报告期 / 数据类型（一般不用改，留 None 取默认）：
#   rpt_type: 报表类型过滤，None=不限（1=一季报 6=中报 9=前三季报 12=年报）
#   data_type: 数据类型，None=当期合并调整（101合并原始 102合并调整 201母公司原始 202母公司调整）
RPT_TYPE = None
DATA_TYPE = None

MAX_FIELDS = 20                         # 单次接口调用字段数上限（掘金限制，超过则自动分批）
USE_CACHE = True                        # 缓存原始数据，避免重复请求网络

OUTPUT_DIR = 'factor_value'             # 结果输出目录
FIN_FILE = os.path.join(OUTPUT_DIR, 'finance_data.csv')     # 报告期数据（date=报告期, symbol, 三表+衍生字段）
VAL_FILE = os.path.join(OUTPUT_DIR, 'valuation_data.csv')   # 交易日数据（date=交易日, symbol, 估值+市值字段）

# ---------------------------------------------------------------------
# 报告期数据：财报三表 + 财务衍生指标（按报告期出数，合并成一张 finance_data.csv）
# 注释掉某行 = 不拉该接口。字段名对照掘金各接口字段说明，按需增删。
# ---------------------------------------------------------------------
STATEMENT_FIELDS = {
    # 利润表：盈利/成长/估值的绝对量（用于 TTM、同比、环比、SUE 计算）
    'stk_get_fundamentals_income': (
        'inc_oper,ttl_inc_oper,cost_oper,ttl_cost_oper,exp_fin,int_fee,exp_int,'
        'oper_prof,ttl_prof,inc_tax,net_prof,net_prof_pcom,min_int_inc,eps_base'
    ),
    # 资产负债表：资产/负债/权益明细（周转率、偿债、账面市值比 BP 的分母等）
    'stk_get_fundamentals_balance': (
        'ttl_ast,ttl_cur_ast,mny_cptl,acct_rcv,invt,fix_ast,'
        'ttl_liab,ttl_cur_liab,acct_pay,ttl_eqy,ttl_eqy_pcom,min_sheqy'
    ),
    # 现金流量表：经营/投资/筹资现金流 + 折旧摊销（EBITDA 反推、现金流质量）
    'stk_get_fundamentals_cashflow': (
        'net_cf_oper,net_cf_inv,net_cf_fin,depr_oga_cba,amort_intg_ast,amort_lt_exp_ppay'
    ),
    # 财务衍生指标：预计算的比率 / 同比 / 周转率 / 有息负债 / EBITDA（多数因子直接取自这里）
    'stk_get_finance_deriv': (
        # 盈利
        'roe,roe_weight,roe_avg,roe_cut,roe_weight_cut,roe_cut_avg,roe_ann,'
        'roa,jroa,roic,sale_gpm,sale_npm,gross_prof,'
        'ebit,ebitda,ebit_inverse,ebitda_inverse,net_prof_cut,nr_prof_loss,'
        'eps_basic,eps_dil,eps_dil2,eps_basic_cut,eps_dil_cut,'
        'bps,net_cf_oper_ps,ebit_ps,ebitda_ps,ttl_inc_oper_ps,inc_oper_ps,'
        # 资本 / 债务
        'int_debt,work_cptl,net_work_cptl,cur_depr_amort,'
        # 成长（同比）
        'ttl_inc_oper_yoy,inc_oper_yoy,oper_prof_yoy,ttl_prof_yoy,net_prof_yoy,'
        'net_prof_pcom_yoy,net_prof_pcom_cut_yoy,net_cf_oper_yoy,roe_yoy,'
        'net_asset_yoy,ttl_liab_yoy,ttl_asset_yoy,eps_bas_yoy,eps_dil_yoy,'
        # 周转率（营运效率）
        'inv_turnover_rate,acct_rcv_turnover_rate,curr_ast_turnover_rate,'
        'fix_ast_turnover_rate,ttl_ast_turnover_rate,acct_pay_turnover_rate,'
        # 现金流质量 / 偿债 / 结构
        'net_cf_oper_oi,net_cf_oper_np,net_cf_oper_oni,cash_rcv_sale_oi,'
        'net_cf_oper_tl,net_cf_oper_int_debt,net_cf_oper_curr_liab,ebit_int_cover,'
        'ast_liab_rate,curr_rate,quick_rate,cash_rate,liab_eqy_rate,eqy_mult,fcff,fcfe'
    ),
}

# ---------------------------------------------------------------------
# 交易日数据：每日估值 + 每日市值（按交易日出数，合并成一张 valuation_data.csv）
# 估值字段无「裸」pe/pb/ps/pcf，必须带后缀；市值(tot_mv/a_mv/ev)在 mktvalue 接口，不在 valuation 里。
# ---------------------------------------------------------------------
VALUATION_FIELDS = {
    'stk_get_daily_valuation': (
        'pe_ttm,pe_lyr,pe_mrq,pe_ttm_cut,'
        'pb_lyr,pb_mrq,'
        'ps_ttm,ps_lyr,ps_mrq,'
        'pcf_ttm_oper,pcf_ttm_ncf,pcf_lyr_oper,pcf_lyr_ncf,'
        'peg_lyr,peg_1q,peg_2q,peg_3q,'
        'dy_ttm,dy_lfy'
    ),
    'stk_get_daily_mktvalue': (
        'tot_mv,a_mv,a_mv_ex_ltd,ev,ev_ex_curr,ev_ebitda'
    ),
}

# 掘金接口注册表（api 名 → 接口函数）。finance_prime 可选，但字段已被三表+衍生覆盖，默认不拉。
API_FUNCS = {
    'stk_get_finance_prime':         stk_get_finance_prime,
    'stk_get_finance_deriv':         stk_get_finance_deriv,
    'stk_get_fundamentals_income':   stk_get_fundamentals_income,
    'stk_get_fundamentals_balance':  stk_get_fundamentals_balance,
    'stk_get_fundamentals_cashflow': stk_get_fundamentals_cashflow,
    'stk_get_daily_valuation':       stk_get_daily_valuation,
    'stk_get_daily_mktvalue':        stk_get_daily_mktvalue,
}

API_LABELS = {
    'stk_get_finance_prime':         '财务主要指标',
    'stk_get_finance_deriv':         '财务衍生指标',
    'stk_get_fundamentals_income':   '利润表',
    'stk_get_fundamentals_balance':  '资产负债表',
    'stk_get_fundamentals_cashflow': '现金流量表',
    'stk_get_daily_valuation':       '每日估值指标',
    'stk_get_daily_mktvalue':        '每日市值指标',
}

# 每日出数（按交易日，无报告期参数）的接口；其余为按报告期出数
DAILY_APIS = {'stk_get_daily_valuation', 'stk_get_daily_mktvalue'}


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


def _fetch_start_date():
    """报告期数据拉取起点：START_DATE 往前推 WARMUP_YEARS 年，给 TTM/同比/CAGR/SUE 暖机。"""
    if WARMUP_YEARS <= 0:
        return START_DATE
    return (pd.Timestamp(START_DATE) - pd.DateOffset(years=WARMUP_YEARS)).strftime('%Y-%m-%d')


def _pool_key(symbols):
    """股票池稳定标识：缓存文件名带上它，避免换股票池后误命中旧缓存。"""
    return hashlib.md5('|'.join(sorted(symbols)).encode('utf-8')).hexdigest()[:8]


def _fields_key(fields):
    """字段配置稳定标识：换字段后缓存不误命中。"""
    return hashlib.md5(fields.encode('utf-8')).hexdigest()[:8]


# =====================================================================
# 拉取财务数据：逐股循环调用掘金接口
# =====================================================================
def _date_col(df, is_daily):
    """识别日期列：财报三表/衍生 → 报告期 end_date/rpt_date；每日估值/市值 → 交易日 trade_date。"""
    cands = ('trade_date', 'date', 'eob') if is_daily \
        else ('end_date', 'rpt_date', 'rptdate', 'report_date', 'pub_date', 'date')
    lower = [str(c).lower() for c in df.columns]
    for c in cands:
        if c in lower:
            return df.columns[lower.index(c)]
    print('[警告] 未识别到日期列，可用列: %s' % list(df.columns))
    return df.columns[0]


def _fetch_loop(symbols, api_func, fields, label, is_daily):
    """逐股调用掘金财务接口，返回拼接长表（带缓存 + 进度）。

    api_func: 掘金接口函数（API_FUNCS 注册表里的）
    fields:   逗号分隔的字段串
    label:    接口中文名（打印进度用）
    is_daily: True=按交易日（估值/市值，无报告期参数）；False=按报告期（三表/衍生）
    """
    fetch_start = START_DATE if is_daily else _fetch_start_date()
    cache_file = os.path.join(
        OUTPUT_DIR, 'fin_cache_v2_%s_%s_%s_%s_%s.csv'
        % (api_func.__name__, fetch_start.replace('-', ''), END_DATE.replace('-', ''),
           _pool_key(symbols), _fields_key(fields)))
    if USE_CACHE and os.path.exists(cache_file):
        print('命中缓存，直接读取: %s' % cache_file)
        return pd.read_csv(cache_file)

    field_list = [f.strip() for f in fields.split(',') if f.strip()]
    # 掘金限制单次最多 MAX_FIELDS 个字段，超过则分批调用再按 (symbol, 日期列) 合并
    chunks = [field_list[i:i + MAX_FIELDS] for i in range(0, len(field_list), MAX_FIELDS)]

    frames, total = [], len(symbols)
    for i, sym in enumerate(symbols):
        try:
            parts = []
            for chunk in chunks:
                cf = ','.join(chunk)
                if is_daily:
                    # 每日估值 / 每日市值：只有 start/end_date，没有报告期参数
                    d = api_func(symbol=sym, fields=cf,
                                 start_date=fetch_start, end_date=END_DATE, df=True)
                else:
                    d = api_func(symbol=sym, fields=cf, rpt_type=RPT_TYPE,
                                 data_type=DATA_TYPE, start_date=fetch_start,
                                 end_date=END_DATE, df=True)
                if d is not None and not d.empty:
                    parts.append(d)
            if not parts:
                print('  [%d/%d] %s 无%s数据' % (i + 1, total, sym, label))
                continue
            # 第一批为基准；后续批去掉公告日后按 (symbol, 日期列) 外连接合并
            base = parts[0]
            if 'symbol' not in base.columns:
                base['symbol'] = sym
            if not is_daily and 'pubdate' in base.columns:
                base = base.rename(columns={'pubdate': 'pub_date'})
            dcol = _date_col(base, is_daily)
            df = base
            for d in parts[1:]:
                if 'symbol' not in d.columns:
                    d['symbol'] = sym
                if not is_daily and 'pubdate' in d.columns:
                    d = d.rename(columns={'pubdate': 'pub_date'})
                d = d.drop(columns=['pub_date'], errors='ignore')
                df = df.merge(d, on=['symbol', dcol], how='outer')
            # 只保留日期列 + 需要的字段，避免不同接口返回列不一致
            keep = ['symbol', dcol] + field_list
            if not is_daily and 'pub_date' in df.columns:
                keep.append('pub_date')   # 报告期数据额外保留公告日，供下游按公告日滞后映射
            keep = [c for c in keep if c in df.columns]
            frames.append(df[keep])
        except Exception as e:
            print('  [%d/%d] %s 拉取失败: %s' % (i + 1, total, sym, e))
        time.sleep(0.05)                    # 控制请求频率
        if (i + 1) % 50 == 0:
            print('  进度 %d/%d' % (i + 1, total))
    if not frames:
        raise RuntimeError('所有股票均未拉到%s数据，请检查 token / 掘金终端 / 时间范围 / 字段' % label)
    raw = pd.concat(frames, ignore_index=True)
    if USE_CACHE:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        raw.to_csv(cache_file, index=False)
    return raw


def _normalize(raw, is_daily):
    """把某接口的原始长表整理成 (date, symbol, pub_date?, 各字段)，日期转纯日期、symbol 统一大写。"""
    df = raw.copy()
    dcol = _date_col(df, is_daily)
    df['date'] = pd.to_datetime(df[dcol]).dt.date
    df['symbol'] = df['symbol'].astype(str).str.upper()
    if 'pub_date' in df.columns:
        df['pub_date'] = pd.to_datetime(df['pub_date']).dt.normalize()  # datetime64，供合并 max 取最晚公告日
    cols = ['date', 'symbol'] + [c for c in df.columns if c not in ('date', 'symbol', dcol)]
    return df[cols].sort_values(['symbol', 'date']).reset_index(drop=True)


def fetch_statement(symbols):
    """拉取财报三表 + 财务衍生指标，按 (symbol, 报告期) 合并成一张长表。

    pub_date（公告日）各接口基本一致，但为稳妥取「最晚公告日」，保证所有字段均已披露，
    下游据此把报告期因子按公告日滞后映射到交易日、避免前视。
    """
    merged = None
    for api_name, fields in STATEMENT_FIELDS.items():
        if not fields:
            continue
        api_func = API_FUNCS[api_name]
        raw = _fetch_loop(symbols, api_func, fields,
                          API_LABELS.get(api_name, api_name), is_daily=False)
        df = _normalize(raw, is_daily=False)
        df = df.drop_duplicates(['date', 'symbol'], keep='last')
        if 'pub_date' in df.columns:
            df = df.rename(columns={'pub_date': '_pub_' + api_func.__name__})
        merged = df if merged is None else merged.merge(df, on=['date', 'symbol'], how='outer')
    pub_cols = [c for c in merged.columns if str(c).startswith('_pub_')]
    if pub_cols:
        merged['pub_date'] = merged[pub_cols].max(axis=1)
        merged = merged.drop(columns=pub_cols)
    return merged


def fetch_valuation(symbols):
    """拉取每日估值 + 每日市值，按 (symbol, 交易日) 合并成一张长表。"""
    merged = None
    for api_name, fields in VALUATION_FIELDS.items():
        if not fields:
            continue
        api_func = API_FUNCS[api_name]
        raw = _fetch_loop(symbols, api_func, fields,
                          API_LABELS.get(api_name, api_name), is_daily=True)
        df = _normalize(raw, is_daily=True)
        df = df.drop_duplicates(['date', 'symbol'], keep='last')
        merged = df if merged is None else merged.merge(df, on=['date', 'symbol'], how='outer')
    return merged


# =====================================================================
# 取数入口：拉取 + 落成两张表
# =====================================================================
def save_statement(data):
    """把报告期数据落成一张表 FIN_FILE（date=报告期, symbol, 三表+衍生字段）。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data.to_csv(FIN_FILE, index=False, encoding='utf-8-sig')
    print('报告期数据已保存: %s（%d 条记录，覆盖 %d 只股票、%d 个报告期）'
          % (FIN_FILE, len(data), data['symbol'].nunique(), data['date'].nunique()))
    return data


def save_valuation(data):
    """把交易日数据落成一张表 VAL_FILE（date=交易日, symbol, 估值+市值字段）。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data.to_csv(VAL_FILE, index=False, encoding='utf-8-sig')
    print('交易日数据已保存: %s（%d 条记录，覆盖 %d 只股票、%d 个交易日）'
          % (VAL_FILE, len(data), data['symbol'].nunique(), data['date'].nunique()))
    return data


def main():
    """拉取财报因子所需字段 → 落成两张表。跑一次即可，之后因子计算程序直接读表。"""
    symbols = resolve_stock_pool()
    if not symbols:
        raise RuntimeError('股票池为空')
    stmt = fetch_statement(symbols)     # 1. 报告期数据（三表 + 衍生）
    save_statement(stmt)
    val = fetch_valuation(symbols)      # 2. 交易日数据（估值 + 市值）
    save_valuation(val)


if __name__ == '__main__':
    main()
