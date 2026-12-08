# coding=utf-8
"""
================================================================================
 财报因子值计算程序（中金金融工程研究）
--------------------------------------------------------------------------------
 职责：读入「财务字段数据获取.py」落成的两张表，计算除「一致预期类」以外的全部基本面因子值。
   输入：
     - finance_data.csv    报告期数据（date=报告期, pub_date=公告日, symbol, 三表+衍生字段）
     - valuation_data.csv  交易日数据（date=交易日, symbol, 估值+市值字段）
   输出（长表：date, symbol, factor, value）：
     - 财报因子值_报告期.csv      按报告期出数的因子（盈利/成长/营运效率/盈利质量/现金流/复合）
     - 财报因子值_基本面日频.csv  报告期因子按「公告日 pub_date 滞后 N 个交易日」映射到交易日（供 IC/回测）
     - 财报因子值_估值日频.csv    按交易日出数的因子（估值/股权/企业价值）

 核心约定（前视偏差约束）：
   1. 所有报告期因子都按「报告期末 date」对齐：计算某报告期因子时，只用该报告期及更早的
      报告数据（严格按 symbol 内 date 升序 + 只向前看），绝不引用未来报告期。
      —— 例：算 2021Q1 因子时只用 2021Q1 及之前报告，绝不碰 2021 年报(期末 12-31)。
   2. 利润表 / 现金流量表是「年初至今累计值」：先转单季（同年内后一期减前一期，首期=累计），
      再得 TTM（滚动 4 个单季求和）；资产负债表是「时点值」，直接取期末值。
   3. 同比 / 环比 / CAGR / SUE 均按「报告期序号 qidx（年*4+季）」做滞后校验，滞后季度数
      必须精确匹配，否则置 NaN，避免缺季导致错位。
   4. 估值 / 股权 / 企业价值因子直接取「交易日」估值表的现成字段（pe_ttm 等已含 TTM 口径、
      无前视），做倒数 / 对数变换。
   注意：本程序按「报告期末」对齐；报告的实际公告日晚于报告期末，下游把因子映射到交易日
       时需再按公告日滞后（本程序不处理公告日滞后，见文档说明）。

 覆盖范围：
   盈利  GROA/GROA_EBIT/GPM/NPM/ROE/ROE_TTM/ROA_TTM/ROIC_TTM/ROE2/TOC/TDED/EPS/EPS_q
   成长  EPS_YOY/EPS_q_YOY/EPG_q_YOY/NP_YOY/NPG_q_YOY/NPM_q_YOY/NPG_q_SQ/QOQ/
         NP_SUE/NP_SUE1/OCFG_q_YOY/OPG_q_YOY/OTMG_q_YOY/PTFOG_q_YOY/OCF_TTM/
         ROE_YOY/TA_YOY/NA_YOY/OP_3Y/OP_5Y
   营运  ATO/CATO/FATO/NFATM/INVT/RATO/OPTO
   质量  ACC/CFOA/CFSALE/CF_LIAB/CFOR/OCF/DPO/EBITDA
   复合  Acc/Growth/Profit/QGC
   估值  EP_TTM/BP_LR/SP_TTM/NCF_TTM/OCFP_TTM/DP/EBITDA_TTM/PEG_TTM/MC/FC_MC/LN_MC/Ln_MC/CAP
   排除  一致预期类（EEO/EEP/FORE_*/RatingChange/RRP_720 等，需分析师一致预期数据源）；
         技术/高频/波动率类（需量价数据，走量价/Alpha158 流程）；公司治理类（需治理数据）。
================================================================================
"""
from __future__ import print_function, absolute_import

import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# =====================================================================
# 【配置区】
# =====================================================================
FIN_FILE = os.path.join('factor_value', 'finance_data.csv')     # 报告期数据（财务字段数据获取.py 产出）
VAL_FILE = os.path.join('factor_value', 'valuation_data.csv')   # 交易日数据（财务字段数据获取.py 产出）

OUTPUT_DIR = 'factor_value'
REPORT_FACTOR_FILE = os.path.join(OUTPUT_DIR, '财报因子值_报告期.csv')      # 报告期因子长表
REPORT_DAILY_FILE = os.path.join(OUTPUT_DIR, '财报因子值_基本面日频.csv')    # 报告期因子映射到交易日（按公告日滞后）
VAL_FACTOR_FILE = os.path.join(OUTPUT_DIR, '财报因子值_估值日频.csv')        # 估值/股权因子长表
PUB_LAG_DAYS = 1    # 公告日 pub_date 后滞后 N 个交易日才可用（1=次一交易日，防同日未来数据）
SAVE_REPORT_PERIOD = True   # 是否落「报告期因子」原始表（False=只落日频映射表 + 估值日频表）

SUE_LOOKBACK = 8    # SUE（标准化预期外盈利）标准差回看季度数
MIN_PERIODS = 4     # TTM 需要的最少单季数（不足则置 NaN）

# 累计值字段（利润表/现金流量表/衍生里的累计项）：先转单季再 TTM
FLOW_FIELDS = [
    'inc_oper', 'ttl_inc_oper', 'cost_oper', 'ttl_cost_oper', 'exp_fin', 'int_fee',
    'exp_int', 'oper_prof', 'ttl_prof', 'inc_tax', 'net_prof', 'net_prof_pcom',
    'min_int_inc', 'net_prof_cut',
    'net_cf_oper', 'net_cf_inv', 'net_cf_fin',
    'depr_oga_cba', 'amort_intg_ast', 'amort_lt_exp_ppay',
]


# =====================================================================
# 读表
# =====================================================================
def load_data():
    fin = pd.read_csv(FIN_FILE, encoding='utf-8-sig')
    fin['date'] = pd.to_datetime(fin['date'])
    fin['symbol'] = fin['symbol'].astype(str).str.upper()
    fin = fin.reset_index(drop=True)

    val = pd.read_csv(VAL_FILE, encoding='utf-8-sig')
    val['date'] = pd.to_datetime(val['date'])
    val['symbol'] = val['symbol'].astype(str).str.upper()
    val = val.reset_index(drop=True)
    print('已读取报告期数据 %d 行（%d 股 × %d 报告期）、交易日数据 %d 行（%d 股 × %d 交易日）'
          % (len(fin), fin['symbol'].nunique(), fin['date'].nunique(),
             len(val), val['symbol'].nunique(), val['date'].nunique()))
    return fin, val


# =====================================================================
# 基础工具
# =====================================================================
def _add_period(fin):
    """排序 + 打上 year/month/q(1~4)/qidx(年*4+季)，供 TTM/同比/环比精确对齐。"""
    fin = fin.sort_values(['symbol', 'date']).reset_index(drop=True)
    d = fin['date'].dt
    fin['year'] = d.year
    fin['month'] = d.month
    fin['q'] = fin['month'].map({3: 1, 6: 2, 9: 3, 12: 4})
    fin['qidx'] = fin['year'] * 4 + fin['q']
    return fin


def _col(df, name):
    """安全取列：缺失时返回全 NaN Series。"""
    if name in df.columns:
        return df[name]
    return pd.Series(np.nan, index=df.index)


def _div(a, b):
    """a/b，分母 0 或无穷 → NaN。"""
    return (a / b).replace([np.inf, -np.inf], np.nan)


def _flow_single(fin, field):
    """累计值 → 单季值：同一 (symbol, year) 内后一期减前一期，首期=累计。"""
    g = fin.groupby(['symbol', 'year'])[field]
    single = g.diff()
    first = fin.groupby(['symbol', 'year']).cumcount() == 0
    return single.where(~first, fin[field])


def _lag_ratio(fin, s, k):
    """s 相对 k 个报告期之前的增长率（同比 k=4 / 环比 k=1），按 qidx 差=k 校验防错位。"""
    tmp = pd.DataFrame({
        'symbol': fin['symbol'].values,
        'qidx': fin['qidx'].values,
        'v': np.asarray(s, dtype='float64'),
    })
    g = tmp.groupby('symbol')
    prev = g['v'].shift(k)
    pq = g['qidx'].shift(k)
    valid = (tmp['qidx'] - pq) == k
    ratio = (tmp['v'] / prev - 1).replace([np.inf, -np.inf], np.nan)
    return ratio.where(valid)


def _cagr(fin, s, years):
    """多年复合增速：只在年报（q==4）上、按 years 个年报滞后计算 CAGR（qidx 校验 years*4）。"""
    tmp = pd.DataFrame({
        'symbol': fin['symbol'].values,
        'qidx': fin['qidx'].values,
        'q': fin['q'].values,
        'v': np.asarray(s, dtype='float64'),
    })
    ann = tmp[tmp['q'] == 4]
    g = ann.groupby('symbol')
    prev = g['v'].shift(years)          # 年报子集里每个位置=1年
    pq = g['qidx'].shift(years)
    valid = (ann['qidx'] - pq) == years * 4
    cagr = ((ann['v'] / prev) ** (1.0 / years) - 1).replace([np.inf, -np.inf], np.nan).where(valid)
    out = pd.Series(np.nan, index=tmp.index)
    out.loc[ann.index] = cagr.values
    return out


def _sue(fin, s, n=SUE_LOOKBACK):
    """标准化预期外盈利：惊喜 = 单季值 - 4 季前单季值；除以近 n 季单季值标准差。"""
    tmp = pd.DataFrame({
        'symbol': fin['symbol'].values,
        'qidx': fin['qidx'].values,
        'v': np.asarray(s, dtype='float64'),
    })
    g = tmp.groupby('symbol')
    prev = g['v'].shift(4)
    valid = (tmp['qidx'] - g['qidx'].shift(4)) == 4
    surprise = (tmp['v'] - prev).where(valid)
    std = g['v'].transform(lambda x: x.rolling(n, min_periods=n).std())
    return (surprise / std).replace([np.inf, -np.inf], np.nan)


def _shares(fin):
    """总股本近似 = 归母净利(累计) / 基本EPS(累计)。"""
    eps = fin['eps_basic'] if 'eps_basic' in fin.columns else _col(fin, 'eps_base')
    eps = eps.replace(0, np.nan)
    return _div(fin['net_prof_pcom'], eps)


def _zscore(fin, s):
    """截面（按报告期 date）标准化。"""
    tmp = pd.DataFrame({'date': fin['date'].values, 'v': np.asarray(s, dtype='float64')})
    return tmp.groupby('date')['v'].transform(lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-12))


def _composite(fin, F, names):
    """复合因子：各子因子截面 zscore 后等权平均（skipna）。"""
    zs = pd.concat([_zscore(fin, F[n]) for n in names], axis=1)
    return zs.mean(axis=1)


# =====================================================================
# 报告期因子（盈利/成长/营运效率/盈利质量/现金流/复合）
# =====================================================================
def compute_report_factors(fin):
    fin = _add_period(fin)

    # 累计 → 单季 → TTM（严格按 symbol 内时间顺序，只向前看）
    for f in FLOW_FIELDS:
        if f in fin.columns:
            fin['_sq_' + f] = _flow_single(fin, f)
            fin['_ttm_' + f] = fin.groupby('symbol')['_sq_' + f].transform(
                lambda x: x.rolling(MIN_PERIODS, min_periods=MIN_PERIODS).sum())

    def ttm(f):
        return fin['_ttm_' + f] if ('_ttm_' + f) in fin.columns else pd.Series(np.nan, index=fin.index)
    def sq(f):
        return fin['_sq_' + f] if ('_sq_' + f) in fin.columns else pd.Series(np.nan, index=fin.index)
    def st(f):
        return _col(fin, f)

    F = {}

    # ---- 盈利能力 ----
    F['GROA'] = _div(ttm('net_prof'), st('ttl_ast'))                                  # 净利润TTM/总资产
    F['GROA_EBIT'] = _div(ttm('ttl_prof') + ttm('exp_fin'), st('ttl_ast'))            # (利润总额+财务费用)TTM/总资产
    F['GPM'] = _div(ttm('inc_oper') - ttm('cost_oper'), ttm('inc_oper'))              # 毛利率TTM
    F['NPM'] = _div(ttm('net_prof'), ttm('inc_oper'))                                 # 净利率TTM
    F['ROE'] = _div(ttm('net_prof_pcom'), st('ttl_eqy_pcom'))                         # 归母净利TTM/归母权益
    F['ROE_TTM'] = F['ROE']
    F['ROA_TTM'] = _div(ttm('net_prof'), st('ttl_ast'))                               # 净利润TTM/总资产
    F['ROIC_TTM'] = _div(ttm('net_prof') + ttm('inc_tax') + ttm('int_fee'),
                         st('ttl_eqy') + st('int_debt'))                              # (净利+所得税+利息费用)/(权益+有息负债)
    F['ROE2'] = st('roe_cut')                                                         # 扣非ROE(衍生,摊薄)
    F['TOC'] = _div(ttm('net_cf_oper'), ttm('inc_oper'))                              # 销售现金比率=经营现金流TTM/营收TTM
    F['TDED'] = _div(st('acct_rcv'), st('ttl_ast'))                                   # 应收账款/总资产
    F['EPS'] = st('eps_basic')                                                        # 基本EPS(累计)
    F['EPS_q'] = _div(sq('net_prof_pcom'), _shares(fin))                              # 单季EPS(净利/股本近似)

    # ---- 成长能力 ----
    F['EPS_YOY'] = st('eps_bas_yoy')                                                  # 基本EPS同比(衍生)
    F['EPS_q_YOY'] = _lag_ratio(fin, F['EPS_q'], 4)                                   # 单季EPS同比
    F['EPG_q_YOY'] = _lag_ratio(fin, sq('net_prof_cut'), 4)                           # 扣非净利单季同比(≈扣非EPS同比)
    F['NP_YOY'] = st('net_prof_yoy')                                                  # 净利润同比(衍生)
    F['NPG_q_YOY'] = _lag_ratio(fin, sq('net_prof_pcom'), 4)                          # 归母净利单季同比
    F['NPM_q_YOY'] = st('net_prof_pcom_yoy')                                          # 归母净利同比(衍生)
    F['NPG_q_SQ'] = _lag_ratio(fin, sq('net_prof_pcom'), 1)                           # 归母净利单季环比
    F['QOQ'] = _lag_ratio(fin, sq('net_prof'), 1)                                     # 净利单季环比
    F['NP_SUE'] = _sue(fin, sq('net_prof'))                                           # 标准化预期外净利润
    F['NP_SUE1'] = _sue(fin, sq('net_prof_pcom'))                                     # 标准化预期外净利润(归母单季)
    F['OCFG_q_YOY'] = st('net_cf_oper_yoy')                                           # 经营现金流同比(衍生)
    F['OPG_q_YOY'] = st('oper_prof_yoy')                                              # 营业利润同比(衍生)
    F['OTMG_q_YOY'] = st('ttl_inc_oper_yoy')                                          # 营业总收入同比(衍生)
    F['PTFOG_q_YOY'] = st('ttl_prof_yoy')                                             # 利润总额同比(衍生)
    F['OCF_TTM'] = _lag_ratio(fin, ttm('net_cf_oper'), 4)                             # 经营现金流TTM同比
    F['ROE_YOY'] = st('roe_yoy')                                                      # 净资产收益率同比(衍生)
    F['TA_YOY'] = st('ttl_asset_yoy')                                                 # 总资产同比(衍生)
    F['NA_YOY'] = st('net_asset_yoy')                                                 # 净资产同比(衍生)
    F['OP_3Y'] = _cagr(fin, st('oper_prof'), 3)                                       # 营业利润3年复合增速
    F['OP_5Y'] = _cagr(fin, st('oper_prof'), 5)                                       # 营业利润5年复合增速

    # ---- 营运效率（周转率，衍生已按平均余额算好）----
    F['ATO'] = st('ttl_ast_turnover_rate')                                            # 总资产周转率
    F['CATO'] = st('curr_ast_turnover_rate')                                          # 流动资产周转率
    F['FATO'] = st('fix_ast_turnover_rate')                                           # 固定资产周转率
    F['NFATM'] = st('fix_ast_turnover_rate')                                          # 净固定资产周转率(近似)
    F['INVT'] = st('inv_turnover_rate')                                               # 存货周转率
    F['RATO'] = st('acct_rcv_turnover_rate')                                          # 应收账款周转率
    F['OPTO'] = st('acct_pay_turnover_rate')                                          # 应付账款周转率

    # ---- 盈利质量 ----
    F['ACC'] = _div(ttm('net_prof') - ttm('net_cf_oper'), st('ttl_ast'))              # 应计=(净利-经营现金流)TTM/总资产
    F['CFOA'] = _div(ttm('net_cf_oper'), st('ttl_ast'))                               # 经营现金流TTM/总资产
    F['CFSALE'] = _div(ttm('net_cf_oper'), ttm('inc_oper'))                           # 经营现金流TTM/营收TTM
    F['CF_LIAB'] = _div(ttm('net_cf_oper'), st('ttl_liab'))                           # 经营现金流TTM/总负债
    F['CFOR'] = _div(ttm('net_cf_oper'), ttm('exp_int'))                              # 经营现金流TTM/利息支出

    # ---- 现金流 / 其他 ----
    F['OCF'] = ttm('net_cf_oper')                                                     # 经营现金流TTM(绝对量)
    F['DPO'] = _div(ttm('net_cf_oper'), ttm('net_prof'))                              # 股利支付率口径=经营现金流TTM/净利TTM
    F['EBITDA'] = (ttm('net_prof') + ttm('inc_tax') + ttm('int_fee')
                   + ttm('depr_oga_cba') + ttm('amort_intg_ast') + ttm('amort_lt_exp_ppay'))  # EBITDA(TTM,正推)

    # ---- 补充因子（中金图里的其余因子，多直接用衍生指标）----
    F['ROA'] = st('roa')                                                    # 总资产报酬率(衍生)
    F['ROIC'] = st('roic')                                                  # 投入资本回报率(衍生,非TTM)
    F['ROE_cut'] = st('roe_weight_cut')                                     # 扣非加权ROE(衍生)
    F['TOE'] = _div(ttm('net_prof') - ttm('net_cf_oper'), ttm('inc_oper'))  # 应计营业利润率TTM
    F['SP_YOY'] = st('inc_oper_yoy')                                        # 营业收入同比(衍生)
    F['OCF_YOY'] = st('net_cf_oper_yoy')                                    # 经营现金流同比(衍生)
    F['OTG_3Y'] = _cagr(fin, st('ttl_inc_oper'), 3)                         # 营业总收入3年复合
    F['NFA'] = st('fix_ast_turnover_rate')                                  # 固定资产周转率
    F['QPM'] = st('sale_npm')                                               # 销售净利率(衍生)
    F['CURR'] = st('curr_rate')                                             # 流动比率(衍生)
    F['QR'] = st('quick_rate')                                              # 速动比率(衍生)
    F['GR'] = st('cash_rate')                                               # 现金比率(衍生)
    F['Debt_Asset'] = st('ast_liab_rate')                                   # 资产负债率(衍生)
    F['ITGD'] = st('ebit_int_cover')                                        # 利息保障倍数(衍生)
    F['NWC'] = st('net_work_cptl')                                          # 净营运资本(绝对量,供估值)
    F['FCFF'] = st('fcff')                                                  # 企业自由现金流(绝对量,供估值)

    # ---- 复合因子（截面 zscore 等权）----
    F['Acc'] = F['ACC']                                                               # 应计因子
    F['Growth'] = _composite(fin, F, ['NP_YOY', 'OTMG_q_YOY', 'OPG_q_YOY', 'PTFOG_q_YOY', 'TA_YOY'])
    F['Profit'] = _composite(fin, F, ['ROE', 'ROA_TTM', 'ROIC_TTM', 'GPM', 'NPM', 'CFOA'])
    F['QGC'] = _composite(fin, F, ['GPM', 'NPM', 'TOC', 'CFSALE', 'CF_LIAB', 'CFOR'])

    return F, fin


# =====================================================================
# 估值 / 股权 / 企业价值因子（交易日频）
# =====================================================================
def compute_valuation_factors(val):
    F = {}
    tot = _col(val, 'tot_mv')
    a = _col(val, 'a_mv')

    F['MC'] = tot                                                # 总市值
    F['Ln_MC'] = np.log(tot.where(tot > 0))                      # 总市值对数
    F['LN_MC'] = np.log(a.where(a > 0))                          # 流通市值对数
    F['FC_MC'] = _div(a, tot)                                    # 流通市值占比
    F['CAP'] = np.log(tot.where(tot > 0))                        # 市值对数
    F['CAP_TTM'] = np.log(tot.where(tot > 0))                    # 市值对数(TTM,同CAP)
    F['EP_TTM'] = _div(1.0, _col(val, 'pe_ttm'))                 # 市盈率倒数=净利TTM/市值
    F['BP_LR'] = _div(1.0, _col(val, 'pb_lyr'))                  # 账面市值比=净资产/市值
    F['SP_TTM'] = _div(1.0, _col(val, 'ps_ttm'))                 # 市销率倒数=营收TTM/市值
    F['NCF_TTM'] = _div(1.0, _col(val, 'pcf_ttm_oper'))          # 现金流市值比=经营现金流TTM/市值
    F['OCFP_TTM'] = F['NCF_TTM']                                 # 经营现金流占比(同市现率倒数)
    F['DP'] = _col(val, 'dy_ttm')                                # 股息率(TTM)
    F['EBITDA_TTM'] = _col(val, 'ev_ebitda')                     # 企业价值倍数 EV/EBITDA
    F['PEG_TTM'] = _col(val, 'peg_lyr')                          # 市盈率/盈利增长率
    return F


# =====================================================================
# 混合估值因子：报告期绝对量（已映射日频）÷ 日频市值
# =====================================================================
def compute_hybrid_valuation(daily_long, val):
    """FCFP_TTM=企业自由现金流/总市值；NOCF_TTM=净营运资本/总市值。

    daily_long 里已含映射到日频的 FCFF / NWC 绝对量，此处除以日频 tot_mv。
    """
    tot = val[['date', 'symbol', 'tot_mv']].dropna(subset=['tot_mv']).copy()
    out = []
    for src, name in [('FCFF', 'FCFP_TTM'), ('NWC', 'NOCF_TTM')]:
        sub = daily_long[daily_long['factor'] == src][['date', 'symbol', 'value']].rename(columns={'value': src})
        if sub.empty:
            continue
        m = tot.merge(sub, on=['date', 'symbol'], how='left')
        m['value'] = (m[src] / m['tot_mv']).replace([np.inf, -np.inf], np.nan)
        m['factor'] = name
        out.append(m[['date', 'symbol', 'factor', 'value']].dropna(subset=['value']))
    if out:
        return pd.concat(out, ignore_index=True)
    return pd.DataFrame(columns=['date', 'symbol', 'factor', 'value'])


# =====================================================================
# 报告期因子 → 交易日（按公告日 pub_date 滞后 lag_days 个交易日）
# =====================================================================
def map_report_to_daily(report_long, calendar, lag_days=PUB_LAG_DAYS):
    """把报告期因子长表映射到交易日（as-of 前向填充）。

    规则：某报告期因子值自「pub_date 之后第 lag_days 个交易日」起可用，直到下一期报告可用为止；
    绝不使用公告日之前的未来数据。calendar 为交易日历（取估值表的交易日并集）。
    """
    if report_long.empty or 'pub_date' not in report_long.columns:
        raise RuntimeError('报告期因子长表缺少 pub_date，请先重跑 财务字段数据获取.py 补公告日')
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(calendar)))
    r = report_long.dropna(subset=['pub_date', 'value']).copy()
    if r.empty:
        return report_long[['date', 'symbol', 'factor', 'value']].iloc[0:0].copy()
    pub = pd.to_datetime(r['pub_date'])
    # 首个可用交易日 = 第一个严格大于 pub_date 的日历位置 + (lag_days - 1)
    pos = cal.searchsorted(pub, side='right') + (lag_days - 1)
    avail = [cal[i] if 0 <= i < len(cal) else pd.NaT for i in pos]
    r['avail'] = pd.to_datetime(avail)
    r = r.dropna(subset=['avail'])

    # 宽表 avail × (symbol, factor) → 按日历 reindex → 前向填充 → 转回长表
    piv = r.pivot_table(index='avail', columns=['symbol', 'factor'], values='value', aggfunc='last')
    piv = piv.reindex(cal)
    piv.index.name = 'date'
    piv = piv.ffill()
    long = piv.stack(['symbol', 'factor']).rename('value').reset_index()
    return long[['date', 'symbol', 'factor', 'value']].dropna(subset=['value']).reset_index(drop=True)


# =====================================================================
# 输出
# =====================================================================
def _factors_to_long(df, F):
    parts = []
    for name, s in F.items():
        d = df[['date', 'symbol']].reset_index(drop=True)
        if 'pub_date' in df.columns:
            d['pub_date'] = df['pub_date'].reset_index(drop=True)
        d['factor'] = name
        d['value'] = np.asarray(s, dtype='float64')
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    out = out.dropna(subset=['value']).reset_index(drop=True)
    return out


def save_factors(long_df, path, label):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    long_df.to_csv(path, index=False, encoding='utf-8-sig')
    n_factor = long_df['factor'].nunique()
    print('%s已保存: %s（%d 行，%d 个因子，覆盖 %d 只股票 × %d 个日期）'
          % (label, path, len(long_df), n_factor,
             long_df['symbol'].nunique(), long_df['date'].nunique()))
    return long_df


def main():
    fin, val = load_data()

    F, fin = compute_report_factors(fin)
    report_long = _factors_to_long(fin, F)
    if SAVE_REPORT_PERIOD:
        save_factors(report_long, REPORT_FACTOR_FILE, '报告期因子')

    # 报告期因子 → 交易日（按公告日 pub_date 滞后 PUB_LAG_DAYS 个交易日，供 IC/回测）
    calendar = sorted(val['date'].unique())
    daily_long = map_report_to_daily(report_long, calendar, PUB_LAG_DAYS)
    save_factors(daily_long, REPORT_DAILY_FILE, '报告期因子日频映射')

    V = compute_valuation_factors(val)
    val_long = _factors_to_long(val, V)
    # 混合估值因子：报告期绝对量(已映射日频) ÷ 日频市值
    hybrid_long = compute_hybrid_valuation(daily_long, val)
    if not hybrid_long.empty:
        val_long = pd.concat([val_long, hybrid_long], ignore_index=True)
    save_factors(val_long, VAL_FACTOR_FILE, '估值/股权因子')

    print('全部完成：报告期因子 %d 个，估值/股权因子 %d 个，日频映射因子 %d 个。'
          % (len(F), val_long['factor'].nunique(), daily_long['factor'].nunique()))


if __name__ == '__main__':
    main()
