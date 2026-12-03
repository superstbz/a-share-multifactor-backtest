# coding=utf-8
"""
================================================================================
 因子值 + 收益率计算
--------------------------------------------------------------------------------
 职责：只做「计算」——读表 → 算因子 → 清洗/中性化 → 输出因子表 + 收益率宽表。

 数据来自两张结构相同的表（都在 factor_result/ 下）：
   - 量价字段数据表 aligned_data.csv（量价字段数据获取.py 产出）：拿收盘价算日收益率
   - 财务字段数据表 finance_data.csv（财务字段数据获取.py 产出）：供因子用财务字段
 本文件只读这两张表，不重新拉数、不重新对齐（市值中性化开启时才会临时取一次市值）。

 以后构造新因子，只需要修改下面 2 个地方：
   ①【配置区】          因子名称/类别、中性化开关
   ② compute_factor()   因子计算逻辑（输入量价/财务宽表 -> 输出因子宽表）
   （因子函数一律调用「因子构造函数大全.py」里的函数，不要在本文件重写）
================================================================================
"""
from __future__ import print_function, absolute_import

import os

import numpy as np
import pandas as pd

from 量价字段数据获取 import fetch_mktcap, START_DATE, END_DATE, OUTPUT_DIR, ALIGNED_FILE
from 财务字段数据获取 import FIN_FILE
from 因子构造函数大全 import compute_EMAC26

# =====================================================================
# ①【配置区】—— 因子相关配置
# =====================================================================
FACTOR_NAME = '26日指数移动均线'                  # 因子名称（决定输出文件名）
FACTOR_CATEGORY = '26日指数移动均线'              # 因子类别（写入结果表）

DO_NEUTRALIZE = False                    # 是否做市值中性化（行业数据暂不启用）
MIN_CS_SAMPLE = 3                       # 中性化所需最小截面样本数（写死 10 会让小股票池全部跳过）
MAX_MISSING_RATIO = 0.3                 # 单只股票因子缺失率超过该阈值则剔除
MAD_N = 5                               # 去极值：median ± MAD_N * 1.4826 * MAD


# =====================================================================
# ②【因子逻辑区】—— 构造新因子只需要修改这个函数
#    因子函数一律调用「因子构造函数大全.py」，不要在本文件重写
# =====================================================================
def compute_factor(data, fin_data=None):
    """
    输入 data: 量价宽表字典（来自 aligned_data.csv），每个都是宽表 DataFrame
        index = 交易日(date)，columns = 股票代码(symbol)
        data['open'] / data['high'] / data['low'] / data['close']
        data['volume'] / data['amount'] / data['free_shr']
    输入 fin_data: 财务字段宽表字典（来自 finance_data.csv，可为 None / 空字典）
        fin_data[字段名] 是宽表，index = 报告期/交易日(date)，columns = 股票代码
        （财务字段是低频数据，日频使用时需自行 reindex(ffill) 对齐到交易日）
    输出 factor: 宽表 DataFrame，index = 交易日，columns = 股票代码，值为因子值
    """
    close = data['close']
    volume = data['volume']
    free_shr = data['free_shr']

    # ---- 示例1：20 日动量因子（20 日收益率）----
    #factor = close.pct_change(20)

    # ---- 示例2：14 日 RSI（把上面那行注释掉，改用这行）----
    # factor = compute_rsi(close, 14)

    # ---- 示例3：20 日波动率 ----
    # factor = close.pct_change().rolling(20).std()

    # ---- 示例4：5日 / 20日 均量比 ----
    # factor = volume.rolling(5).mean() / volume.rolling(20).mean()

    # ---- 示例5：MACD 柱 ----
    # factor = compute_macd(close)

    # ---- 示例6：KDJ 的 J 值 ----
    # factor = compute_kdj(data['high'], data['low'], close)

    # ---- 示例7：BIAS 乖离率 ----
    # factor = compute_bias(close, 20)

    # ---- 示例8：财务字段（如归母净利润，按报告期 ffill 对齐到交易日）----
    # fin = fin_data['net_prof_pcom'].reindex(close.index, method='ffill')
    # factor = fin / close

    #26日指数移动均线（函数来自 因子构造函数大全.py）
    factor = compute_EMAC26(close, 26)
    return factor


# =====================================================================
# 因子清洗流水线：缺失值 -> 去极值 -> 标准化 -> 中性化
# =====================================================================
def winsorize_mad(factor, n=3):
    """截面去极值：超过 median ± n * 1.4826 * MAD 的值截断"""
    med = factor.median(axis=1)
    mad = factor.sub(med, axis=0).abs().median(axis=1) * 1.4826
    upper = med + n * mad
    lower = med - n * mad
    return factor.clip(lower=lower, upper=upper, axis=0)


def neutralize(factor, industry_map=None, mcap=None):
    """市值中性化：每个截面 OLS: factor ~ ln(市值) + 行业哑变量(当前未启用)，取残差"""
    has_ind = bool(industry_map)
    has_cap = mcap is not None
    if not has_ind and not has_cap:
        print('[警告] 行业与市值数据均不可用，跳过中性化')
        return factor

    industries = sorted({v for v in industry_map.values() if pd.notna(v)}) if has_ind else []
    ind_index = {v: i for i, v in enumerate(industries)}
    out = factor.copy()
    if has_cap:
        mcap = mcap.reindex(index=factor.index, columns=factor.columns)
        lncap = np.log(mcap.replace(0, np.nan))

    skipped_sample, skipped_dof = 0, 0
    for d in factor.index:
        valid = factor.loc[d].dropna().index
        if len(valid) < MIN_CS_SAMPLE:
            skipped_sample += 1
            continue
        X_parts = [np.ones((len(valid), 1))]
        if has_ind:
            dum = np.zeros((len(valid), max(len(industries), 1)))
            for j, s in enumerate(valid):
                idx = ind_index.get(industry_map.get(s))
                if idx is not None:
                    dum[j, idx] = 1.0
            if dum.shape[1] > 1:
                X_parts.append(dum[:, 1:])      # 去掉一列，避免与截距共线
        if has_cap:
            cap = lncap.loc[d].reindex(valid).values
            finite = np.isfinite(cap)
            if finite.sum() >= MIN_CS_SAMPLE:
                cap = np.where(finite, cap, np.nanmedian(cap[finite]))
                X_parts.append(cap.reshape(-1, 1))
        X = np.concatenate(X_parts, axis=1)
        if X.shape[1] >= len(valid):      # 自由度不足：参数个数不能 >= 截面样本数
            skipped_dof += 1
            continue
        y = factor.loc[d].reindex(valid).values
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        out.loc[d, valid] = y - X @ coef

    # 中性化后再次截面标准化（常规做法）
    out = out.sub(out.mean(axis=1), axis=0).div(out.std(axis=1), axis=0)
    print('中性化完成：行业 %s / 市值 %s，有效截面 %d/%d 天（样本不足 %d，自由度不足 %d）'
          % ('是' if has_ind else '否', '是' if has_cap else '否',
             len(factor) - skipped_sample - skipped_dof, len(factor),
             skipped_sample, skipped_dof))
    return out


def process_factor(factor, industry_map=None, mcap=None):
    print('原始因子宽表: %s' % str(factor.shape))

    # ---------- 1. 缺失值处理 ----------
    miss_ratio = factor.isna().mean()
    drop_cols = miss_ratio[miss_ratio > MAX_MISSING_RATIO].index.tolist()
    if drop_cols:
        print('剔除缺失率过高的股票 %d 只（前10）: %s' % (len(drop_cols), drop_cols[:10]))
        factor = factor.drop(columns=drop_cols)
    factor = factor.apply(lambda row: row.fillna(row.median()), axis=1)  # 截面中位数填充
    factor = factor.ffill(limit=10)                                      # 时间方向前值填充
    n_before = len(factor)
    factor = factor.dropna(axis=0, how='any')
    if len(factor) < n_before:
        print('删除仍含缺失的交易日 %d 个（多为因子窗口期之前）'
              % (n_before - len(factor)))

    # ---------- 2. 去极值：截面 MAD ----------
    factor = winsorize_mad(factor, n=MAD_N)

    # ---------- 3. 标准化：截面 z-score ----------
    factor = factor.sub(factor.mean(axis=1), axis=0).div(factor.std(axis=1), axis=0)

    # ---------- 4. 市值中性化（行业暂不启用） ----------
    if DO_NEUTRALIZE:
        factor = neutralize(factor, industry_map, mcap)

    factor = factor.replace([np.inf, -np.inf], np.nan)
    factor = factor.apply(lambda row: row.fillna(row.median()), axis=1)
    return factor


# =====================================================================
# 输出：长表（日期, 股票代码, 因子名称, 因子类别, 因子值） + 宽表
# =====================================================================
def save_outputs(factor_wide):
    if factor_wide.shape[1] == 0:
        raise RuntimeError('因子表为空：所有股票都被剔除。请加大 WARMUP_DAYS（覆盖因子回看窗口）或调大 MAX_MISSING_RATIO')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    long_df = factor_wide.stack().rename('factor_value').reset_index()
    long_df.columns = ['trade_date', 'symbol', 'factor_value']
    long_df['factor_name'] = FACTOR_NAME
    long_df['factor_category'] = FACTOR_CATEGORY
    long_df = long_df[['trade_date', 'symbol', 'factor_name',
                       'factor_category', 'factor_value']]
    long_df = long_df.dropna(subset=['factor_value']) \
                     .sort_values(['trade_date', 'symbol'])

    long_path = os.path.join(OUTPUT_DIR, '%s_long.csv' % FACTOR_NAME)
    wide_path = os.path.join(OUTPUT_DIR, '%s_wide.csv' % FACTOR_NAME)
    long_df.to_csv(long_path, index=False, encoding='utf-8-sig')
    factor_wide.to_csv(wide_path, encoding='utf-8-sig')

    print('=' * 60)
    print('长表（日期, 股票代码, 因子类别, 因子值）已保存: %s' % long_path)
    print('宽表（日期 × 股票 透视表）已保存: %s' % wide_path)
    print('因子 %s[%s] 共 %d 行（%d 天 × %d 股）'
          % (FACTOR_NAME, FACTOR_CATEGORY, len(long_df),
             factor_wide.shape[0], factor_wide.shape[1]))
    print('因子截面统计:')
    print(factor_wide.describe().T[['mean', 'std', 'min', 'max']].head(10))
    print('长表预览:')
    print(long_df.head(10))
    return long_df


# =====================================================================
# 输出：收益率宽表（供 single_factor_ic.py 做 IC 检测）
# =====================================================================
def save_return_wide(data):
    """输出「收益率宽表」：日期 × 股票，值 = 当日简单收益率。

    与因子宽表同目录（OUTPUT_DIR）、同股票池、同日期区间，文件名固定为
    ret_1d_wide.csv —— 正好对应 single_factor_ic.py 里 RETURN_FILE 的默认值。

    收益率口径：用「后复权收盘价」的单日涨跌幅 pct_change()。
    后复权价在除权除息处保持收益率连续，所以其涨跌幅就是真实总收益（含分红），
    即 IC 检测需要的当日收益率（0.01 表示 +1%）。停牌日因前值填充，收益为 0。
    """
    close = data['close']
    ret = close.pct_change()
    # 切回正式区间 [START_DATE, END_DATE]，与因子宽表保持一致
    idx = pd.to_datetime(ret.index)
    ret = ret[(idx >= pd.Timestamp(START_DATE)) & (idx <= pd.Timestamp(END_DATE))]
    ret = ret.replace([np.inf, -np.inf], np.nan)

    out_path = os.path.join(OUTPUT_DIR, 'ret_1d_wide.csv')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ret.to_csv(out_path, encoding='utf-8-sig')
    print('收益率宽表已保存: %s（%d 天 × %d 股）' % (out_path, ret.shape[0], ret.shape[1]))
    return ret


# =====================================================================
# 读表：读取「数据获取.py」落成的一张表，重建 data 字典
# =====================================================================
def load_data():
    """读取 ALIGNED_FILE（date,symbol,open/high/low/close/volume/amount/free_shr），
    重建 data 字典（open/high/low/close/volume/amount/free_shr 宽表）。"""
    long_df = pd.read_csv(ALIGNED_FILE, encoding='utf-8-sig')
    long_df['date'] = pd.to_datetime(long_df['date'])
    fields = ['open', 'high', 'low', 'close', 'volume', 'amount', 'free_shr']
    data = {}
    for f in fields:
        data[f] = long_df.pivot_table(index='date', columns='symbol', values=f, aggfunc='last')
    print('已读取对齐数据: %s（%d 天 × %d 股）'
          % (ALIGNED_FILE, data['close'].shape[0], data['close'].shape[1]))
    return data


def load_finance_data():
    """读取 FIN_FILE（date,symbol,各财务字段），重建财务宽表字典 {字段: 宽表}。

    文件不存在时返回 {}（跳过财务数据，不报错）。财务字段宽表 index=报告期/交易日，
    columns=股票代码；日频使用时需自行 reindex(ffill) 对齐到交易日。
    """
    if not os.path.exists(FIN_FILE):
        print('[提示] 财务字段数据表不存在，跳过: %s' % FIN_FILE)
        return {}
    long_df = pd.read_csv(FIN_FILE, encoding='utf-8-sig')
    long_df['date'] = pd.to_datetime(long_df['date'])
    fin_data = {}
    for f in long_df.columns:
        if f in ('date', 'symbol'):
            continue
        fin_data[f] = long_df.pivot_table(index='date', columns='symbol', values=f, aggfunc='last')
    n_days = fin_data[next(iter(fin_data))].shape[0] if fin_data else 0
    n_stocks = fin_data[next(iter(fin_data))].shape[1] if fin_data else 0
    print('已读取财务数据: %s（%d 个字段 × %d 天 × %d 股）'
          % (FIN_FILE, len(fin_data), n_days, n_stocks))
    return fin_data


# =====================================================================
# 主流程
# =====================================================================
def main():
    data = load_data()                      # 1. 读量价字段数据表
    fin_data = load_finance_data()          # 2. 读财务字段数据表（无表则空字典）

    factor_wide = compute_factor(data, fin_data)  # 3. 因子逻辑（← 修改这里）
    factor_wide = factor_wide.reindex(index=data['close'].index,
                                      columns=data['close'].columns)#对齐数据，以close为标杆
    # 切回正式区间：暖机期只用来填因子回看窗口，不进入最终结果
    factor_wide = factor_wide[pd.to_datetime(factor_wide.index) >= pd.Timestamp(START_DATE)]

    industry_map = {}                       # 行业数据暂不启用
    mcap = fetch_mktcap(list(data['close'].columns)) if DO_NEUTRALIZE else None

    factor_processed = process_factor(factor_wide, industry_map, mcap)  # 4. 清洗+中性化
    save_outputs(factor_processed)          # 5. 输出因子表
    save_return_wide(data)                  # 6. 输出收益率宽表（供 single_factor_ic.py 做 IC 检测）


if __name__ == '__main__':
    main()


