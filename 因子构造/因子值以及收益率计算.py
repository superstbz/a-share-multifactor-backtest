# coding=utf-8
"""
================================================================================
 因子值 + 收益率计算（批量因子 / qlib Alpha158）
--------------------------------------------------------------------------------
 职责：只做「计算」——读 aligned_data.csv → 批量算因子 → 清洗 → 输出因子长表 + 收益率宽表。

 数据来自「量价字段数据获取.py」落成的一张表 aligned_data.csv，本文件只读这张表，
 不重新拉数、不重新对齐（市值/行业中性化各自由独立开关控制；行业映射读本地 industry_result .csv）。

 以后构造新因子集，只需要修改下面 2 个地方：
   ①【配置区】        因子集名称 / 滚动窗口 / 中性化开关
   ②【因子逻辑区】    在 FACTOR_SETS 里注册计算函数（返回 {因子名: 因子宽表}）
================================================================================
"""
from __future__ import print_function, absolute_import

import os
import sys

import numpy as np
import pandas as pd

from 量价字段数据获取 import fetch_mktcap, MCAP_FIELD, START_DATE, END_DATE, OUTPUT_DIR, ALIGNED_FILE

# 项目根目录的共用归档模块：写结果前把旧结果移入 结果归档/，换参数重跑不丢失
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from 结果归档 import archive_outputs, make_tag  # noqa: E402


# =====================================================================
# ①【配置区】—— 因子相关配置
# =====================================================================
FACTOR_SET_NAME = 'alpha158'           # 因子集名称（写入 factor_category，也决定输出文件名）
WINDOWS = [5, 10, 20, 30, 60]          # Alpha158 滚动窗口

DO_NEUTRALIZE = True                  # 市值中性化开关
DO_INDUSTRY_NEUTRALIZE = True         # 行业中性化开关（独立于市值开关）
INDUSTRY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             OUTPUT_DIR, 'industry_result .csv')  # 行业映射文件（注意文件名含空格）
INDUSTRY_COL = 'sw_l1_name'            # 行业列：sw_l1_name=申万一级 / sw_l2_name=申万二级
MIN_CS_SAMPLE = 3                      # 中性化所需最小截面样本数
MAX_MISSING_RATIO = 0.3                # 单只股票因子缺失率超过该阈值则剔除
MAD_N = 5                              # 去极值：median ± MAD_N * 1.4826 * MAD

RETURN_FILE = 'ret_1d_wide.csv'        # 收益率宽表文件名（日期 × 股票）


# =====================================================================
# ②【因子逻辑区】—— qlib Alpha158（158 个因子）
# ---------------------------------------------------------------------
# 完全复刻 qlib 的 Alpha158 定义（qlib/contrib/data/loader.py 的 Alpha158DL）：
#   - KBAR 硬编码特征 9 个
#   - 原始价格特征 4 个（OPEN0/HIGH0/LOW0/VWAP0，窗口 0）
#   - 滚动特征 29 类 × 5 窗口 = 145 个
#   合计 9 + 4 + 145 = 158
# 说明：本表 open/high/low/close 为后复权价，vwap 为不复权成交均价（amount/volume），
#       两者量纲不同，VWAP0 = vwap/close 存在量纲差异，使用时留意。
# =====================================================================

def _slope(x, d):
    """窗口内对时间轴 0..d-1 做 OLS 回归的斜率 beta（等价 qlib 的 Slope($close, d)）。"""
    t = np.arange(d, dtype=float)
    w = t - t.mean()
    denom = float(w @ w)
    return x.rolling(d).apply(lambda a: float(np.dot(a, w) / denom), raw=True)


def _rsqr_resi(x, slope, d):
    """由斜率推导 R²（Rsquare）与残差（Resi）。"""
    mean = x.rolling(d).mean()
    var_pop = x.rolling(d).var(ddof=0)
    t = np.arange(d, dtype=float)
    w = t - t.mean()
    ssxx = float(w @ w)
    rsqr = (slope ** 2) * ssxx / (var_pop * d)
    resi = (x - mean) - slope * ((d - 1) / 2.0)
    return rsqr, resi


def _idxmax(x, d):
    """距窗口内最高价的交易日数（0 = 当日最高）。"""
    return x.rolling(d).apply(lambda a: float(d - 1 - np.argmax(a)), raw=True)


def _idxmin(x, d):
    """距窗口内最低价的交易日数（0 = 当日最低）。"""
    return x.rolling(d).apply(lambda a: float(d - 1 - np.argmin(a)), raw=True)


def compute_alpha158(data):
    """输入 data（量价宽表字典），返回 {因子名: 因子宽表}，共 158 个因子。"""
    close = data['close']
    open_ = data['open']
    high = data['high']
    low = data['low']
    volume = data['volume']
    vwap = data['vwap']

    factors = {}

    # ---------- KBAR：9 个不滚动特征 ----------
    denom_hl = high - low + 1e-12
    max_oc = np.maximum(open_, close)
    min_oc = np.minimum(open_, close)
    factors['KMID'] = (close - open_) / open_
    factors['KLEN'] = (high - low) / open_
    factors['KMID2'] = (close - open_) / denom_hl
    factors['KUP'] = (high - max_oc) / open_
    factors['KUP2'] = (high - max_oc) / denom_hl
    factors['KLOW'] = (min_oc - low) / open_
    factors['KLOW2'] = (min_oc - low) / denom_hl
    factors['KSFT'] = (2 * close - high - low) / open_
    factors['KSFT2'] = (2 * close - high - low) / denom_hl

    # ---------- Price：4 个原始价格特征（窗口 0，按最新收盘价归一） ----------
    factors['OPEN0'] = open_ / close
    factors['HIGH0'] = high / close
    factors['LOW0'] = low / close
    factors['VWAP0'] = vwap / close

    # ---------- 预计算滚动用到的中间量 ----------
    prev_close = close.shift(1)
    ret1 = close / prev_close                 # $close/Ref($close,1)
    chg = close - prev_close
    abs_chg = chg.abs()
    pos_chg = chg.clip(lower=0)               # Greater($close-Ref($close,1), 0)
    neg_chg = (-chg).clip(lower=0)            # Greater(Ref($close,1)-$close, 0)

    prev_vol = volume.shift(1).replace(0, np.nan)
    vol_chg = volume - prev_vol
    abs_vol_chg = vol_chg.abs()
    pos_vol_chg = vol_chg.clip(lower=0)
    neg_vol_chg = (-vol_chg).clip(lower=0)

    log_vol = np.log(volume + 1)              # Log($volume+1)
    log_vol_ratio = np.log(volume / prev_vol + 1)   # Log($volume/Ref($volume,1)+1)

    up = (close > prev_close).astype(float)   # $close>Ref($close,1)
    down = (close < prev_close).astype(float)  # $close<Ref($close,1)

    abs_ret_vol = (ret1 - 1).abs() * volume   # Abs($close/Ref($close,1)-1)*$volume

    # ---------- Rolling：29 类 × 5 窗口 ----------
    for d in WINDOWS:
        s = str(d)
        # 简单窗口统计
        factors['ROC' + s] = close.shift(d) / close
        factors['MA' + s] = close.rolling(d).mean() / close
        factors['STD' + s] = close.rolling(d).std() / close

        # OLS 三兄弟：BETA / RSQR / RESI
        slope = _slope(close, d)
        rsqr, resi = _rsqr_resi(close, slope, d)
        factors['BETA' + s] = slope / close
        factors['RSQR' + s] = rsqr
        factors['RESI' + s] = resi / close

        # 高低极值 / 分位 / 排名 / 位置
        factors['MAX' + s] = high.rolling(d).max() / close
        factors['MIN' + s] = low.rolling(d).min() / close
        factors['QTLU' + s] = close.rolling(d).quantile(0.8) / close
        factors['QTLD' + s] = close.rolling(d).quantile(0.2) / close
        factors['RANK' + s] = close.rolling(d).rank(pct=True)

        rmin = low.rolling(d).min()
        rmax = high.rolling(d).max()
        factors['RSV' + s] = (close - rmin) / (rmax - rmin + 1e-12)

        idxmax = _idxmax(high, d)
        idxmin = _idxmin(low, d)
        factors['IMAX' + s] = idxmax / d
        factors['IMIN' + s] = idxmin / d
        factors['IMXD' + s] = (idxmax - idxmin) / d

        # 相关性
        factors['CORR' + s] = close.rolling(d).corr(log_vol)
        factors['CORD' + s] = ret1.rolling(d).corr(log_vol_ratio)

        # 涨跌天数统计
        factors['CNTP' + s] = up.rolling(d).mean()
        factors['CNTN' + s] = down.rolling(d).mean()
        factors['CNTD' + s] = up.rolling(d).mean() - down.rolling(d).mean()

        # 涨跌幅累计（RSI 类）
        sum_abs_chg = abs_chg.rolling(d).sum()
        factors['SUMP' + s] = pos_chg.rolling(d).sum() / (sum_abs_chg + 1e-12)
        factors['SUMN' + s] = neg_chg.rolling(d).sum() / (sum_abs_chg + 1e-12)
        factors['SUMD' + s] = (pos_chg.rolling(d).sum() - neg_chg.rolling(d).sum()) / (sum_abs_chg + 1e-12)

        # 成交量
        factors['VMA' + s] = volume.rolling(d).mean() / (volume + 1e-12)
        factors['VSTD' + s] = volume.rolling(d).std() / (volume + 1e-12)
        factors['WVMA' + s] = abs_ret_vol.rolling(d).std() / (abs_ret_vol.rolling(d).mean() + 1e-12)

        sum_abs_vol_chg = abs_vol_chg.rolling(d).sum()
        factors['VSUMP' + s] = pos_vol_chg.rolling(d).sum() / (sum_abs_vol_chg + 1e-12)
        factors['VSUMN' + s] = neg_vol_chg.rolling(d).sum() / (sum_abs_vol_chg + 1e-12)
        factors['VSUMD' + s] = (pos_vol_chg.rolling(d).sum() - neg_vol_chg.rolling(d).sum()) / (sum_abs_vol_chg + 1e-12)

    return factors


# 批量因子注册表：{因子集名: 计算函数}，函数签名 compute(data) -> {因子名: 因子宽表}
FACTOR_SETS = {
    'alpha158': compute_alpha158,
}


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
    """中性化：每个截面 OLS: factor ~ ln(市值) + 行业哑变量，取残差。
    行业来自 industry_map（symbol -> 行业），市值来自 mcap 宽表；缺省即跳过对应项。"""
    has_ind = bool(industry_map)
    has_cap = mcap is not None
    if not has_ind and not has_cap:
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
                X_parts.append(dum[:, 1:])
        if has_cap:
            cap = lncap.loc[d].reindex(valid).values
            finite = np.isfinite(cap)
            if finite.sum() >= MIN_CS_SAMPLE:
                cap = np.where(finite, cap, np.nanmedian(cap[finite]))
                X_parts.append(cap.reshape(-1, 1))
        X = np.concatenate(X_parts, axis=1)
        if X.shape[1] >= len(valid):
            skipped_dof += 1
            continue
        y = factor.loc[d].reindex(valid).values
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        out.loc[d, valid] = y - X @ coef

    out = out.sub(out.mean(axis=1), axis=0).div(out.std(axis=1), axis=0)
    return out


def load_industry_map(path):
    """读取行业映射 CSV（industry_result .csv），返回 {symbol: 行业名}。

    文件列：code（如 000012.XSHE）+ 行业列（默认 sw_l1_name 申万一级行业）。
    把 code 转成与 aligned_data 一致的 symbol 格式（SHSE./SZSE. 前缀）。
    """
    if not os.path.exists(path):
        print('[警告] 行业文件不存在: %s，跳过行业中性化' % path)
        return {}
    df = pd.read_csv(path, encoding='utf-8-sig', dtype=str)
    if 'code' not in df.columns or INDUSTRY_COL not in df.columns:
        print('[警告] 行业文件缺少 code / %s 列，跳过行业中性化' % INDUSTRY_COL)
        return {}

    exch_map = {'XSHG': 'SHSE', 'XSHE': 'SZSE', 'XBEI': 'BJSE'}
    out = {}
    for code, ind in zip(df['code'], df[INDUSTRY_COL]):
        if pd.isna(code) or pd.isna(ind):
            continue
        code, ind = str(code).strip(), str(ind).strip()
        if not code or not ind:
            continue
        num, _, exch = code.partition('.')
        out['%s.%s' % (exch_map.get(exch, exch), num)] = ind
    print('读取行业映射 %d 只（字段 %s，%d 个行业）'
          % (len(out), INDUSTRY_COL, len(set(out.values()))))
    return out


def process_factor(factor, name='', industry_map=None, mcap=None):
    """单个因子清洗：缺失 -> 去极值 -> 标准化 -> 中性化。返回清洗后的因子宽表。"""
    # 1. 缺失值处理
    miss_ratio = factor.isna().mean()
    drop_cols = miss_ratio[miss_ratio > MAX_MISSING_RATIO].index.tolist()
    if drop_cols:
        factor = factor.drop(columns=drop_cols)
    factor = factor.replace([np.inf, -np.inf], np.nan)
    factor = factor.apply(lambda row: row.fillna(row.median()), axis=1)  # 截面中位数填充
    factor = factor.ffill(limit=10)                                      # 时间方向前值填充
    factor = factor.dropna(axis=0, how='any')

    # 2. 去极值
    factor = winsorize_mad(factor, n=MAD_N)

    # 3. 标准化：截面 z-score
    factor = factor.sub(factor.mean(axis=1), axis=0).div(factor.std(axis=1), axis=0)

    # 4. 中性化（行业 / 市值，各自由开关独立控制）
    if DO_NEUTRALIZE or DO_INDUSTRY_NEUTRALIZE:
        factor = neutralize(factor, industry_map, mcap)

    factor = factor.replace([np.inf, -np.inf], np.nan)
    factor = factor.apply(lambda row: row.fillna(row.median()), axis=1)
    return factor


# =====================================================================
# 输出：因子长表（每一个标的每一天每一种因子的因子值）
# =====================================================================
def save_outputs(factors):
    """把多个因子的清洗结果合并成一张长表并保存（流式写入，避免一次性拼接超大表）。

    输出列：trade_date, symbol, factor_name, factor_category, factor_value
    （一行 = 某股票在某交易日某一个因子的因子值）。
    文件按 factor_name → trade_date → symbol 排序（逐个因子追加，因子内由 stack() 保证有序）。
    """
    if not factors:
        raise RuntimeError('因子集为空')

    # 写之前先把上次的同名结果归档，避免换参数重跑时覆盖丢失
    archive_outputs(OUTPUT_DIR, ['%s_factor_values_long.csv' % FACTOR_SET_NAME, RETURN_FILE],
                    tag=make_tag(FACTOR_SET_NAME, START_DATE, END_DATE,
                                 '市值中性' if DO_NEUTRALIZE else '无市值中性',
                                 '行业中性' if DO_INDUSTRY_NEUTRALIZE else '无行业中性'),
                    params={'因子集': FACTOR_SET_NAME, '窗口': list(WINDOWS),
                            '区间': '%s ~ %s' % (START_DATE, END_DATE),
                            '市值中性化': DO_NEUTRALIZE, '行业中性化': DO_INDUSTRY_NEUTRALIZE,
                            '去极值MAD': MAD_N, '缺失率阈值': MAX_MISSING_RATIO},
                    script='因子值以及收益率计算.py')

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    long_path = os.path.join(OUTPUT_DIR, '%s_factor_values_long.csv' % FACTOR_SET_NAME)

    n_factors, n_rows, n_days, n_symbols = 0, 0, set(), set()
    with open(long_path, 'w', encoding='utf-8-sig', newline='') as fh:
        header = True
        for name in sorted(factors):
            wide = factors[name]
            if wide.shape[1] == 0:
                print('[警告] 因子 %s 无有效股票，跳过' % name)
                continue
            long_df = wide.stack().rename('factor_value').reset_index()
            long_df.columns = ['trade_date', 'symbol', 'factor_value']
            long_df = long_df.dropna(subset=['factor_value'])
            long_df['trade_date'] = long_df['trade_date'].dt.strftime('%Y-%m-%d')
            long_df['factor_name'] = name
            long_df['factor_category'] = FACTOR_SET_NAME
            long_df = long_df[['trade_date', 'symbol', 'factor_name',
                               'factor_category', 'factor_value']]
            long_df.to_csv(fh, index=False, header=header)
            header = False
            n_factors += 1
            n_rows += len(long_df)
            n_days.update(long_df['trade_date'].unique())
            n_symbols.update(long_df['symbol'].unique())

    if n_factors == 0:
        raise RuntimeError('所有因子表均为空：请加大 WARMUP_DAYS 或调大 MAX_MISSING_RATIO')

    print('=' * 60)
    print('因子长表已保存: %s' % long_path)
    print('因子集 %s：%d 个因子，共 %d 行（%d 天 × %d 股）'
          % (FACTOR_SET_NAME, n_factors, n_rows, len(n_days), len(n_symbols)))
    print('前 10 个因子:', sorted(factors)[:10])
    return long_path


# =====================================================================
# 输出：收益率宽表（日期 × 股票，日频收益率，供 IC 检测）
# =====================================================================
def save_return_wide(data):
    """输出「收益率宽表」：日期 × 股票，值 = 当日简单收益率。

    与因子长表同目录（OUTPUT_DIR）、同股票池、同日期区间。
    收益率口径：用「后复权收盘价」的单日涨跌幅 pct_change()。停牌日因前值填充，收益为 0。
    注意：收益率是标的一级的日频序列，对每一个因子都相同。
    """
    close = data['close']
    ret = close.pct_change()
    idx = pd.to_datetime(ret.index)
    ret = ret[(idx >= pd.Timestamp(START_DATE)) & (idx <= pd.Timestamp(END_DATE))]
    ret = ret.replace([np.inf, -np.inf], np.nan)

    out_path = os.path.join(OUTPUT_DIR, RETURN_FILE)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ret.to_csv(out_path, encoding='utf-8-sig')
    print('收益率宽表已保存: %s（%d 天 × %d 股）' % (out_path, ret.shape[0], ret.shape[1]))
    return ret


# =====================================================================
# 读表：读取 aligned_data.csv，重建 data 字典
# =====================================================================
def load_data():
    """读取 ALIGNED_FILE 重建 data 字典；DO_NEUTRALIZE 开启时才经 fetch_mktcap() 拉取市值合并。

    tot_mv 数据来源：掘金 stk_get_daily_mktvalue 接口（经 fetch_mktcap() 拉取，带缓存），
    aligned_data.csv 本身不含该列；市值中性化关闭时跳过拉取，tot_mv 列全为空。
    """
    long_df = pd.read_csv(ALIGNED_FILE, encoding='utf-8-sig')
    long_df['date'] = pd.to_datetime(long_df['date'])

    # 若原始表已带 tot_mv 列，先移除，统一改为由 fetch_mktcap() 拉取，保证字段来源一致
    if MCAP_FIELD in long_df.columns:
        long_df = long_df.drop(columns=[MCAP_FIELD])

    if DO_NEUTRALIZE:
        # 拉取市值并合并进 long_df
        symbols = sorted(long_df['symbol'].unique())
        mcap_wide = fetch_mktcap(symbols)
        if mcap_wide is not None:
            mcap_long = mcap_wide.stack().rename(MCAP_FIELD).reset_index()
            mcap_long.columns = ['date', 'symbol', MCAP_FIELD]
            mcap_long['date'] = pd.to_datetime(mcap_long['date'])
            long_df = long_df.merge(mcap_long, on=['date', 'symbol'], how='left')
        else:
            long_df[MCAP_FIELD] = np.nan
            print('[警告] 市值数据未取到，%s 列将全为空' % MCAP_FIELD)
    else:
        long_df[MCAP_FIELD] = np.nan

    fields = ['open', 'high', 'low', 'close', 'volume', 'amount', 'vwap', 'free_shr', MCAP_FIELD]
    data = {}
    for f in fields:
        data[f] = long_df.pivot_table(index='date', columns='symbol', values=f, aggfunc='last')
    print('已读取对齐数据: %s（%d 天 × %d 股）'
          % (ALIGNED_FILE, data['close'].shape[0], data['close'].shape[1]))
    return data


# =====================================================================
# 主流程
# =====================================================================
def main():
    print('步骤 1/5：读取对齐数据%s...'
          % (' + 拉取市值（fetch_mktcap）' if DO_NEUTRALIZE else ''))
    data = load_data()                                   # 1. 读表（按开关拉市值）

    compute = FACTOR_SETS[FACTOR_SET_NAME]               # 2. 批量因子逻辑（← 修改这里）
    print('步骤 2/5：计算因子集 %s...' % FACTOR_SET_NAME)
    raw_factors = compute(data)

    # 对齐到 close 的索引/列，并切回正式区间 [START_DATE, END_DATE]
    base_idx = data['close'].index
    base_cols = data['close'].columns
    raw_factors = {k: v.reindex(index=base_idx, columns=base_cols)
                   for k, v in raw_factors.items()}
    start_mask = pd.to_datetime(base_idx) >= pd.Timestamp(START_DATE)
    end_mask = pd.to_datetime(base_idx) <= pd.Timestamp(END_DATE)
    raw_factors = {k: v[start_mask & end_mask] for k, v in raw_factors.items()}

    industry_map = load_industry_map(INDUSTRY_FILE) if DO_INDUSTRY_NEUTRALIZE else {}  # 行业映射（读 industry_result .csv）
    mcap = data[MCAP_FIELD] if DO_NEUTRALIZE else None                         # 市值（load_data 内已由 fetch_mktcap 拉取）

    print('步骤 3/5：逐因子清洗（缺失/去极值/标准化/中性化）...')
    processed, total = {}, len(raw_factors)
    for i, (k, v) in enumerate(raw_factors.items(), 1):
        processed[k] = process_factor(v, k, industry_map, mcap)
        if i % 20 == 0 or i == total:
            print('  清洗进度 %d/%d' % (i, total))
    del raw_factors                                      # 释放原始因子内存
    print('因子清洗完成：%d 个因子' % len(processed))

    print('步骤 4/5：输出因子长表...')
    save_outputs(processed)                              # 4. 输出因子长表
    print('步骤 5/5：输出收益率宽表...')
    save_return_wide(data)                               # 5. 输出收益率宽表
    print('全部完成。')


if __name__ == '__main__':
    main()
