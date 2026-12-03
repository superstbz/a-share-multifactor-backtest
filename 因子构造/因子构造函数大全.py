###因子名称##
##需要的量价或者财务数据
##因子运算逻辑

import numpy as np



'''20日乖离率'''
def compute_bias(close, n=20):
    """BIAS 乖离率"""
    ma = close.rolling(n).mean()
    return (close - ma) / ma * 100.0

'''60日变动速率'''
def compute_ROC(close, n=60):
    #ROC60:60日变动速率
    ax = close-close.shift(n)
    bx = close.shift(n)
    return (ax/bx.replace(0,np.nan))*100.0

'''5日移动均线'''
def compute_MAC5(close, n=5):
    mac = close.rolling(n).mean()
    return (mac/close)*100.0

'''26日指数移动均线'''
def compute_EMAC26(close, n=26):
    ema = close.ewm(span=n, adjust=False).mean()
    #adjust=false标准ema,ture则归一化
    return (ema/close)*100.0

'''12日量变动速率指标'''
def compute_VROC(volume, n=12):
    a = volume-volume.shift(n)
    return a/volume.shift(n).replace(0,np.nan)*100.0

'''240日平均换手率'''
def compute_VOL240(free_shr,volume, n=240):
    shr = free_shr.replace(0, np.nan)
    daily_turnover = volume / shr * 100.0  # 逐日换手率
    return daily_turnover.rolling(n).mean()