"""
V60 Fusion v9 — 双引擎动态配置策略
四因子(动量+VQP+LVM+估值) + 动态弹性池
周频 | 42 ETFs | 2018-2025
"""
import struct, json, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

VIPDOC = Path("D:/tools/hlzq/vipdoc")
OUT_DIR = Path("D:/EXpertbuddy/output")
START, END = pd.Timestamp('2018-01-01'), pd.Timestamp('2025-12-31')
COST = 0.0015

# 估值数据（akshare 指数PE/PB历史）
_val_master = None
def _load_valuation():
    global _val_master
    if _val_master is None:
        try:
            _val_master = pd.read_csv(OUT_DIR.parent / "data" / "index_valuation_master.csv", parse_dates=['date'])
        except: pass
    return _val_master

# ETF→指数 估值映射
VAL_INDEX_MAP = {
    '510300.SH':'沪深300','510050.SH':'上证50','159919.SZ':'沪深300',
    '510500.SH':'中证500','512880.SH':'中证500','512800.SH':'上证50',
    '512010.SH':'上证50','512690.SH':'沪深300','512890.SH':'上证红利',
    '159915.SZ':'创业板50','512100.SH':'中证1000','512660.SH':'中证1000',
    '512720.SH':'中证1000','512170.SH':'创业板50','159995.SZ':'创业板50',
    '512580.SH':'中证500','159928.SZ':'沪深300','515880.SH':'中证1000',
    '512480.SH':'创业板50',
}

def val_score(date, code):
    """估值因子：PE分位越低 → 得分越高"""
    pct = _get_pe_pct(date, code)
    if pct is None: return 0
    return max(0, 1 - pct/100) * 1.5  # 0 to 1.5

def _get_pe_pct(date, code):
    """获取PE分位值 (全历史, 2005至今)"""
    vm = _load_valuation()
    if vm is None: return None
    idx_name = VAL_INDEX_MAP.get(code)
    if idx_name is None: return None
    d = vm[(vm['index']==idx_name)&(vm['date']==pd.Timestamp(date))]['PE_pct']
    if len(d)==0: return None
    return d.iloc[0]

# ============================================================
# ETF池 (34只)
# ============================================================
CN_EQUITY = ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ',
             '512880.SH','512690.SH','512100.SH','512010.SH','512480.SH',
             '512800.SH','512660.SH','512720.SH','512170.SH','512890.SH',
             '159995.SZ','512580.SH','159928.SZ','515880.SH']
# 新增: 159928 消费ETF(防御) + 515880 通信ETF(周期轮动)
CN_GOLD   = ['518880.SH','518800.SH','159934.SZ','159937.SZ','518600.SH']
CN_BOND   = ['511010.SH','511260.SH','511220.SH','511380.SH']
OS_EQ     = ['513100.SH','513500.SH','159941.SZ','159632.SZ','513520.SH','513300.SH']

ALL_CODES = CN_EQUITY + CN_GOLD + CN_BOND + OS_EQ

# 自适应弹性池 (双牛时按动量自动选前3只加入选股池)
ELASTIC_CANDIDATES = [
    '588000.SH','512480.SH','515880.SH',   # 科创50, 半导体, 通信
    '159915.SZ','512100.SH','159995.SZ',   # 创业板, 中证1000, 芯片
    '512660.SH','512720.SH','512880.SH',   # 军工, 计算机, 证券
    '159819.SZ','515050.SH','516160.SH',   # AI, 5G, 新能源
    '159869.SZ','159808.SZ','516510.SH',   # 游戏, 云计算, 智能汽车
    '512400.SH',                           # 有色金属
]
ALL_CODES = CN_EQUITY + CN_GOLD + CN_BOND + OS_EQ + ELASTIC_CANDIDATES

# 弹性ETF (双牛时动量加分)
ELASTIC_ETFS = {'159915.SZ','512100.SH','512480.SH','512660.SH','512720.SH','159995.SZ','515880.SH'}

# CN牛市状态（P2波动率情绪激活域）
CN_BULL_KEYS = {(1,1,1),(1,1,0),(1,0,1),(1,0,0)}

# ============================================================
# 八状态权重矩阵 [CN_bull, OS_bull, Gold_bull] → {os, cn_eq, cn_gold, cn_bond}
# ============================================================
REGIME_MATRIX = {
    (1,1,1): {'os':0.45,'cn_eq':0.25,'cn_gold':0.25,'cn_bond':0.05},    # 双牛：CN提至25%
    (1,1,0): {'os':0.55,'cn_eq':0.25,'cn_gold':0.10,'cn_bond':0.10},    # 双牛(金弱)
    (1,0,1): {'os':0.15,'cn_eq':0.40,'cn_gold':0.40,'cn_bond':0.05},    # A股独强+金
    (1,0,0): {'os':0.10,'cn_eq':0.40,'cn_gold':0.30,'cn_bond':0.20},    # A股独强(谨慎)
    (0,1,1): {'os':0.40,'cn_eq':0.05,'cn_gold':0.50,'cn_bond':0.05},    # 海外独强+金
    (0,1,0): {'os':0.45,'cn_eq':0.05,'cn_gold':0.35,'cn_bond':0.15},    # 海外独强
    (0,0,1): {'os':0.05,'cn_eq':0.05,'cn_gold':0.80,'cn_bond':0.10},    # 全面防御+金
    (0,0,0): {'os':0.05,'cn_eq':0.02,'cn_gold':0.35,'cn_bond':0.58},    # 全面防御(债主)
}

# ============================================================
# DATA
# ============================================================
def load_day(mkt, code):
    pfx = 'sh' if mkt == 'SH' else 'sz'
    fp = VIPDOC / mkt.lower() / 'lday' / f'{pfx}{code}.day'
    if not fp.exists(): return None
    try:
        raw = fp.read_bytes(); n = len(raw) // 32
        dd = []
        for i in range(n):
            v = struct.unpack('8I', raw[i*32:(i+1)*32])
            if v[0] < 19000000: continue
            y, m, d = v[0]//10000, (v[0]//100)%100, v[0]%100
            dd.append({'date': pd.Timestamp(y,m,d),
                       'open': v[1]/100, 'high': v[2]/100,
                       'low': v[3]/100, 'close': v[4]/100,
                       'volume': v[5], 'amount': v[6]})
        return pd.DataFrame(dd).sort_values('date').set_index('date')
    except: return None

def load_all():
    data = {}
    for c in ALL_CODES:
        code, mkt = c.split('.')
        df = load_day(mkt, code)
        if df is not None: data[c] = df
    return data

# ============================================================
# SIGNALS
# ============================================================
def cn_breadth(date, data):
    """A股权益ETF的MA200线上占比"""
    abv, tot = 0, 0
    for c in CN_EQUITY:
        if c not in data or date not in data[c].index: continue
        df = data[c]; idx = df.index.get_loc(date)
        nd = min(200, idx+1)
        if nd < 60: continue
        ma = df.iloc[idx-nd+1:idx+1]['close'].mean()
        if df.iloc[idx]['close'] > ma: abv += 1
        tot += 1
    return abv / max(tot, 1), tot > 0

def os_bull(date, data):
    """纳指在MA200之上？"""
    ref = '513100.SH'
    if ref not in data or date not in data[ref].index: return False, 0
    df = data[ref]; idx = df.index.get_loc(date)
    nd = min(200, idx+1)
    if nd < 60: return True, 0
    ma = df.iloc[idx-nd+1:idx+1]['close'].mean()
    return df.iloc[idx]['close'] > ma, 0

def gold_bull(date, data):
    """黄金在MA200之上？"""
    ref = '518880.SH'
    if ref not in data or date not in data[ref].index: return True
    df = data[ref]; idx = df.index.get_loc(date)
    nd = min(200, idx+1)
    if nd < 60: return True
    ma = df.iloc[idx-nd+1:idx+1]['close'].mean()
    return df.iloc[idx]['close'] > ma

# ============================================================
# v9 Final: 四因子评分 (动量+VQP+LVM+估值)
# ============================================================
def eq_mom(date, code, data):
    """四因子评分: 动量45% + VQP25% + LVM20% + 估值10%"""
    if code not in data or date not in data[code].index: return -999
    df = data[code]; idx = df.index.get_loc(date); px = df.iloc[idx]['close']
    # 1. 动量
    s, nf = 0, 0
    for lag, w in [(21,0.30), (63,0.30), (126,0.25), (252,0.15)]:
        if idx >= lag: s += (px / df.iloc[idx-lag]['close'] - 1) * w; nf += 1
    mom = s / max(nf, 1) * 4 if nf > 0 else 0
    # 2. 量价 + 3. 振幅 + 4. 流动性
    vpq = lvm = liq = 0
    if idx >= 20 and 'volume' in df.columns:
        vol_ma20 = df.iloc[idx-19:idx+1]['volume'].mean()
        vpq = (df.iloc[idx]['volume'] / max(vol_ma20, 1) - 1) * (px / df.iloc[idx-20]['close'] - 1 if idx >= 20 else 0)
        _amps = [(df.iloc[j]['high'] - df.iloc[j]['low']) / max(df.iloc[j]['close'], 0.01) for j in range(idx-19, idx+1)]
        _avg_amp = np.mean(_amps) if _amps else 0.05
        lvm = (1.0 / max(_avg_amp, 0.001)) * 0.01
    if idx >= 20 and 'amount' in df.columns:
        liq = np.log1p(df.iloc[idx-19:idx+1]['amount'].mean() / 1e8) * 0.01
    score = mom * 0.45 + vpq * 0.25 + lvm * 0.20 + val_score(date, code) * 0.10
    return score

def os_mom(date, code, data):
    """跨境ETF分数: 动量 + MA220 BIAS反转"""
    if code not in data or date not in data[code].index: return -999
    df = data[code]; idx = df.index.get_loc(date)
    px = df.iloc[idx]['close']
    if idx < 120: return -999
    mom6 = px / df.iloc[idx-126]['close'] - 1
    mom12 = px / df.iloc[idx-252]['close'] - 1 if idx >= 252 else mom6
    base = mom6 * 0.6 + mom12 * 0.4
    
    # MA220 BIAS反转: 乖离<-10%且动量弱 → 反转加分
    if idx >= 220:
        ma220 = df.iloc[idx-219:idx+1]['close'].mean()
        bias = px / ma220 - 1
        if bias < -0.10:
            rev = -bias  # 乖离越负反转分越高（0~∞）
            rev_w = max(0, 0.05 - mom6) / 0.05  # mom6<5%时激活
            rev_w = min(rev_w, 1.0)
            return base * (1 - rev_w * 0.3) + rev * rev_w * 0.5
    return base

# ============================================================
# P1: 黄金弱势检测 + P2: 波动率情绪
# ============================================================
def gold_weak(date, data):
    """P1: 黄金弱势 — 3月动量<0 OR MA200斜率向下"""
    ref = '518880.SH'
    if ref not in data or date not in data[ref].index: return False
    df = data[ref]; idx = df.index.get_loc(date)
    if idx < 63: return False
    if df.iloc[idx]['close'] / df.iloc[idx-63]['close'] - 1 < -0.03:
        return True
    return False

def cn_vol_pct(date, data, window=252):
    """P2: CN 21日年化波动率在滚动窗口中的百分位"""
    ref = '510300.SH'
    if ref not in data or date not in data[ref].index: return 50.0
    df = data[ref]; idx = df.index.get_loc(date)
    if idx < 42: return 50.0
    cur_ret = df.iloc[idx-20:idx+1]['close'].pct_change().dropna()
    cur_vol = cur_ret.std() * np.sqrt(252) if len(cur_ret) > 5 else 0.30
    hist_vols = []; w = min(idx, window)
    for i in range(21, w, 21):
        s = idx - i
        if s >= 20:
            r = df.iloc[s-20:s+1]['close'].pct_change().dropna()
            if len(r) > 10: hist_vols.append(r.std() * np.sqrt(252))
    if len(hist_vols) < 5: return 50.0
    return sum(1 for v in hist_vols if v < cur_vol) / len(hist_vols) * 100

# ============================================================
# SELECTION
# ============================================================
def select_cn_eq(date, data, target_wt, n_select=8, elastic_boost=False):
    """选CN权益ETF（动量排名）"""
    scores = []
    for c in CN_EQUITY:
        s = eq_mom(date, c, data)
        if s > -900:
            if elastic_boost and c in ELASTIC_ETFS: s += 0.01
            scores.append((c, s))
    scores.sort(key=lambda x: -x[1])
    n = min(n_select, len(scores))
    if n == 0: return []
    return [(c, target_wt / n) for c, _ in scores[:n]]

def select_cn_gold(date, data, target_wt, n=3):
    av = [c for c in CN_GOLD if c in data and date in data[c].index]
    nn = min(n, len(av))
    return [(c, target_wt / nn) for c in av[:nn]] if nn > 0 else []

def select_cn_bond(date, data, target_wt, n=2):
    av = [c for c in CN_BOND if c in data and date in data[c].index]
    nn = min(n, len(av))
    return [(c, target_wt / nn) for c in av[:nn]] if nn > 0 else []

def select_os(date, data, target_wt, n=4):
    scores = []
    for c in OS_EQ:
        s = os_mom(date, c, data)
        if s > -900: scores.append((c, s))
    scores.sort(key=lambda x: -x[1])
    n = min(n, len(scores))
    if n == 0: return []
    return [(c, target_wt / n) for c, _ in scores[:n]]

# v9: 动态池版本（接受可变ETF列表）
def select_cn_eq_dyn(date, data, target_wt, cn_pool, n_select=8, elastic_boost=False):
    scores = []
    for c in cn_pool:
        s = eq_mom(date, c, data)
        if s > -900:
            if elastic_boost and c in ELASTIC_ETFS: s += 0.01
            scores.append((c, s))
    scores.sort(key=lambda x: -x[1])
    n = min(n_select, len(scores))
    if n == 0: return []
    return [(c, target_wt / n) for c, _ in scores[:n]]

def select_os_dyn(date, data, target_wt, os_pool, n=4):
    scores = []
    for c in os_pool:
        s = os_mom(date, c, data)
        if s > -900: scores.append((c, s))
    scores.sort(key=lambda x: -x[1])
    n = min(n, len(scores))
    if n == 0: return []
    return [(c, target_wt / n) for c, _ in scores[:n]]

# ============================================================
# ADJUSTMENTS
# ============================================================
def momentum_adjust(date, data, base_w):
    """动量调整：正动量市场加权重"""
    cn_mom = sum(1 for c in CN_EQUITY[:3] if eq_mom(date, c, data) > 0) / 3
    os_mom_score = sum(1 for c in ['513100.SH','513500.SH'] if os_mom(date, c, data) > 0) / 2
    
    w = dict(base_w)
    dr = max(1e-10, w['os'] + w['cn_eq'])
    w['os'] += 0.05 * os_mom_score - 0.05 * cn_mom
    w['os'] = max(0.05, min(0.80, w['os']))
    w['cn_eq'] = dr - w['os']
    w['cn_gold'] = w.get('cn_gold', 0.05)
    w['cn_bond'] = w.get('cn_bond', 0.05)
    return w

def vol_parity(date, data, base_w):
    """波动率平价：缩减高波动资产"""
    cn_vols = []
    for c in CN_EQUITY[:5]:
        if c in data and date in data[c].index:
            df = data[c]; idx = df.index.get_loc(date)
            if idx >= 63:
                rets = df.iloc[idx-62:idx+1]['close'].pct_change().dropna()
                cn_vols.append(rets.std() * np.sqrt(252))
    
    os_vols = []
    for c in ['513100.SH','513500.SH']:
        if c in data and date in data[c].index:
            df = data[c]; idx = df.index.get_loc(date)
            if idx >= 63:
                rets = df.iloc[idx-62:idx+1]['close'].pct_change().dropna()
                os_vols.append(rets.std() * np.sqrt(252))
    
    if not cn_vols or not os_vols: return base_w
    
    cn_v = np.mean(cn_vols); os_v = np.mean(os_vols)
    ratio = cn_v / max(os_v, 1e-10)
    adj = np.clip(ratio, 0.7, 1.3)
    
    w = dict(base_w)
    w['os'] *= adj; w['cn_eq'] *= (2 - adj)
    s = w['os'] + w['cn_eq'] + w.get('cn_gold',0) + w.get('cn_bond',0)
    for k in w: w[k] /= max(s, 1e-10)
    return w

def correlation_cb(date, data, base_w, equity_hist):
    """相关性断路器"""
    if len(equity_hist) < 63: return base_w
    
    cn_ret = []; os_ret = []
    ref_cn = '510300.SH'; ref_os = '513100.SH'
    
    for d in equity_hist[-63:]:
        if ref_cn in data and d in data[ref_cn].index:
            df = data[ref_cn]; idx = df.index.get_loc(d)
            if idx > 0: cn_ret.append(df.iloc[idx]['close']/df.iloc[idx-1]['close']-1)
        if ref_os in data and d in data[ref_os].index:
            df = data[ref_os]; idx = df.index.get_loc(d)
            if idx > 0: os_ret.append(df.iloc[idx]['close']/df.iloc[idx-1]['close']-1)
    
    min_len = min(len(cn_ret), len(os_ret))
    if min_len < 30: return base_w
    
    corr = np.corrcoef(cn_ret[:min_len], os_ret[:min_len])[0,1]
    
    w = dict(base_w)
    eq_total = w['os'] + w['cn_eq']
    if corr > 0.70:
        reduce = 0.10
        w['os'] = max(0.05, w['os'] - reduce * 0.6)
        w['cn_eq'] = max(0.02, w['cn_eq'] - reduce * 0.4)
        w['cn_gold'] = w.get('cn_gold', 0.05) + reduce
    elif corr < -0.10:
        boost = 0.10
        w['os'] = min(0.80, w['os'] + boost * 0.4)
        w['cn_eq'] = min(0.40, w['cn_eq'] + boost * 0.6)
        w['cn_gold'] = max(0.05, w.get('cn_gold', 0.05) - boost)
    
    s = sum(w.values())
    for k in w: w[k] /= max(s, 1e-10)
    return w

def dd_cb(tv, peak, base_w):
    """回撤断路器"""
    dd = (tv / max(peak, 1) - 1) if peak > 0 else 0
    
    if dd > -0.10: return base_w  # DD within 10%
    
    w = dict(base_w)
    eq_total = w['os'] + w['cn_eq']
    
    if dd < -0.20:
        w['os'] *= 0.25; w['cn_eq'] *= 0.25
    elif dd < -0.15:
        w['os'] *= 0.50; w['cn_eq'] *= 0.50
    
    reduced = eq_total - (w['os'] + w['cn_eq'])
    w['cn_gold'] = w.get('cn_gold', 0.05) + reduced * 0.70
    w['cn_bond'] = w.get('cn_bond', 0.05) + reduced * 0.30
    
    s = sum(w.values())
    for k in w: w[k] /= max(s, 1e-10)
    return w

# ============================================================
# MAIN STRATEGY
# ============================================================
def run(data):
    all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
    # 周频 (每周五)
    rebalance_dates = [d for d in all_d if d.weekday()==4 and START<=d<=END]
    
    cash = 1_000_000; holdings = {}; trades_by_year = defaultdict(int); equity = []
    peak = 1_000_000
    
    print(f"V60 Fusion: {len(rebalance_dates)} weekly rebalances, {len(data)} ETFs")
    
    for idx, date in enumerate(rebalance_dates):
        if idx % 52 == 0:
            tv = cash + sum(holdings.get(c,0)*data[c].loc[date]['close']
                          for c in holdings if c in data and date in data[c].index)
            print(f"  {date.date()} total={tv:,.0f}")
        
        # 1. 三信号
        cn_b, _ = cn_breadth(date, data)
        os_b, _ = os_bull(date, data)
        g_b = gold_bull(date, data)
        
        cn_sig = 1 if cn_b > 0.50 else 0
        
        # V型反转: 广度30-50%且2月内从<15%跳升>15% → 提前按牛
        if cn_sig == 0 and cn_b > 0.30:
            past_8w = [e['cn_b'] for e in equity[-8:] if 'cn_b' in e]
            if past_8w and any(p < 0.15 for p in past_8w):
                if cn_b - min(past_8w) > 0.15:
                    cn_sig = 1
        
        os_sig = 1 if os_b else 0
        g_sig = 1 if g_b else 0
        
        key = (cn_sig, os_sig, g_sig)
        base_w = REGIME_MATRIX.get(key, REGIME_MATRIX[(0,0,0)])
        base_w = dict(base_w)
        
        # P1: 双牛黄金弱势 → 减持黄金至10%，释放仓位分配给权益
        is_dual_bull = (key == (1,1,1))
        if is_dual_bull and gold_weak(date, data):
            release = base_w['cn_gold'] - 0.10
            if release > 0:
                base_w['cn_gold'] = 0.10
                eq_sum = base_w['os'] + base_w['cn_eq']
                base_w['os'] += release * base_w['os'] / eq_sum
                base_w['cn_eq'] += release * base_w['cn_eq'] / eq_sum
        
        # 2. 调整因子
        dates_so_far = [e['date'] for e in equity[-63:]] if equity else []
        w = momentum_adjust(date, data, base_w)
        w = vol_parity(date, data, w)
        w = correlation_cb(date, data, w, dates_so_far)
        
        tv = cash + sum(holdings.get(c,0)*data[c].loc[date]['close']
                       for c in holdings if c in data and date in data[c].index)
        peak = max(peak, tv)
        w = dd_cb(tv, peak, w)
        
        # --- 波动率自适应仓位 ---
        # 14日历史波动率 vs 18%目标 → 缩仓进现金
        vol_scale = 1.0
        proxy_vols = []
        for pc in ['513100.SH', '510300.SH', '518880.SH']:
            if pc in data and date in data[pc].index:
                pdf = data[pc]; pidx = pdf.index.get_loc(date)
                if pidx >= 14:
                    prets = pdf.iloc[pidx-13:pidx+1]['close'].pct_change().dropna()
                    if len(prets) > 5:
                        proxy_vols.append(prets.std() * np.sqrt(252))
        if proxy_vols:
            cv = np.mean(proxy_vols)
            vol_scale = max(0.20, min(1.0, 0.20 / max(cv, 1e-10)))
        if vol_scale < 1.0:
            for k in ['os', 'cn_eq', 'cn_gold']:
                w[k] = w.get(k, 0) * vol_scale
            w['cash'] = 1.0 - sum(w.values())
        else:
            w.pop('cash', None)
        
        # P2: 低波动率 → 牛市信心增强 → 从债券挪3%给CN权益
        vp = cn_vol_pct(date, data, window=252)
        if key in CN_BULL_KEYS and vp < 30:
            take = min(w.get('cn_bond', 0), 0.03)
            if take > 0:
                w['cn_bond'] = max(0, w.get('cn_bond', 0) - take)
                w['cn_eq'] = w.get('cn_eq', 0) + take
                s = sum(w.values())
                for k in w: w[k] /= max(s, 1e-10)
        
        # 黄金牛市增强：仅非双牛时触发，避免牛市黄金拖累权益
        if g_b and (cn_sig == 0 or os_sig == 0):
            gold_mom3 = 0
            gold_ref = '518880.SH'
            if gold_ref in data and date in data[gold_ref].index:
                df_g = data[gold_ref]; idx_g = df_g.index.get_loc(date)
                if idx_g >= 63:
                    gold_mom3 = df_g.iloc[idx_g]['close'] / df_g.iloc[idx_g-63]['close'] - 1
            if gold_mom3 > 0.05:
                gold_min = 0.35
                cur_gold = w.get('cn_gold', 0)
                if cur_gold < gold_min:
                    deficit = gold_min - cur_gold
                    w['cn_gold'] = gold_min
                    bond_take = min(w.get('cn_bond', 0), deficit * 0.5)
                    w['cn_bond'] = max(0, w.get('cn_bond', 0) - bond_take)
                    remaining = deficit - bond_take
                    if remaining > 0:
                        eq_sum = w['os'] + w['cn_eq']
                        if eq_sum > remaining:
                            w['os'] -= remaining * w['os'] / eq_sum
                            w['cn_eq'] -= remaining * w['cn_eq'] / eq_sum
                        else:
                            w['os'] = 0.03; w['cn_eq'] = 0.02
        
        # 3. 选股（精简持仓6-12只）
        # v9: 自适应弹性池 — 双牛时从候选池按动量自动选前3只
        dynamic_cn = list(CN_EQUITY)
        if is_dual_bull:
            candidates = []
            for c in ELASTIC_CANDIDATES:
                if c in data and date in data[c].index:
                    cs = eq_mom(date, c, data)  # 用现有因子打分
                    if cs > -900: candidates.append((c, cs))
            # 取动量前3名加入基础池
            candidates.sort(key=lambda x: -x[1])
            for c, _ in candidates[:3]:
                if c not in dynamic_cn:
                    dynamic_cn.append(c)
        dynamic_os = list(OS_EQ)
        
        # v9: 动态持仓 — 牛市激进/熊市精简
        if key == (1,1,1):
            n_os, n_cn, n_gold, n_bond = 2, 4, 2, 1   # 双牛9只
        elif key in {(1,1,0), (1,0,1), (0,1,1)}:
            n_os, n_cn, n_gold, n_bond = 2, 4, 2, 1   # 过渡8只
        elif key in {(1,0,0), (0,1,0)}:
            n_os, n_cn, n_gold, n_bond = 2, 3, 2, 1   # 单边8只
        else:
            n_os, n_cn, n_gold, n_bond = 1, 2, 2, 1   # 防御6只
        
        selected = []
        selected += select_os_dyn(date, data, w['os'], dynamic_os, n=n_os)
        selected += select_cn_eq_dyn(date, data, w['cn_eq'], dynamic_cn, n_select=n_cn, elastic_boost=is_dual_bull)
        selected += select_cn_gold(date, data, w.get('cn_gold', 0.05), n=n_gold)
        selected += select_cn_bond(date, data, w.get('cn_bond', 0.05), n=n_bond)
        
        if not selected:
            continue
        
        # 4. 执行
        sel_set = set(s[0] for s in selected)
        hv = sum(holdings.get(c,0)*data[c].loc[date]['close']
                for c in holdings if c in data and date in data[c].index)
        tv = cash + hv
        
        # 卖
        for c, sh in list(holdings.items()):
            if c not in sel_set and c in data and date in data[c].index:
                cash += sh * data[c].loc[date]['close'] * (1 - COST)
                trades_by_year[date.year] += 1
                del holdings[c]
        hv = sum(holdings.get(c,0)*data[c].loc[date]['close']
                for c in holdings if c in data and date in data[c].index)
        tv = cash + hv
        
        for code, tgt_wt in selected:
            if code not in data or date not in data[code].index:
                continue
            px = data[code].loc[date]['close']
            tg = tv * tgt_wt
            cur = holdings.get(code, 0) * px
            diff = tg - cur
            
            # 免交易带: 30% (精简版放宽)
            if code in holdings and holdings[code] > 0:
                actual_wt = cur / tv if tv > 0 else 0
                if abs(actual_wt - tgt_wt) / max(tgt_wt, 0.01) < 0.30:
                    continue
            
            # 最低交易额: 6% 组合价值
            min_trade = tv * 0.06
            if diff > min_trade:
                sh = int(diff / px)
                cst = sh * px * (1 + COST)
                if cst <= cash:
                    cash -= cst
                    holdings[code] = holdings.get(code, 0) + sh
                    trades_by_year[date.year] += 1
            elif diff < -min_trade and holdings.get(code, 0) > 0:
                sh = min(int(-diff / px), holdings[code])
                cash += sh * px * (1 - COST)
                holdings[code] -= sh
                trades_by_year[date.year] += 1
        
        tv2 = cash + sum(holdings.get(c,0)*data[c].loc[date]['close']
                        for c in holdings if c in data and date in data[c].index)
        equity.append({'date': date, 'total': tv2, 'n': len(holdings),
                       'cn_b': cn_b, 'os_sig': os_sig, 'g_sig': g_sig})
    
    return pd.DataFrame(equity), trades_by_year

# ============================================================
# PERFORMANCE
# ============================================================
def perf(edf):
    edf = edf.copy(); edf['date'] = pd.to_datetime(edf['date'])
    ad = pd.date_range(edf['date'].min(), edf['date'].max(), freq='B')
    d = edf.set_index('date').reindex(ad).ffill()
    d['ret'] = d['total'].pct_change()
    
    ny = (d.index[-1] - d.index[0]).days / 365.25
    tr = d['total'].iloc[-1] / d['total'].iloc[0] - 1
    ar = (1 + tr) ** (1 / ny) - 1
    av = d['ret'].std() * np.sqrt(252)
    dd = (d['total'] / d['total'].cummax() - 1).min()
    ann = d['ret'].resample('YE').apply(lambda x: (1+x).prod()-1 if len(x)>0 else 0)
    
    # Calmar ratio
    calmar = ar / abs(dd) if dd != 0 else 0
    
    # Sortino
    neg_ret = d['ret'][d['ret'] < 0]
    down_std = neg_ret.std() * np.sqrt(252) if len(neg_ret) > 0 else 0.01
    sortino = (ar - 0.02) / down_std if down_std > 0 else 0
    
    return {
        'total_return': round(tr * 100, 2),
        'annual_return': round(ar * 100, 2),
        'annual_vol': round(av * 100, 2),
        'sharpe': round((ar - 0.02) / av, 4) if av > 0 else 0,
        'sortino': round(sortino, 4),
        'calmar': round(calmar, 4),
        'max_drawdown': round(dd * 100, 2),
        'neg_years': int((ann < 0).sum()),
        'n_years': round(ny, 1),
        'final_value': round(float(d['total'].iloc[-1]), 0),
        'annual_returns': {str(y)[:10]: round(float(v)*100,2) for y,v in zip(ann.index, ann.values)},
        'total_trades': 0,  # to be filled by caller
    }

# ============================================================
# MAIN
# ============================================================
def main():
    print("Loading 32 ETFs...")
    data = load_all()
    print(f"  Loaded {len(data)} ETFs")
    
    edf, trades_by_year = run(data)
    total_trades = sum(trades_by_year.values())
    p = perf(edf)
    p['total_trades'] = total_trades
    
    print(f"\n{'='*60}")
    print("V60 Fusion Performance")
    print(f"{'='*60}")
    print(f"  Annual Return:  {p['annual_return']:+.2f}%")
    print(f"  Annual Vol:     {p['annual_vol']:.2f}%")
    print(f"  Sharpe:         {p['sharpe']:.4f}")
    print(f"  Sortino:        {p['sortino']:.4f}")
    print(f"  Calmar:         {p['calmar']:.4f}")
    print(f"  Max Drawdown:   {p['max_drawdown']:+.2f}%")
    print(f"  Neg Years:      {p['neg_years']}/{p['n_years']:.0f}")
    print(f"  Total Trades:   {total_trades} ({total_trades/p['n_years']:.0f}/yr)")
    print(f"  Final Value:    {p['final_value']:,.0f}")
    
    print(f"\n  Annual Returns (Trades):")
    for y, r in sorted(p['annual_returns'].items()):
        yr = int(y[:4])
        t = trades_by_year.get(yr, 0)
        flag = "  <--" if r < 0 else ""
        print(f"    {y}: {r:+.2f}%  ({t} trades){flag}")
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        'performance': p,
        'trades': total_trades,
        'annual_trades': dict(trades_by_year),
        'config': {
            'etf_count': len(data),
            'rebalance': 'monthly',
            'start': str(START.date()),
            'end': str(END.date()),
            'cost_per_side': COST,
        },
        'equity': [{'date': str(r.date), 'total': r.total, 'n': r.n}
                   for _, r in edf.iterrows()],
    }
    
    out_path = OUT_DIR / 'v60_fusion_v9_result.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")
    
    return p

if __name__ == '__main__':
    main()
