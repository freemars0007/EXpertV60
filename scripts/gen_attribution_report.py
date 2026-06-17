"""V60 完整绩效归因报告生成器 (中文版)"""
import sys, json
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np

sys.path.insert(0, 'D:/EXpertbuddy')

from engine.config import load_config
from engine.data import DataEngine
from engine.factors import FactorEngine
from engine.signals import SignalChain, SimpleRegimeDetector, GoldModulationSignal
from engine.weights import (
    WeightPipeline, SimpleRegimeBaseWeighter, GoldModulationAdjuster,
    DeepValueBooster, ExtremeBullBooster, MomentumAdjuster, VolParityAdjuster, CorrelationBreaker,
    DrawdownBreaker, VolAdaptiveAdjuster,
)
from engine.portfolio import PortfolioConstructor, RebalanceRule
from engine.backtest import BacktestEngine, PerformanceAnalyzer

CSS = """*{margin:0;padding:0;box-sizing:border-box}
body{font-family:"Microsoft YaHei","PingFang SC",sans-serif;background:#f5f5f5;color:#2c2c2a;line-height:1.6}
.container{max-width:1100px;margin:0 auto;padding:20px}
h1{font-size:22px;font-weight:600}
h2{font-size:16px;font-weight:600;margin:20px 0 10px;color:#534AB7;border-bottom:2px solid #e0e0e0;padding-bottom:4px}
.sub{font-size:13px;color:#888}
.card{background:#fff;border-radius:12px;padding:20px;margin-bottom:16px;border:0.5px solid #e0e0e0}
.grid2{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.metric{text-align:center;padding:12px;background:#f9f9f9;border-radius:8px}
.metric .val{font-size:22px;font-weight:600;color:#3C3489}
.metric .lbl{font-size:11px;color:#888;margin-top:2px}
.metric-sm{text-align:center;padding:8px;background:#f9f9f9;border-radius:6px}
.metric-sm .val{font-size:16px;font-weight:600;color:#534AB7}
.metric-sm .lbl{font-size:10px;color:#888}
.chart-wrap{position:relative;height:340px;margin:8px 0}
.chart-wrap-sm{position:relative;height:220px}
.green{color:#0F6E56}.red{color:#A32D2D}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:8px 12px;text-align:right;border-bottom:0.5px solid #e0e0e0}
th{font-weight:500;color:#888;font-size:12px}
td:first-child,th:first-child{text-align:left}"""

REGIME_CN = {'CN Breadth > 50%': 'CN广度牛市 (>50%)', 'CN Breadth <= 50%': 'CN广度熊市 (≤50%)'}


def run_full_backtest():
    cfg = load_config("strategy_config_simple")
    de = DataEngine(cfg)
    fe = FactorEngine(cfg, de)
    sc = SignalChain([SimpleRegimeDetector(cfg), GoldModulationSignal(cfg)])
    wp = WeightPipeline([
        SimpleRegimeBaseWeighter(cfg), GoldModulationAdjuster(cfg),
        DeepValueBooster(cfg), ExtremeBullBooster(cfg),
        MomentumAdjuster(cfg), VolParityAdjuster(cfg),
        CorrelationBreaker(cfg), DrawdownBreaker(cfg), VolAdaptiveAdjuster(cfg),
    ])
    builder = PortfolioConstructor(cfg, fe, de)
    bt = BacktestEngine(cfg, de, fe, sc, wp, builder, RebalanceRule(cfg))
    data = de.load_all(warm_up=True)
    fe.build(data)
    edf, tby = bt.run(data)
    pa = PerformanceAnalyzer()
    p = pa.analyze(edf, sum(tby.values()))
    regime_stats = _regime_attribution(edf)
    risk_attr = _risk_attribution(edf)
    trade_analysis = _trade_analysis(tby, edf)
    return {'performance': p, 'trades_total': sum(tby.values()),
            'annual_trades': {str(k): v for k, v in tby.items()},
            'equity': [{'date': str(r.date), 'total': float(r.total), 'n': int(r.n)} for _, r in edf.iterrows()],
            'regime_attribution': regime_stats, 'risk_attribution': risk_attr,
            'trade_analysis': trade_analysis}


def _regime_attribution(edf):
    if 'cn_b' not in edf.columns:
        return {'note': 'regime data not available'}
    edf = edf.copy()
    edf['ret'] = edf['total'].pct_change()
    edf['cn_bull'] = edf['cn_b'] > 0.50
    stats = {}
    for label, mask in [('CN Breadth > 50%', edf['cn_bull']), ('CN Breadth <= 50%', ~edf['cn_bull'])]:
        sub = edf[mask]
        if len(sub) < 5:
            continue
        wr = sub['ret']; n = len(wr)
        ret = (sub['total'].iloc[-1] / sub['total'].iloc[0]) ** (52 / n) - 1 if n > 0 else 0
        stats[label] = {'weeks': n, 'total_return': round(float((sub['total'].iloc[-1] / sub['total'].iloc[0] - 1) * 100), 2),
                        'annual_ret': round(float(ret * 100), 2),
                        'vol': round(float(wr.std() * np.sqrt(52) * 100), 2),
                        'sharpe': round(float(wr.mean() / wr.std() * np.sqrt(52)) if wr.std() > 0 else 0, 2),
                        'share': round(n / len(edf) * 100, 1)}
    return stats


def _risk_attribution(edf):
    edf = edf.copy()
    edf['ret'] = edf['total'].pct_change().fillna(0)
    rets = edf['ret'].dropna()
    if len(rets) < 10:
        return {}
    var95 = np.percentile(rets, 5); var99 = np.percentile(rets, 1)
    cvar95 = rets[rets <= var95].mean()
    peak = edf['total'].expanding().max()
    dd = edf['total'] / peak - 1
    max_dd_idx = dd.idxmin()
    max_dd_idx = edf.index[max_dd_idx] if isinstance(max_dd_idx, (int, np.integer)) else max_dd_idx
    peak_row = edf.loc[:max_dd_idx]
    peak_before = peak_row['total'].max()
    peak_mask = edf['total'] == peak_before
    peak_idx = peak_mask[peak_mask].index[0] if peak_mask.any() else edf.index[0]
    after_peak = edf.loc[peak_idx:]
    recovery = after_peak[after_peak['total'] >= peak_before]
    recovery_idx = recovery.index[0] if len(recovery) > 0 else edf.index[-1]
    return {'weekly_var95': round(float(var95 * 100), 2), 'weekly_var99': round(float(var99 * 100), 2),
            'weekly_cvar95': round(float(cvar95 * 100), 2),
            'max_dd_date': str(max_dd_idx.date()) if hasattr(max_dd_idx, 'date') else str(max_dd_idx)[:10],
            'max_dd_peak_date': str(peak_idx.date()) if hasattr(peak_idx, 'date') else str(peak_idx)[:10],
            'recovery_date': str(recovery_idx.date()) if hasattr(recovery_idx, 'date') else str(recovery_idx)[:10],
            'positive_weeks': int((rets > 0).sum()), 'negative_weeks': int((rets < 0).sum()),
            'win_rate': round(float((rets > 0).sum() / len(rets) * 100), 1),
            'avg_win': round(float(rets[rets > 0].mean() * 100), 2),
            'avg_loss': round(float(rets[rets < 0].mean() * 100), 2)}


def _trade_analysis(tby, edf):
    total = sum(tby.values()); ny = len(tby)
    return {'total_trades': total, 'avg_per_year': round(total / ny, 0) if ny > 0 else 0,
            'max_year': max(tby.items(), key=lambda x: x[1]) if tby else (0, 0)}


def generate_html_report(data):
    p = data['performance']; eq = data['equity']
    ra = data.get('regime_attribution', {}); risk = data.get('risk_attribution', {})
    ta = data.get('trade_analysis', {}); tby = data['annual_trades']

    eq_dates = json.dumps([e['date'][:10] for e in eq])
    eq_total = json.dumps([e['total'] for e in eq])
    annual_json = json.dumps(p['annual_returns'])

    yr_rows = "".join(f'<tr><td>{yr_str[:4]}</td><td class="{"green" if ret>=0 else "red"}">{ret:+.2f}%</td><td>{tby.get(yr_str[:4],0)}</td></tr>\n' for yr_str, ret in sorted(p['annual_returns'].items()))

    regime_rows = "".join(f'<tr><td>{REGIME_CN.get(l,l)}</td><td>{s["weeks"]}周</td><td>{s["total_return"]}%</td><td>{s["sharpe"]}</td><td>{s["share"]}%</td></tr>\n' for l, s in ra.items() if isinstance(s, dict))

    dd_info = f"{risk.get('max_dd_date','?')} (峰顶: {risk.get('max_dd_peak_date','?')}, 恢复: {risk.get('recovery_date','?')})"

    parts = []
    parts.append(f'''<!DOCTYPE html><html lang="zh"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>V60 Fusion v10 绩效归因报告</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script><style>{CSS}</style></head><body><div class="container">
<h1>V60 Fusion v10 &mdash; 绩效归因报告</h1>
<p class="sub">2026-06-17 &middot; 2018-2025 回测 &middot; 周频调仓 &middot; 固化参数 (无优化)</p>
<div class="card"><h2>1. 绩效概要</h2><div class="grid4">
<div class="metric"><div class="val">{p["annual_return"]:+.2f}%</div><div class="lbl">年化收益</div></div>
<div class="metric"><div class="val">{p["sharpe"]:.4f}</div><div class="lbl">夏普比率</div></div>
<div class="metric"><div class="val">{p["max_drawdown"]:+.2f}%</div><div class="lbl">最大回撤</div></div>
<div class="metric"><div class="val">{p["final_value"]:,.0f}</div><div class="lbl">终值 (初始100万)</div></div>
<div class="metric"><div class="val">{p["annual_vol"]:.2f}%</div><div class="lbl">年化波动率</div></div>
<div class="metric"><div class="val">{p["sortino"]:.4f}</div><div class="lbl">索提诺比率</div></div>
<div class="metric"><div class="val">{p["calmar"]:.4f}</div><div class="lbl">卡尔玛比率</div></div>
<div class="metric"><div class="val">{data["trades_total"]} ({data["trades_total"]/8:.0f}/年)</div><div class="lbl">总交易数</div></div>
</div></div>
<div class="grid2">
<div class="card"><h2>2. 净值曲线</h2><div class="chart-wrap-sm"><canvas id="eqChart"></canvas></div></div>
<div class="card"><h2>3. 回撤曲线</h2><div class="chart-wrap-sm"><canvas id="ddChart"></canvas></div></div>
</div>
<div class="grid2">
<div class="card"><h2>4. 年度收益</h2><div class="chart-wrap-sm"><canvas id="yrChart"></canvas></div></div>
<div class="card"><h2>5. 逐年明细</h2>
<table><tr><th>年份</th><th>收益</th><th>交易</th></tr>{yr_rows}</table></div>
</div>
<div class="card"><h2>6. 体制归因 (按CN广度)</h2>
<table><tr><th>市场状态</th><th>周数</th><th>累计收益</th><th>夏普</th><th>时间占比</th></tr>{regime_rows}</table>
<p style="font-size:12px;color:#888;margin-top:8px">* CN广度 = A股ETF在MA200上方的比例。牛市 &gt; 50%, 熊市 &le; 50%.</p></div>
<div class="card"><h2>7. 风险归因</h2><div class="grid3">
<div class="metric-sm"><div class="val">{risk.get("weekly_var95","?")}%</div><div class="lbl">周度 VaR 95%</div></div>
<div class="metric-sm"><div class="val">{risk.get("weekly_var99","?")}%</div><div class="lbl">周度 VaR 99%</div></div>
<div class="metric-sm"><div class="val">{risk.get("weekly_cvar95","?")}%</div><div class="lbl">周度 CVaR 95%</div></div>
<div class="metric-sm"><div class="val">{risk.get("win_rate","?")}%</div><div class="lbl">周胜率</div></div>
<div class="metric-sm"><div class="val">{risk.get("avg_win","?")}%</div><div class="lbl">平均盈利周</div></div>
<div class="metric-sm"><div class="val">{risk.get("avg_loss","?")}%</div><div class="lbl">平均亏损周</div></div>
</div>
<p style="font-size:12px;color:#888;margin-top:8px">
最大回撤日期: {dd_info}<br>盈利周: {risk.get("positive_weeks","?")} / 亏损周: {risk.get("negative_weeks","?")} &middot; 负收益年: {p["neg_years"]}/{p["n_years"]:.0f}</p></div>
<div class="card"><h2>8. 交易分析</h2><div class="grid3">
<div class="metric-sm"><div class="val">{ta["total_trades"]}</div><div class="lbl">总交易</div></div>
<div class="metric-sm"><div class="val">{ta["avg_per_year"]:.0f}</div><div class="lbl">年均交易</div></div>
<div class="metric-sm"><div class="val">{ta["max_year"][0]}年 ({ta["max_year"][1]}笔)</div><div class="lbl">最活跃年份</div></div>
</div></div>
<div class="card"><h2>9. 策略配置</h2><table>
<tr><th>组件</th><th>配置</th></tr>
<tr><td>因子集</td><td>动量得分(0.33) + 趋势得分(0.33) + 波动动量(0.34)</td></tr>
<tr><td>动量得分</td><td>Σ mom(1/3/5/20/60日)×权重, 截断[-1,1] 缩放[0,1]</td></tr>
<tr><td>趋势得分</td><td>Mean(价格>MA20, >MA60, >MA200) = 三均线对齐度</td></tr>
<tr><td>波动动量</td><td>60日动量 / 60日年化波动率, 截断[-2,2] 缩放[0,1]</td></tr>
<tr><td>体制检测</td><td>4状态: CN广度(50%) × OS MA200(0%) = 双牛/A股领涨/海外领涨/防御</td></tr>
<tr><td>体制权重</td><td>双牛: 海外50% / A股40% / 黄金5% / 债券5%</td></tr>
<tr><td>权重管道</td><td>体制基础(p0) 黄金调节(p5) 动量微调(p10) 波动平价(p20) 相关断路(p30) 回撤断路(p40) 波动自适应(p50)</td></tr>
<tr><td>风控参数</td><td>14日波动率目标20% / 最低仓位20% / 回撤断路器: -10%/-15%/-20%</td></tr>
<tr><td>调仓规则</td><td>每周五, 30%容差, 6%最低交易额, 15bp单边成本</td></tr>
<tr><td>黄金调节</td><td>双牛+黄金弱势(-3%) = 黄金5%. 非双牛+黄金强势(+5%在MA200上) = 黄金最低35%</td></tr>
<tr><td>持仓配置</td><td>双牛: OSx3 A股x5 黄金x1. OS领涨: OSx3 A股x2. 防御: OSx1 A股x2</td></tr>
<tr><td>弹性池</td><td>16只候选, 双牛时按得分取前5只</td></tr>
<tr><td>WFA过拟合风险</td><td>中等 (纯验证, 无样本内优化)</td></tr>
</table></div></div>
<script>var D={eq_dates};var T={eq_total};var AR={annual_json};
(function(){{var peak=0,dd=T.map(function(v){{peak=Math.max(peak,v);return(v/peak-1)*100;}});
new Chart(document.getElementById("eqChart"),{{type:"line",data:{{labels:D,datasets:[{{data:T.map(function(v){{return v/10000;}}),borderColor:"#7F77DD",backgroundColor:"rgba(127,119,221,0.05)",fill:true,borderWidth:2,pointRadius:0,tension:0.1}}]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{title:{{display:true,text:"净值 (万元)"}}}},x:{{ticks:{{maxTicksLimit:10,maxRotation:30}}}}}}}}}});
new Chart(document.getElementById("ddChart"),{{type:"line",data:{{labels:D,datasets:[{{data:dd,borderColor:"#D85A30",backgroundColor:"rgba(216,90,48,0.1)",fill:true,borderWidth:1.5,pointRadius:0,tension:0.1}}]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{max:0,title:{{display:true,text:"回撤 %"}}}},x:{{ticks:{{maxTicksLimit:10,maxRotation:30}}}}}}}}}});
var Y=Object.keys(AR).sort(),YV=Y.map(function(y){{return AR[y];}}),YC=YV.map(function(v){{return v>=0?"#1D9E75":"#D85A30";}});
new Chart(document.getElementById("yrChart"),{{type:"bar",data:{{labels:Y,datasets:[{{data:YV,backgroundColor:YC,borderRadius:4}}]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{title:{{display:true,text:"%"}}}},x:{{ticks:{{maxRotation:30}}}}}}}}}});
}})();</script></body></html>''')

    html = '\n'.join(parts)
    out = Path("D:/EXpertbuddy/output/v60_attribution_report.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding='utf-8')
    print(f"Report: {out} ({len(html)} bytes)")

    json_out = Path("D:/EXpertbuddy/output/v60_attribution_data.json")
    with open(json_out, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    print(f"Data:   {json_out}")


if __name__ == '__main__':
    data = run_full_backtest()
    generate_html_report(data)
