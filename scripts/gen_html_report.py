"""生成 V60 最终版本 HTML 回测报告 — 修复版"""
import sys, json
from pathlib import Path
sys.path.insert(0, 'D:/EXpertbuddy')

from engine.config import load_config
from engine.data import DataEngine
from engine.factors import FactorEngine
from engine.signals import SignalChain, SimpleRegimeDetector, GoldModulationSignal
from engine.weights import (
    WeightPipeline, SimpleRegimeBaseWeighter, GoldModulationAdjuster,
    MomentumAdjuster, VolParityAdjuster, CorrelationBreaker,
    DrawdownBreaker, VolAdaptiveAdjuster,
)
from engine.portfolio import PortfolioConstructor, RebalanceRule
from engine.backtest import BacktestEngine, PerformanceAnalyzer


def main():
    cfg = load_config("strategy_config_simple")
    de = DataEngine(cfg)
    fe = FactorEngine(cfg, de)
    sc = SignalChain([SimpleRegimeDetector(cfg), GoldModulationSignal(cfg)])
    wp = WeightPipeline([
        SimpleRegimeBaseWeighter(cfg), GoldModulationAdjuster(cfg),
        MomentumAdjuster(cfg), VolParityAdjuster(cfg),
        CorrelationBreaker(cfg), DrawdownBreaker(cfg), VolAdaptiveAdjuster(cfg),
    ])
    builder = PortfolioConstructor(cfg, fe, de)
    rb = RebalanceRule(cfg)
    bt = BacktestEngine(cfg, de, fe, sc, wp, builder, rb)

    data = de.load_all(warm_up=True)
    fe.build(data)
    edf, tby = bt.run(data)
    pa = PerformanceAnalyzer()
    p = pa.analyze(edf, sum(tby.values()))

    # Build data for JS
    eq_dates = [str(r.date) for _, r in edf.iterrows()]
    eq_total = [float(r.total) for _, r in edf.iterrows()]
    annual = p['annual_returns']
    yr_rows = ""
    for yr_str, ret in sorted(annual.items()):
        yr = yr_str[:4]
        t = tby.get(int(yr), 0)
        cls = 'green' if ret >= 0 else 'red'
        tag = 'tag-green' if ret >= 0 else 'tag-yellow'
        lbl = 'Profit' if ret >= 0 else 'Loss'
        yr_rows += f'<tr><td>{yr}</td><td class="{cls}">{ret:+.2f}%</td><td>{t}</td><td><span class="tag {tag}">{lbl}</span></td></tr>\n'

    perf = {
        'ar': f"{p['annual_return']:+.2f}%",
        'sharpe': f"{p['sharpe']:.4f}",
        'sortino': f"{p['sortino']:.4f}",
        'calmar': f"{p['calmar']:.4f}",
        'dd': f"{p['max_drawdown']:+.2f}%",
        'vol': f"{p['annual_vol']:.2f}%",
        'final': f"{p['final_value']:,.0f}",
        'trades': str(sum(tby.values())),
        'neg_years': f"{p['neg_years']}/{p['n_years']:.0f}",
    }

    # Read template
    template = Path("D:/EXpertbuddy/output/v60_report_template.html")
    if not template.exists():
        template = Path("D:/EXpertbuddy/scripts/v60_report_template.html")
    if not template.exists():
        print("ERROR: template not found, writing inline...")
        html = make_inline_html(perf, yr_rows, eq_dates, eq_total, annual, tby)
    else:
        html = template.read_text(encoding='utf-8')
        for key, val in perf.items():
            html = html.replace('{{' + key + '}}', val)
        html = html.replace('{{year_rows}}', yr_rows)
        html = html.replace('{{eq_dates_json}}', json.dumps(eq_dates))
        html = html.replace('{{eq_total_json}}', json.dumps(eq_total))
        html = html.replace('{{annual_json}}', json.dumps(annual))
        html = html.replace('{{annual_trades_json}}', json.dumps({str(k): v for k, v in tby.items()}))

    out = Path("D:/EXpertbuddy/output/v60_final_report.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding='utf-8')
    print(f"Report: {out} ({len(html)} bytes)")

    # Also save template if it didn't exist
    if not template.exists():
        save_template()


def make_inline_html(perf, yr_rows, eq_dates, eq_total, annual, tby):
    """Fallback: inline template if file not found"""
    return f'''<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>V60 Fusion v10 Final | Backtest Report</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f5f5f5;color:#2c2c2a;line-height:1.6}}
.container{{max-width:1100px;margin:0 auto;padding:20px}}
h1{{font-size:22px;font-weight:600;margin-bottom:4px}}
h2{{font-size:16px;font-weight:600;margin:24px 0 12px;color:#534AB7}}
.sub{{font-size:13px;color:#888}}
.card{{background:#fff;border-radius:12px;padding:20px;margin-bottom:16px;border:0.5px solid #e0e0e0}}
.grid2{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}}
.grid4{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}
.metric{{text-align:center;padding:12px;background:#f9f9f9;border-radius:8px}}
.metric .val{{font-size:24px;font-weight:600;color:#3C3489}}
.metric .lbl{{font-size:11px;color:#888;margin-top:2px}}
.chart-wrap{{position:relative;height:320px;margin:8px 0}}
.chart-wrap-sm{{position:relative;height:240px}}
.green{{color:#0F6E56}}.red{{color:#A32D2D}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{padding:8px 12px;text-align:right;border-bottom:0.5px solid #e0e0e0}}
th{{font-weight:500;color:#888;font-size:12px}}
td:first-child,th:first-child{{text-align:left}}
.tag{{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:500}}
.tag-green{{background:#E1F5EE;color:#0F6E56}}
.tag-yellow{{background:#FAEEDA;color:#854F0B}}
</style>
</head>
<body>
<div class="container">
<h1>V60 Fusion v10 Final &mdash; Backtest Report</h1>
<p class="sub">2026-06-17 &middot; 8-year backtest &middot; Weekly rebalance &middot; Fixed params (no optimization)</p>
<div class="card"><h2>Performance Summary</h2>
<div class="grid4">
<div class="metric"><div class="val">{perf['ar']}</div><div class="lbl">Annual Return</div></div>
<div class="metric"><div class="val">{perf['sharpe']}</div><div class="lbl">Sharpe Ratio</div></div>
<div class="metric"><div class="val">{perf['dd']}</div><div class="lbl">Max Drawdown</div></div>
<div class="metric"><div class="val">{perf['final']}</div><div class="lbl">Final Value (from 1M)</div></div>
<div class="metric"><div class="val">{perf['vol']}</div><div class="lbl">Annual Volatility</div></div>
<div class="metric"><div class="val">{perf['sortino']}</div><div class="lbl">Sortino Ratio</div></div>
<div class="metric"><div class="val">{perf['calmar']}</div><div class="lbl">Calmar Ratio</div></div>
<div class="metric"><div class="val">{perf['trades']}</div><div class="lbl">Total Trades</div></div>
</div></div>
<div class="card"><h2>Equity Curve</h2><div class="chart-wrap"><canvas id="eqChart"></canvas></div></div>
<div class="card"><h2>Drawdown</h2><div class="chart-wrap-sm"><canvas id="ddChart"></canvas></div></div>
<div class="grid2">
<div class="card"><h2>Annual Returns</h2><div class="chart-wrap-sm"><canvas id="yrChart"></canvas></div></div>
<div class="card"><h2>Year-by-Year</h2>
<table><tr><th>Year</th><th>Return</th><th>Trades</th><th>Status</th></tr>
{yr_rows}
</table></div>
</div>
<div class="card"><h2>Strategy Configuration</h2>
<table>
<tr><th>Component</th><th>Value</th></tr>
<tr><td>Factor Set</td><td>mom_score (1/3) + trend_score (1/3) + vol_score (1/3)</td></tr>
<tr><td>mom_score</td><td>Weighted composite: mom1(0.8)+mom3(0.6)+mom5(1.0)+mom20(2.0)+mom60(1.2), Clip[-1,1] Scale[0,1]</td></tr>
<tr><td>trend_score</td><td>Avg of 3 binary: price &gt; MA20, MA60, MA200</td></tr>
<tr><td>vol_score</td><td>mom60 / 60d annual vol, Clip[-2,2] Scale[0,1]</td></tr>
<tr><td>Regime</td><td>4-state: CN breadth x OS MA200 (dual_bull / cn_lead / os_lead / defense)</td></tr>
<tr><td>Regime Weights</td><td>dual_bull: OS 50% / CN 40% / Gold 5% / Bond 5%</td></tr>
<tr><td>Pipeline</td><td>Regime Base - Gold Mod - Momentum - VolParity - Corr CB - DD CB - VolAdaptive</td></tr>
<tr><td>Rebalance</td><td>Weekly (Friday), 30% tolerance, 6% min trade, 15bp cost</td></tr>
<tr><td>WFA Risk</td><td>MODERATE (pure validation, no optimization)</td></tr>
<tr><td>ETF Pool</td><td>42 ETFs: 19 CN equity, 5 gold, 4 bond, 6 offshore, 16 elastic</td></tr>
</table></div>
</div>
<script>
var D={json.dumps(eq_dates)};
var T={json.dumps(eq_total)};
var AR={json.dumps(annual)};
var AT={json.dumps({str(k): v for k, v in tby.items()})};
var peak=0;
var dd=T.map(function(v){{peak=Math.max(peak,v);return(v/peak-1)*100;}});
new Chart(document.getElementById('eqChart'),{{type:'line',data:{{labels:D,datasets:[{{data:T.map(function(v){{return v/10000;}}),borderColor:'#7F77DD',backgroundColor:'rgba(127,119,221,0.05)',fill:true,borderWidth:2,pointRadius:0,tension:0.1}}]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{title:{{display:true,text:'Value (10k RMB)'}}}},x:{{ticks:{{maxTicksLimit:12,maxRotation:30}}}}}}}}}});
new Chart(document.getElementById('ddChart'),{{type:'line',data:{{labels:D,datasets:[{{data:dd,borderColor:'#D85A30',backgroundColor:'rgba(216,90,48,0.1)',fill:true,borderWidth:1.5,pointRadius:0,tension:0.1}}]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{max:0,title:{{display:true,text:'Drawdown %'}}}},x:{{ticks:{{maxTicksLimit:12,maxRotation:30}}}}}}}}}});
var Y=Object.keys(AR).sort(),YV=Y.map(function(y){{return AR[y];}}),YC=YV.map(function(v){{return v>=0?'#1D9E75':'#D85A30';}});
new Chart(document.getElementById('yrChart'),{{type:'bar',data:{{labels:Y,datasets:[{{data:YV,backgroundColor:YC,borderRadius:4}}]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{title:{{display:true,text:'Annual Return %'}}}},x:{{ticks:{{maxRotation:30}}}}}}}}}});
</script></body></html>'''


def save_template():
    """Save the HTML template for future use"""
    template = '''<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>V60 Fusion v10 Final | Backtest Report</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f5f5f5;color:#2c2c2a;line-height:1.6}
.container{max-width:1100px;margin:0 auto;padding:20px}
h1{font-size:22px;font-weight:600;margin-bottom:4px}
h2{font-size:16px;font-weight:600;margin:24px 0 12px;color:#534AB7}
.sub{font-size:13px;color:#888}
.card{background:#fff;border-radius:12px;padding:20px;margin-bottom:16px;border:0.5px solid #e0e0e0}
.grid2{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.metric{text-align:center;padding:12px;background:#f9f9f9;border-radius:8px}
.metric .val{font-size:24px;font-weight:600;color:#3C3489}
.metric .lbl{font-size:11px;color:#888;margin-top:2px}
.chart-wrap{position:relative;height:320px;margin:8px 0}
.chart-wrap-sm{position:relative;height:240px}
.green{color:#0F6E56}.red{color:#A32D2D}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:8px 12px;text-align:right;border-bottom:0.5px solid #e0e0e0}
th{font-weight:500;color:#888;font-size:12px}
td:first-child,th:first-child{text-align:left}
.tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:500}
.tag-green{background:#E1F5EE;color:#0F6E56}
.tag-yellow{background:#FAEEDA;color:#854F0B}
</style>
</head>
<body>
<div class="container">
<h1>V60 Fusion v10 Final &mdash; Backtest Report</h1>
<p class="sub">2026-06-17 &middot; 8-year backtest &middot; Weekly rebalance &middot; Fixed params (no optimization)</p>
<div class="card"><h2>Performance Summary</h2>
<div class="grid4">
<div class="metric"><div class="val">{{ar}}</div><div class="lbl">Annual Return</div></div>
<div class="metric"><div class="val">{{sharpe}}</div><div class="lbl">Sharpe Ratio</div></div>
<div class="metric"><div class="val">{{dd}}</div><div class="lbl">Max Drawdown</div></div>
<div class="metric"><div class="val">{{final}}</div><div class="lbl">Final Value (from 1M)</div></div>
<div class="metric"><div class="val">{{vol}}</div><div class="lbl">Annual Volatility</div></div>
<div class="metric"><div class="val">{{sortino}}</div><div class="lbl">Sortino Ratio</div></div>
<div class="metric"><div class="val">{{calmar}}</div><div class="lbl">Calmar Ratio</div></div>
<div class="metric"><div class="val">{{trades}}</div><div class="lbl">Total Trades</div></div>
</div></div>
<div class="card"><h2>Equity Curve</h2><div class="chart-wrap"><canvas id="eqChart"></canvas></div></div>
<div class="card"><h2>Drawdown</h2><div class="chart-wrap-sm"><canvas id="ddChart"></canvas></div></div>
<div class="grid2">
<div class="card"><h2>Annual Returns</h2><div class="chart-wrap-sm"><canvas id="yrChart"></canvas></div></div>
<div class="card"><h2>Year-by-Year</h2>
<table><tr><th>Year</th><th>Return</th><th>Trades</th><th>Status</th></tr>
{{year_rows}}
</table></div>
</div>
<div class="card"><h2>Strategy Configuration</h2>
<table>
<tr><th>Component</th><th>Value</th></tr>
<tr><td>Factor Set</td><td>mom_score (1/3) + trend_score (1/3) + vol_score (1/3)</td></tr>
<tr><td>mom_score</td><td>Weighted composite: mom1(0.8)+mom3(0.6)+mom5(1.0)+mom20(2.0)+mom60(1.2), Clip[-1,1] Scale[0,1]</td></tr>
<tr><td>trend_score</td><td>Avg of 3 binary: price &gt; MA20, MA60, MA200</td></tr>
<tr><td>vol_score</td><td>mom60 / 60d annual vol, Clip[-2,2] Scale[0,1]</td></tr>
<tr><td>Regime</td><td>4-state: CN breadth x OS MA200 (dual_bull / cn_lead / os_lead / defense)</td></tr>
<tr><td>Regime Weights</td><td>dual_bull: OS 50% / CN 40% / Gold 5% / Bond 5%</td></tr>
<tr><td>Pipeline</td><td>Regime Base - Gold Mod - Momentum - VolParity - Corr CB - DD CB - VolAdaptive</td></tr>
<tr><td>Rebalance</td><td>Weekly (Friday), 30% tolerance, 6% min trade, 15bp cost</td></tr>
<tr><td>WFA Risk</td><td>MODERATE (pure validation, no optimization)</td></tr>
<tr><td>ETF Pool</td><td>42 ETFs: 19 CN equity, 5 gold, 4 bond, 6 offshore, 16 elastic</td></tr>
</table></div>
</div>
<script>
window.D={{eq_dates_json}};
window.T={{eq_total_json}};
window.AR={{annual_json}};
window.AT={{annual_trades_json}};
(function(){
var peak=0;
var dd=T.map(function(v){peak=Math.max(peak,v);return(v/peak-1)*100;});
new Chart(document.getElementById('eqChart'),{type:'line',data:{labels:D,datasets:[{data:T.map(function(v){return v/10000;}),borderColor:'#7F77DD',backgroundColor:'rgba(127,119,221,0.05)',fill:true,borderWidth:2,pointRadius:0,tension:0.1}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{y:{title:{display:true,text:'Value (10k RMB)'}},x:{ticks:{maxTicksLimit:12,maxRotation:30}}}}});
new Chart(document.getElementById('ddChart'),{type:'line',data:{labels:D,datasets:[{data:dd,borderColor:'#D85A30',backgroundColor:'rgba(216,90,48,0.1)',fill:true,borderWidth:1.5,pointRadius:0,tension:0.1}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{y:{max:0,title:{display:true,text:'Drawdown %'}},x:{ticks:{maxTicksLimit:12,maxRotation:30}}}}});
var Y=Object.keys(AR).sort(),YV=Y.map(function(y){return AR[y];}),YC=YV.map(function(v){return v>=0?'#1D9E75':'#D85A30';});
new Chart(document.getElementById('yrChart'),{type:'bar',data:{labels:Y,datasets:[{data:YV,backgroundColor:YC,borderRadius:4}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{y:{title:{display:true,text:'Annual Return %'}},x:{ticks:{maxRotation:30}}}}});
})();
</script></body></html>'''
    Path("D:/EXpertbuddy/output/v60_report_template.html").write_text(template, encoding='utf-8')


if __name__ == '__main__':
    main()
