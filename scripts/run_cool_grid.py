"""Daily cooldown grid — fast test"""
import sys; sys.path.insert(0,'D:/EXpertbuddy/scripts')
import daily_cool_grid as d
import gc

cds, lbs, mts = [10, 20, 40], [0.15, 0.25, 0.35], [0.03, 0.05, 0.07]
results = []
for cd in cds:
    for lb in lbs:
        for mt in mts:
            p = d.run_daily_cd(cd, lb, mt)
            p['cd'], p['lb'], p['mt'] = cd, lb, mt
            results.append(p)
            gc.collect()
            print(f'cd={cd}d lb={lb:.0%} mt={mt:.1%} ar={p["ar"]:+.2f}% sh={p["sh"]:.4f} dd={p["dd"]:+.2f}% t={p["tpy"]:.0f}/yr n={p["neg"]}')

ars=[r['ar'] for r in results]; shs=[r['sh'] for r in results]
dds=[r['dd'] for r in results]; trs=[r['tpy'] for r in results]
def nm(v): return [(x-min(v))/max(1,max(v)-min(v)) for x in v]
for i,r in enumerate(results): r['score']=round(nm(ars)[i]*0.4+nm(shs)[i]*0.3+nm(dds)[i]*0.1+nm([1-x for x in nm(trs)])[i]*0.2, 3)
results.sort(key=lambda r: -r['score'])
print()
print(f"{'CD':>4} {'Band':>5} {'MT':>5} {'AR':>7} {'Sharpe':>8} {'DD':>7} {'Neg':>4} {'T/yr':>6} {'Score':>6}")
for r in results:
    print(f"{r['cd']:>4}d {r['lb']:>4.0%} {r['mt']:>4.1%} {r['ar']:+7.2f}% {r['sh']:8.4f} {r['dd']:+7.2f}% {r['neg']:>4} {r['tpy']:>5.0f} {r['score']:>6.3f}")
print(f"\nBi-weekly: AR=+14.24% Sharpe=1.20 DD=-13.69% Trades=50/yr")
