import pandas as pd, numpy as np, json, sys
sys.path.insert(0, '/home/claude/src')
from core import *
sets = {'All activity': ACT + ['L'], 'Activity + graph (past-only)': ACT + ['L'] + GR}
rows = []
def go(name, pn, y):
    R, paired, info = evaluate(pn, y, sets, B=500)
    d = paired('Activity + graph (past-only)', 'All activity')
    rows.append(dict(config=name, pos=info['test_pos'], F1_act=R.loc['All activity', 'F1'], F1_graph=R.loc['Activity + graph (past-only)', 'F1'],
                     dF1=d['F1'][0], dF1_lo=d['F1'][1], dF1_hi=d['F1'][2], dPR=d['PRAUC'][0], dPR_lo=d['PRAUC'][1], dPR_hi=d['PRAUC'][2],
                     F1_persist=R.loc['Persistence rule', 'F1']))
    print(rows[-1], flush=True)
base = prep(build_panel(14))
for mult, minm in [(1.5, 5), (2, 5), (3, 5), (2, 3), (2, 10)]:
    go(f'Label: {mult}x mean, >= {minm}', base, label(base, mult, minm))
go('Label: top 10% growth', base, label(base, kind=0.10))
for W in (7, 30):
    p = prep(build_panel(W)); go(f'Graph window {W} days', p, label(p))
p = prep(build_panel(14, binary=True)); go('Binary edges', p, label(p))
for mm in (50,):
    p = prep(build_panel(14, min_mentions=mm)); go(f'{p.entity.nunique()} tickers (>= {mm} pre-test mentions)', p, label(p))
pd.DataFrame(rows).to_csv('/home/claude/work/sensitivity.csv', index=False)
