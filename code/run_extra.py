import sys, json; sys.path.insert(0, '/home/claude/src')
import pandas as pd, numpy as np
from core import *
out = {}
pn = pd.read_pickle('/home/claude/work/panel_main.pkl'); y = label(pn)
A = ACT + ['L']
# (1) 7-day moving-block bootstrap for the main comparisons
sets = {'All activity': A, 'Activity + graph (past-only)': A + GR, 'Activity + graph (whole-period, leaky)': A + ST}
R, paired, info = evaluate(pn, y, sets, B=1000, hgb_sets={'HGB activity': A, 'HGB activity + graph': A + GR}, block=7)
out['block7'] = {k: {m: [round(float(x), 3) for x in v] for m, v in paired(a, b).items()} for k, (a, b) in {
    'graph_vs_act': ('Activity + graph (past-only)', 'All activity'),
    'leaky_vs_past': ('Activity + graph (whole-period, leaky)', 'Activity + graph (past-only)'),
    'hgb_graph_vs_act': ('HGB activity + graph', 'HGB activity')}.items()}
print(out['block7'], flush=True)
# (2) each centrality alone
sets = {'All activity': A, 'PR': A + ['lpr'], 'Strength': A + ['lstr'], 'Betweenness': A + ['lbtw'], 'Eigenvector': A + ['leig'], 'dPR': A + ['ldpr']}
R, paired, info = evaluate(pn, y, sets, B=500)
out['single'] = {k: {m: [round(float(x), 3) for x in v] for m, v in paired(k, 'All activity').items()} for k in ['PR', 'Strength', 'Betweenness', 'Eigenvector', 'dPR']}
print(out['single'], flush=True)
# (3) damping factor
for d in (0.5, 0.95):
    p = prep(build_panel(14, alpha=d)); yy = label(p)
    R, paired, info = evaluate(p, yy, {'All activity': A, 'G': A + GR}, B=500)
    out[f'd{d}'] = {m: [round(float(x), 3) for x in v] for m, v in paired('G', 'All activity').items()}
    print(d, out[f'd{d}'], flush=True)
json.dump(out, open('/home/claude/work/extra.json', 'w'), indent=1)
