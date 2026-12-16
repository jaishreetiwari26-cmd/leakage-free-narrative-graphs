import pandas as pd, numpy as np, json, sys, time
sys.path.insert(0, '/home/claude/src')
from core import *
t0 = time.time()
pn = build_panel(14, keep_graphs=True)
gms = pn.attrs['graph_ms']; graphs = pn.attrs['graphs']
t1 = time.time()
pn = add_sgc(pn, graphs); t_sgc = time.time() - t1
pn = prep(pn)
pn, TEMP = add_temporal(pn)
# betweenness sparsity among present nodes
pres = pn[pn.lpr > 0]
btw_zero = float((pres.btw == 0).mean())
pn.attrs = {}
pn.to_pickle('/home/claude/work/panel_main.pkl')
y = label(pn)
sets = {
    'Mention level': ['logM', 'logM7'],
    'Growth': ['G'],
    'Engagement': ['E'],
    'Sentiment (VADER)': ['S'],
    'Sentiment (LM finance)': ['L'],
    'All activity': ACT + ['L'],
    'Graph only (past-only)': GR,
    'SGC message passing': ['logM', 'logM7', 'G'] + SGC,
    'Activity + graph (past-only)': ACT + ['L'] + GR,
    'Activity + graph + SGC': ACT + ['L'] + GR + SGC,
    'Activity + graph (whole-period, leaky)': ACT + ['L'] + ST,
}
hgb = {'HGB activity': ACT + ['L'], 'HGB activity + graph': ACT + ['L'] + GR, 'HGB activity + graph + SGC': ACT + ['L'] + GR + SGC}
mlp = {'MLP activity': ACT + ['L'], 'Temporal graph MLP': ACT + ['L'] + GR + SGC + TEMP}
R, paired, info = evaluate(pn, y, sets, B=1000, hgb_sets=hgb, mlp_sets=mlp)
cmp = {k: paired(a, b) for k, (a, b) in {
    'graph_vs_act': ('Activity + graph (past-only)', 'All activity'),
    'sgc_vs_act': ('Activity + graph + SGC', 'All activity'),
    'leaky_vs_past': ('Activity + graph (whole-period, leaky)', 'Activity + graph (past-only)'),
    'hgb_graph_vs_act': ('HGB activity + graph', 'HGB activity'),
    'hgb_sgc_vs_act': ('HGB activity + graph + SGC', 'HGB activity'),
    'tgmlp_vs_mlp': ('Temporal graph MLP', 'MLP activity'),
    'tgmlp_vs_lr_act': ('Temporal graph MLP', 'All activity')}.items()}
pd.set_option('display.width', 250)
print(R.round(3).to_string())
print(json.dumps({k: {m: [round(x, 3) for x in v] for m, v in d.items()} for k, d in cmp.items()}, indent=0))
info.update(btw_zero=round(btw_zero, 3), graph_ms=[round(x, 2) for x in gms], t_sgc=round(t_sgc, 2), surge_total=int(y.sum()), surge_rate=round(float(y.mean()), 4),
            nodes_med=None, total_s=round(time.time() - t0, 1))
print(info)
R.to_csv('/home/claude/work/main_detection.csv')
json.dump(dict(cmp={k: {m: list(map(float, v)) for m, v in d.items()} for k, d in cmp.items()}, info=info), open('/home/claude/work/main_cmp.json', 'w'), indent=1)
