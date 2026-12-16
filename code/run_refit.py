# Check: refit on all (embargoed) training days; threshold-free metrics only
import os, sys, json; os.environ['REFIT'] = '1'
sys.path.insert(0, '/home/claude/src')
from core import *
pn = pd.read_pickle('/home/claude/work/panel_main.pkl'); y = label(pn); A = ACT + ['L']
R, paired, info = evaluate(pn, y, {'All activity': A, 'Activity + graph (past-only)': A + GR, 'Leaky': A + ST}, B=1000)
out = {k: {m: [round(float(x), 3) for x in v] for m, v in paired(a, b).items()} for k, (a, b) in
       {'graph_vs_act': ('Activity + graph (past-only)', 'All activity'), 'leaky_vs_past': ('Leaky', 'Activity + graph (past-only)')}.items()}
out['levels'] = R[['PRAUC', 'ROC']].round(3).to_dict()
print(json.dumps(out)); json.dump(out, open('/home/claude/work/refit_check.json', 'w'), indent=1)
