# Robustness: rule-free (symbol-only) extraction, dictionary and tickers from pre-test posts
import os, sys, json; os.environ['EM_PATH'] = '/home/claude/work/em_v1pre.pkl'
sys.path.insert(0, '/home/claude/src')
from core import *
A = ACT + ['L']
pn = prep(build_panel(14)); y = label(pn)
R, paired, info = evaluate(pn, y, {'All activity': A, 'Activity + graph': A + GR, 'Leaky': A + ST}, B=1000)
out = {'n_tickers': int(pn.entity.nunique()), 'info': info,
       'act': R.loc['All activity', ['F1', 'PRAUC', 'ROC']].round(3).to_dict(),
       'graph': R.loc['Activity + graph', ['F1', 'PRAUC', 'ROC']].round(3).to_dict(),
       'leaky': R.loc['Leaky', ['F1', 'PRAUC', 'ROC']].round(3).to_dict(),
       'graph_vs_act': {m: [round(float(x), 3) for x in v] for m, v in paired('Activity + graph', 'All activity').items()},
       'leaky_vs_past': {m: [round(float(x), 3) for x in v] for m, v in paired('Leaky', 'Activity + graph').items()}}
# corrected top-10% label (threshold from pre-test data), main extraction
os.environ['EM_PATH'] = '/home/claude/work/em.pkl'
p2 = pd.read_pickle('/home/claude/work/panel_main.pkl'); y2 = label(p2, kind=0.10)
R2, paired2, info2 = evaluate(p2, y2, {'All activity': A, 'Activity + graph': A + GR}, B=500)
out['top10_fixed'] = {'pos': info2['test_pos'], **{m: [round(float(x), 3) for x in v] for m, v in paired2('Activity + graph', 'All activity').items()}}
print(json.dumps(out, indent=1)); json.dump(out, open('/home/claude/work/mr1.json', 'w'), indent=1)
