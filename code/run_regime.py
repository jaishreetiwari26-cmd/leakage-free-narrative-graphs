import sys, json; sys.path.insert(0, '/home/claude/src')
import core
from core import *
from sklearn.metrics import average_precision_score as ap
pn = pd.read_pickle('/home/claude/work/panel_main.pkl'); y = label(pn); A = ACT + ['L']
evaluate(pn, y, {'act': A, 'graph': A + GR}, B=10)
P = core.LAST_P; rng = np.random.default_rng(4); out = {}
for name, lo, hi in (('Mar-Apr', '2021-03-01', '2021-04-30'), ('May-Aug', '2021-05-01', '2021-08-31')):
    a = P['act'][(P['act'].date >= lo) & (P['act'].date <= hi)].reset_index(drop=True); g = P['graph'][(P['graph'].date >= lo) & (P['graph'].date <= hi)].reset_index(drop=True)
    days = a.date.unique(); rows = [np.where(a.date.values == d)[0] for d in days]; diffs = []
    for _ in range(1000):
        r = np.concatenate([rows[i] for i in rng.choice(len(days), len(days))])
        if a.y.values[r].sum() > 0: diffs.append(ap(g.y.values[r], g.p.values[r]) - ap(a.y.values[r], a.p.values[r]))
    out[name] = dict(pos=int(a.y.sum()), pr_act=round(ap(a.y, a.p), 3), pr_graph=round(ap(g.y, g.p), 3), d=round(ap(g.y, g.p) - ap(a.y, a.p), 3), ci=[round(x, 3) for x in np.percentile(diffs, [2.5, 97.5])])
print(json.dumps(out)); json.dump(out, open('/home/claude/work/regime.json', 'w'))
