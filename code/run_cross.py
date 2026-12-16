import pandas as pd, numpy as np, json, networkx as nx, itertools
from scipy.stats import spearmanr, pearsonr
from collections import defaultdict
pn = pd.read_pickle('/home/claude/work/panel_main.pkl')
em = pd.read_pickle('/home/claude/work/em.pkl'); em = em[em.date >= '2021-01-28']
pn['E'] = 0.5 * pn.I / (pn.I.max() + 1e-6) + 0.5 * pn.C / (pn.C.max() + 1e-6)
pn['V'] = 0.6 * pn.G + 0.4 * pn.E
act = pn[pn.M > 0].copy()
thr = act.V.quantile(0.85)
rng = np.random.default_rng(2)

def graph_pr(sub):
    posts = sub.groupby('id').entity.apply(lambda s: sorted(set(s)))
    G = nx.Graph(); G.add_nodes_from(sorted(pn.entity.unique()))
    for ents in posts:
        for a, b in itertools.combinations(ents, 2):
            G.add_edge(a, b, weight=G.get_edge_data(a, b, {'weight': 0})['weight'] + 1)
    return pd.Series(nx.pagerank(G, weight='weight'))

def sp_ci(x, y, B=2000):
    r = spearmanr(x, y)
    bs = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(B))]
    return round(r[0], 3), float(f'{r[1]:.2g}'), np.round(np.nanpercentile(bs, [2.5, 97.5]), 3).tolist()

res = {}
# (a) whole-period descriptive, n=63
viral_days = act[act.V >= thr].groupby('entity').size().reindex(pn.entity.unique()).fillna(0)
st = pn.groupby('entity').s_pr.first()
res['static_pr_vs_viraldays'] = sp_ci(st.values, viral_days[st.index].values)
tot = act.groupby('entity').M.sum()
res['mentions_vs_viraldays'] = sp_ci(tot.values, viral_days[tot.index].values)
# drop GME, AMC
k = ~st.index.isin(['GME', 'AMC'])
res['static_pr_vs_viraldays_noGMEAMC'] = sp_ci(st[k].values, viral_days[st.index][k].values)
# (b) prospective: graph before 1 May, outcome from 1 May
pr_early = graph_pr(em[em.date < '2021-05-01'])
late = act[act.date >= '2021-05-01']
vd_late = late[late.V >= thr].groupby('entity').size().reindex(pr_early.index).fillna(0)
m_early = act[act.date < '2021-05-01'].groupby('entity').M.sum().reindex(pr_early.index).fillna(0)
res['early_pr_vs_late_viraldays'] = sp_ci(pr_early.values, vd_late.values)
res['early_mentions_vs_late_viraldays'] = sp_ci(m_early.values, vd_late.values)
# partial Spearman: residualise ranks on early mentions
rk = lambda s: pd.Series(s).rank().values
def resid(y, x):
    X = np.column_stack([np.ones(len(x)), x]); return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
a, b = resid(rk(pr_early.values), rk(m_early.values)), resid(rk(vd_late.values), rk(m_early.values))
res['partial_early_pr_late_given_mentions'] = [round(pearsonr(a, b)[0], 3), float(f'{pearsonr(a, b)[1]:.2g}')]
res['n'] = len(st); res['thr_V'] = round(float(thr), 3)
print(json.dumps(res, indent=1))
json.dump(res, open('/home/claude/work/cross_main.json', 'w'), indent=1)
