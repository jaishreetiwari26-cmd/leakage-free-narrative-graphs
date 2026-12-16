"""Shared pipeline: panel construction with past-only graphs, detection evaluation."""
import pandas as pd, numpy as np, networkx as nx, itertools, time, warnings
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, roc_auc_score
warnings.filterwarnings('ignore')
DAYS = pd.date_range('2021-01-28', '2021-08-16', freq='D')

def load_em(min_mentions=20):
    import os
    em = pd.read_pickle(os.environ.get('EM_PATH', '/home/claude/work/em.pkl'))
    em = em[em.date >= '2021-01-28']
    tot = em[em.date < '2021-03-01'].groupby('entity').size()  # selection uses pre-test data only
    return em[em.entity.isin(tot[tot >= min_mentions].index)]

def centralities(edges, nodes, alpha=0.85):
    G = nx.Graph(); G.add_nodes_from(nodes)
    for (a, b), w in edges.items(): G.add_edge(a, b, weight=w, dist=1.0 / w)
    n = G.number_of_nodes(); out = {}
    if n == 0: return out, G
    pr = nx.pagerank(G, alpha=alpha, weight='weight', max_iter=2000)
    st = dict(G.degree(weight='weight')); mx = max(st.values()) or 1
    bt = nx.betweenness_centrality(G, weight='dist') if n > 2 else {v: 0 for v in G}
    try: ev = nx.eigenvector_centrality_numpy(G, weight='weight') if G.number_of_edges() else {v: 0 for v in G}
    except Exception: ev = {v: 0 for v in G}
    for v in G: out[v] = (pr[v] * n, st[v] / mx, bt[v], abs(ev[v]))
    return out, G

def build_panel(W=14, binary=False, min_mentions=20, keep_graphs=False, alpha=0.85):
    em = load_em(min_mentions); ENT = sorted(em.entity.unique())
    posts = em.groupby('id').agg(date=('date', 'first'), ents=('entity', lambda s: tuple(sorted(set(s)))))
    pbd = defaultdict(lambda: defaultdict(int))
    for dte, ents in zip(posts.date, posts.ents):
        for a, b in itertools.combinations(ents, 2): pbd[dte][(a, b)] += 1
    nbd = em.groupby('date').entity.apply(set).to_dict()
    rec, tg, graphs = [], [], {}
    for t in DAYS:
        t0 = time.perf_counter(); edges = defaultdict(int); nodes = set()
        for k in range(W):
            x = t - pd.Timedelta(days=k)
            for p, w in pbd.get(x, {}).items(): edges[p] += w
            nodes |= nbd.get(x, set())
        if binary: edges = {p: 1 for p in edges}
        c, G = centralities(edges, nodes, alpha); tg.append(time.perf_counter() - t0)
        if keep_graphs: graphs[t] = G
        for e in ENT: rec.append((t, e, *c.get(e, (0, 0, 0, 0))))
    gp = pd.DataFrame(rec, columns=['date', 'entity', 'pr', 'str', 'btw', 'eig'])
    edges = defaultdict(int)
    for dd in pbd.values():
        for p, w in dd.items(): edges[p] += (1 if binary else w)
    cs, _ = centralities(edges, set(ENT), alpha)
    static = pd.DataFrame([(e, *cs.get(e, (0, 0, 0, 0))) for e in ENT], columns=['entity', 's_pr', 's_str', 's_btw', 's_eig'])
    agg = em.groupby(['date', 'entity']).agg(M=('id', 'nunique'), I=('score', 'mean'), C=('comms', 'sum'), S=('sent', 'mean'), L=('lm', 'mean')).reset_index()
    idx = pd.MultiIndex.from_product([DAYS, ENT], names=['date', 'entity'])
    pn = agg.set_index(['date', 'entity']).reindex(idx).fillna(0).reset_index()
    pn = pn.merge(gp, on=['date', 'entity']).merge(static, on='entity').sort_values(['entity', 'date']).reset_index(drop=True)
    g = pn.groupby('entity')
    pn['Mprev'] = g.M.shift(1).fillna(0)
    pn['G'] = np.tanh(np.clip((pn.M - pn.Mprev) / (pn.Mprev + 1), -10, 10))
    pn['logM'] = np.log1p(pn.M)
    pn['logM7'] = g.logM.transform(lambda s: s.rolling(7, min_periods=1).mean())
    pn['M7'] = g.M.transform(lambda s: s.rolling(7, min_periods=1).mean())
    pn['dpr'] = pn.pr - g.pr.shift(7).fillna(0)
    pn['M_next'] = g.M.shift(-1); pn['G_next'] = g.G.shift(-1)
    # message-passing (SGC-style) features: weighted neighbour averages of activity, 1 and 2 hops
    if keep_graphs or True:
        pass
    pn.attrs['graph_ms'] = (1000 * np.mean(tg), 1000 * np.max(tg), sum(tg))
    pn.attrs['graphs'] = graphs
    return pn

def add_sgc(pn, graphs):
    """Simplified graph convolution [Wu et al.]: S^k X with S the row-normalised weighted adjacency of the past-only graph."""
    cols = ['logM', 'G', 'logM7']
    key = pn.set_index(['date', 'entity'])
    out = []
    for t, G in graphs.items():
        nodes = list(G.nodes())
        if len(nodes) == 0: continue
        A = nx.to_numpy_array(G, nodelist=nodes, weight='weight')
        d = A.sum(1, keepdims=True); S = np.divide(A, d, out=np.zeros_like(A), where=d > 0)
        X = key.loc[[(t, v) for v in nodes], cols].values if all((t, v) in key.index for v in nodes) else None
        if X is None: continue
        X1 = S @ X; X2 = S @ X1
        for i, v in enumerate(nodes): out.append((t, v, *X1[i], *X2[i]))
    f = pd.DataFrame(out, columns=['date', 'entity'] + [f'n1_{c}' for c in cols] + [f'n2_{c}' for c in cols])
    pn = pn.merge(f, on=['date', 'entity'], how='left')
    for c in f.columns[2:]: pn[c] = pn[c].fillna(0)
    return pn

def add_temporal(pn, lags=(1, 3, 6)):
    pn = pn.sort_values(['entity', 'date']).copy(); g = pn.groupby('entity')
    new = []
    for k in lags:
        for c in ['logM', 'G', 'n1_logM', 'n1_G', 'n2_logM']:
            pn[f'{c}_l{k}'] = g[c].shift(k).fillna(0); new.append(f'{c}_l{k}')
    return pn, new

class BalancedMLP:
    def __init__(self, seed=0):
        from sklearn.neural_network import MLPClassifier
        self.m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=300,
                               early_stopping=True, n_iter_no_change=15, random_state=seed))
        self.seed = seed
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y).astype(int); rng = np.random.default_rng(self.seed)
        pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
        idx = np.concatenate([neg, rng.choice(pos, len(neg), replace=True)]) if len(pos) else np.arange(len(y))
        self.m.fit(X[idx], y[idx]); return self
    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, float))

def label(pn, mult=2.0, minm=5, kind='ratio'):
    if kind == 'ratio':
        y = ((pn.M_next >= minm) & (pn.M_next >= mult * pn.M7 + 1)).astype(float)
    else:  # top-q of next-day growth among entity-days with next-day mentions >= minm (threshold from all data, rank-based)
        z = pn.G_next.where(pn.M_next >= minm)
        y = (z >= z[pn.date < '2021-03-01'].quantile(1 - kind)).astype(float)  # threshold from pre-test data
    y[pn.M_next.isna()] = np.nan
    return y

def prep(pn):
    pn = pn.copy()
    for c in ['pr', 'str', 'btw', 'eig']: pn['l' + c] = np.log1p(pn[c] * (1 if c == 'pr' else 100))
    for c in ['s_pr', 's_str', 's_btw', 's_eig']: pn['l' + c] = np.log1p(pn[c] * (1 if c == 's_pr' else 100))
    pn['ldpr'] = np.sign(pn.dpr) * np.log1p(np.abs(pn.dpr))
    pn['surge_now'] = 0.0
    return pn

ACT = ['logM', 'logM7', 'G', 'E', 'S']
GR = ['lpr', 'lstr', 'lbtw', 'leig', 'ldpr']
ST = ['ls_pr', 'ls_str', 'ls_btw', 'ls_eig']
SGC = ['n1_logM', 'n1_G', 'n1_logM7', 'n2_logM', 'n2_G', 'n2_logM7']

import os
EMBARGO = int(os.environ.get('EMBARGO', '1'))
REFIT = os.environ.get('REFIT', '0') == '1'

def evaluate(pn, y, sets, B=1000, hgb_sets=None, seed=0, mlp_sets=None, block=1):
    d = pn.copy(); d['y'] = y; d = d[d.y.notna()].copy()
    d['y_now'] = d.groupby('entity').y.shift(1).fillna(0)
    months = pd.period_range('2021-03', '2021-08', freq='M')
    preds = {k: [] for k in list(sets) + list((hgb_sets or {})) + list((mlp_sets or {})) + ['Persistence rule']}
    fit = {}
    LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=3000))
    HG = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, class_weight='balanced', random_state=0)
    for m in months:
        # one-day embargo: the label of day t uses M_{t+1}, so the last training day is start-2 and every training label is observed before the test month
        tr = d[d.date < m.start_time - pd.Timedelta(days=EMBARGO)].copy(); te = d[(d.date >= m.start_time) & (d.date <= m.end_time)].copy()
        mxI, mxC = tr.I.max() + 1e-6, tr.C.max() + 1e-6
        for x in (tr, te): x['E'] = 0.5 * x.I / mxI + 0.5 * x.C / mxC
        u = np.sort(tr.date.unique()); cut = u[int(0.8 * len(u))]
        a, v = tr[tr.date < cut - pd.Timedelta(days=EMBARGO)], tr[tr.date >= cut]
        def run(name, cols, mk):
            t0 = time.perf_counter()
            mdl = mk().fit(a[cols], a.y); pv = mdl.predict_proba(v[cols])[:, 1]
            ths = np.unique(np.quantile(pv, np.linspace(0.5, 0.999, 120)))
            th = ths[int(np.argmax([f1_score(v.y, pv >= h, zero_division=0) for h in ths]))]
            # REFIT=False: the model that set the threshold is the model that is tested (no threshold/refit mismatch)
            p = (mk().fit(tr[cols], tr.y) if REFIT else mdl).predict_proba(te[cols])[:, 1]
            fit.setdefault(name, []).append(time.perf_counter() - t0)
            preds[name].append(pd.DataFrame({'date': te.date.values, 'y': te.y.values, 'p': p, 'yhat': (p >= th).astype(int)}))
        for k, cols in sets.items(): run(k, cols, LR)
        for k, cols in (hgb_sets or {}).items(): run(k, cols, HG)
        for k, cols in (mlp_sets or {}).items(): run(k, cols, lambda: BalancedMLP(0))
        preds['Persistence rule'].append(pd.DataFrame({'date': te.date.values, 'y': te.y.values, 'p': te.y_now.values, 'yhat': te.y_now.values.astype(int)}))
    P = {k: pd.concat(v, ignore_index=True) for k, v in preds.items()}
    global LAST_P; LAST_P = P
    days = P['Persistence rule'].date.unique(); rng = np.random.default_rng(seed)
    nd = len(days)
    if block <= 1:
        bidx = [rng.choice(nd, nd) for _ in range(B)]
    else:  # moving-block bootstrap over consecutive test days
        nb = int(np.ceil(nd / block))
        bidx = [np.concatenate([np.arange(s, s + block) for s in rng.integers(0, nd - block + 1, nb)])[:nd] for _ in range(B)]
    rows = {k: [np.where(df.date.values == x)[0] for x in days] for k, df in P.items()}
    def mets(df):
        yy, yh, pp = df.y.values, df.yhat.values, df.p.values
        return dict(P=precision_score(yy, yh, zero_division=0), R=recall_score(yy, yh, zero_division=0), F1=f1_score(yy, yh, zero_division=0),
                    PRAUC=average_precision_score(yy, pp), ROC=roc_auc_score(yy, pp))
    res, bs = {}, {}
    for k in P:
        res[k] = mets(P[k])
        bs[k] = pd.DataFrame([mets(P[k].iloc[np.concatenate([rows[k][i] for i in bi])]) for bi in bidx])
        for mtr in ['F1', 'PRAUC', 'ROC']:
            res[k][mtr + '_lo'], res[k][mtr + '_hi'] = np.percentile(bs[k][mtr], [2.5, 97.5])
        res[k]['fit_ms'] = 1000 * np.mean(fit.get(k, [0]))
    def paired(x, z):
        return {mtr: (res[x][mtr] - res[z][mtr], *np.percentile(bs[x][mtr] - bs[z][mtr], [2.5, 97.5])) for mtr in ['F1', 'PRAUC', 'ROC']}
    info = dict(test_rows=len(P['Persistence rule']), test_pos=int(P['Persistence rule'].y.sum()), test_days=len(days))
    return pd.DataFrame(res).T, paired, info
