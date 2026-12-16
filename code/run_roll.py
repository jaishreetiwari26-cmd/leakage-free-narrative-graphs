import pandas as pd, numpy as np, json
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
pn = pd.read_pickle('/home/claude/work/panel_main.pkl')
pn = pn[pn.M_next.notna()].copy()
mn = lambda s: (s - s.min()) / (s.max() - s.min())
pn['GV_next'] = 0.7 * mn(pn.G_next) + 0.3 * mn(np.log1p(pn.M_next))
pn['E'] = 0.5 * pn.I / (pn.I.max() + 1e-6) + 0.5 * pn.C / (pn.C.max() + 1e-6)
pn['lspr'] = pn['ls_pr']
act = pn[pn.M > 0].copy()
rng = np.random.default_rng(1)
WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])

def crt(X, y, cl, j):
    XtX_inv = np.linalg.pinv(X.T @ X); b = XtX_inv @ X.T @ y; u = y - X @ b
    G = np.unique(cl); meat = np.zeros((X.shape[1],) * 2)
    for gg in G:
        s = X[cl == gg].T @ u[cl == gg]; meat += np.outer(s, s)
    n, k, nG = len(y), X.shape[1], len(G)
    V = XtX_inv @ meat @ XtX_inv * (nG / (nG - 1)) * ((n - 1) / (n - k))
    return b[j], b[j] / np.sqrt(V[j, j])

def wcr(d, xcol, B=999, fe=False):
    z = lambda s: (s - s.mean()) / (s.std() + 1e-12)
    if fe:
        d = d.copy(); cols = ['E', 'logM', 'G', xcol, 'GV_next']
        d[cols] = d[cols] - d.groupby('entity')[cols].transform('mean')
    X = np.column_stack([np.ones(len(d)), z(d.E).values, z(d.logM).values, z(d.G).values, z(d[xcol]).values]); y = d.GV_next.values
    cl = d.entity.values; groups, inv = np.unique(cl, return_inverse=True)
    beta, t = crt(X, y, cl, 4)
    Xr = X[:, :4]; br = np.linalg.lstsq(Xr, y, rcond=None)[0]; fr = Xr @ br; ur = y - fr
    tb = np.empty(B)
    for b in range(B):
        w = rng.choice(WEBB, len(groups))[inv]
        tb[b] = crt(X, fr + ur * w, cl, 4)[1]
    p_wcb = float(np.mean(np.abs(tb) >= abs(t)))
    p_cr = float(sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': inv}).pvalues[4])
    return beta, p_cr, p_wcb, len(groups), len(d)

out = {}
for L in (20, 30, 45):
    rows = []
    start = pd.Timestamp('2021-01-28')
    while start + pd.Timedelta(days=L - 1) <= pd.Timestamp('2021-08-15'):
        d = act[(act.date >= start) & (act.date < start + pd.Timedelta(days=L))]
        if len(d) >= 15 and d.entity.nunique() >= 5:
            for xc, lab, fe in (('lpr', 'past', False), ('lspr', 'static', False), ('lpr', 'past_FE', True)):
                if fe and L != 30: continue
                b, pc, pw, nG, n = wcr(d, xc, fe=fe)
                rows.append(dict(L=L, start=str(start.date()), x=lab, beta=b, p_cr=pc, p_wcb=pw, clusters=nG, n=n))
        start += pd.Timedelta(days=15)
    r = pd.DataFrame(rows)
    for lab in r.x.unique():
        m = r.x == lab
        r.loc[m, 'q_bh'] = multipletests(r.loc[m, 'p_wcb'], method='fdr_bh')[1]
    out[L] = r
R = pd.concat(out.values())
R.to_csv('/home/claude/work/roll_main.csv', index=False)
pd.set_option('display.width', 200)
print(R.round(4).to_string())
