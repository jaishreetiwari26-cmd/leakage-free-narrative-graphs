"""Robustness to cross-ticker (market-wide) and temporal dependence."""
import sys, json; sys.path.insert(0, '/home/claude/src')
import pandas as pd, numpy as np, statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
rng = np.random.default_rng(3)
pn = pd.read_pickle('/home/claude/work/panel_main.pkl'); pn = pn[pn.M_next.notna()].copy()
mn = lambda s: (s - s.min()) / (s.max() - s.min())
pn['GV_next'] = 0.7 * mn(pn.G_next) + 0.3 * mn(np.log1p(pn.M_next))
pn['E'] = 0.5 * pn.I / (pn.I.max() + 1e-6) + 0.5 * pn.C / (pn.C.max() + 1e-6)
act = pn[pn.M > 0].copy()
WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])
def vcl(X, u, g):
    XtX = np.linalg.pinv(X.T @ X); meat = np.zeros((X.shape[1],) * 2)
    for k in np.unique(g):
        s = X[g == k].T @ u[g == k]; meat += np.outer(s, s)
    G = len(np.unique(g)); n, p = X.shape
    return XtX @ meat @ XtX * G / (G - 1) * (n - 1) / (n - p)
def fit(d, dayfe=False, B=999):
    z = lambda s: (s - s.mean()) / (s.std() + 1e-12)
    cols = ['E', 'logM', 'G', 'lpr', 'GV_next']; d = d.copy()
    if dayfe: d[cols] = d[cols] - d.groupby('date')[cols].transform('mean')
    X = np.column_stack([np.ones(len(d)), z(d.E), z(d.logM), z(d.G), z(d.lpr)]); y = d.GV_next.values
    gt = pd.factorize(d.entity)[0]; gd = pd.factorize(d.date)[0]; gi = np.arange(len(d))
    b = np.linalg.lstsq(X, y, rcond=None)[0]; u = y - X @ b
    Vt = vcl(X, u, gt); Vd = vcl(X, u, gd); Vh = vcl(X, u, gi)
    V2 = Vt + Vd - Vh
    if V2[4, 4] <= 0: V2 = Vt  # eigen-fix fallback
    from scipy.stats import t as tdist
    G = min(len(np.unique(gt)), len(np.unique(gd)))
    p2 = float(2 * tdist.sf(abs(b[4] / np.sqrt(V2[4, 4])), G - 1))
    t0 = b[4] / np.sqrt(Vt[4, 4]); Xr = X[:, :4]; br = np.linalg.lstsq(Xr, y, rcond=None)[0]; fr = Xr @ br; ur = y - fr
    tb = np.empty(B)
    for i in range(B):
        w = rng.choice(WEBB, gt.max() + 1)[gt]; ys = fr + ur * w
        bb = np.linalg.lstsq(X, ys, rcond=None)[0]; tb[i] = bb[4] / np.sqrt(vcl(X, ys - X @ bb, gt)[4, 4])
    return float(b[4]), float(np.mean(np.abs(tb) >= abs(t0))), p2
rows = []; start = pd.Timestamp('2021-01-28')
while start + pd.Timedelta(days=29) <= pd.Timestamp('2021-08-15'):
    d = act[(act.date >= start) & (act.date < start + pd.Timedelta(days=30))]
    if len(d) >= 15 and d.entity.nunique() >= 5:
        b0, pw0, p20 = fit(d, False); b1, pw1, p21 = fit(d, True)
        rows.append(dict(start=str(start.date()), beta=b0, p_wcb=pw0, p_2way=p20, beta_dayFE=b1, p_wcb_dayFE=pw1, p_2way_dayFE=p21))
    start += pd.Timedelta(days=15)
r = pd.DataFrame(rows)
for c in ['p_wcb', 'p_2way', 'p_wcb_dayFE', 'p_2way_dayFE']: r['q_' + c] = multipletests(r[c], method='fdr_bh')[1]
r.to_csv('/home/claude/work/mr3_roll.csv', index=False)
summ = {c: int((r['q_' + c] < 0.05).sum()) for c in ['p_wcb', 'p_2way', 'p_wcb_dayFE', 'p_2way_dayFE']}
summ['beta_dayFE_range'] = [round(r.beta_dayFE.min(), 3), round(r.beta_dayFE.max(), 3)]; summ['n'] = len(r)
# residual correlation diagnostics (30-day pooled, main spec): within-ticker AR(1) and mean cross-ticker same-day correlation
d = act.copy(); X = np.column_stack([np.ones(len(d)), d.E, d.logM, d.G, d.lpr]); u = d.GV_next.values - X @ np.linalg.lstsq(X, d.GV_next.values, rcond=None)[0]
d['u'] = u; d = d.sort_values(['entity', 'date']); d['u_l'] = d.groupby('entity').u.shift(1)
summ['resid_ar1_within_ticker'] = round(float(d[['u', 'u_l']].dropna().corr().iloc[0, 1]), 3)
w = d.pivot_table(index='date', columns='entity', values='u'); cm = w.corr(min_periods=20).values
summ['resid_mean_cross_ticker_corr'] = round(float(np.nanmean(cm[np.triu_indices_from(cm, 1)])), 3)
print(r.round(4).to_string()); print(json.dumps(summ))
# market test with day fixed effects (absorbs market-wide shocks)
mk = pd.read_pickle('/home/claude/work/panel_main.pkl')
T = ['GME', 'AMC', 'BB', 'PLTR', 'AAPL', 'AMD', 'MSFT', 'NVDA']; px = []
for t in T:
    q = pd.read_csv(f'/home/claude/data/dv/data and code/{t}.csv', parse_dates=['Date']).sort_values('Date'); q['entity'] = t
    q['ret'] = np.log(q['Adj Close']).diff(); q['absret'] = q.ret.abs(); q['dlv'] = np.log(q.Volume).diff(); px.append(q[['Date', 'entity', 'ret', 'absret', 'dlv']])
df = pd.concat(px).rename(columns={'Date': 'date'}).merge(mk[['date', 'entity', 'lpr', 'logM']], on=['date', 'entity']).sort_values(['entity', 'date'])
g = df.groupby('entity')
for c in ['ret', 'absret', 'dlv']: df[c + '_f'] = g[c].shift(-1)
df['absret_l'] = g.absret.shift(1); df = df.dropna(); df = df[df.date >= '2021-02-01']
zz = lambda s: (s - s.mean()) / s.std()
mres = {}
for yv in ['absret_f', 'dlv_f']:
    base = ['lpr', 'logM', 'absret', 'absret_l', 'dlv']
    X = pd.concat([df[base].apply(zz), pd.get_dummies(df.entity, drop_first=True, dtype=float), pd.get_dummies(df.date.astype(str), drop_first=True, dtype=float)], axis=1)
    rr = sm.OLS(zz(df[yv]).values, sm.add_constant(X).values).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(df.entity)[0]})
    rr2 = sm.OLS(zz(df[yv]).values, sm.add_constant(X).values).fit(cov_type='hac-groupsum', cov_kwds={'time': pd.factorize(df.date)[0], 'maxlags': 5})
    mres[yv] = dict(beta=round(float(rr.params[1]), 3), p_DK=float(f'{rr2.pvalues[1]:.2g}'), n=int(len(df)))
print(json.dumps(mres)); summ['market_dayFE'] = mres; summ['market_tickers'] = sorted(df.entity.unique().tolist())
json.dump(summ, open('/home/claude/work/mr3.json', 'w'), indent=1)
