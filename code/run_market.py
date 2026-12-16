import pandas as pd, numpy as np, json, statsmodels.api as sm
pn = pd.read_pickle('/home/claude/work/panel_main.pkl')
T = ['GME', 'AMC', 'BB', 'PLTR', 'AAPL', 'AMD', 'MSFT', 'NVDA']
px = []
for t in T:
    d = pd.read_csv(f'/home/claude/data/dv/data and code/{t}.csv', parse_dates=['Date']).sort_values('Date')
    d['entity'] = t; d['ret'] = np.log(d['Adj Close']).diff(); d['absret'] = d.ret.abs(); d['dlv'] = np.log(d.Volume).diff()
    px.append(d[['Date', 'entity', 'ret', 'absret', 'dlv']])
px = pd.concat(px).rename(columns={'Date': 'date'})
df = px.merge(pn[['date', 'entity', 'lpr', 'logM']], on=['date', 'entity'], how='inner').sort_values(['entity', 'date'])
g = df.groupby('entity')
for c in ['ret', 'absret', 'dlv', 'lpr']: df[c + '_f'] = g[c].shift(-1)
df['absret_l'] = g.absret.shift(1)
df = df.dropna()
df = df[df.date >= '2021-02-01']
z = lambda s: (s - s.mean()) / s.std()
def fit(d, yv, xs, key):
    X = pd.concat([d[xs].apply(z), pd.get_dummies(d.entity, drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X); tidx = pd.factorize(d.date)[0]
    r = sm.OLS(z(d[yv]).values, X.values).fit(cov_type='hac-groupsum', cov_kwds={'time': tidx, 'maxlags': 5})
    j = list(X.columns).index(key)
    return round(float(r.params[j]), 3), float(f'{r.pvalues[j]:.2g}'), int(len(d))
out = {}
for sub, ents in (('all8', T), ('meme4', T[:4]), ('tech4', T[4:])):
    d = df[df.entity.isin(ents)]
    base = ['lpr', 'logM', 'absret', 'absret_l', 'dlv']
    out[sub] = {
        'PR -> |r|(t+1)': fit(d, 'absret_f', base, 'lpr'),
        'PR -> dlogVol(t+1)': fit(d, 'dlv_f', base, 'lpr'),
        'PR -> r(t+1)': fit(d, 'ret_f', base + ['ret'], 'lpr'),
        '|r| -> PR(t+1)': fit(d, 'lpr_f', ['absret', 'lpr', 'logM', 'dlv'], 'absret'),
        'dlogVol -> PR(t+1)': fit(d, 'lpr_f', ['dlv', 'lpr', 'logM', 'absret'], 'dlv'),
    }
out['days'] = int(df.date.nunique()); out['range'] = [str(df.date.min().date()), str(df.date.max().date())]
print(json.dumps(out, indent=1)); json.dump(out, open('/home/claude/work/market.json', 'w'), indent=1)
