# Multiplicity checks for the 12 overlapping 30-day windows (Section IV-D)
import pandas as pd, json
from statsmodels.stats.multitest import multipletests as mt
d = pd.read_csv('results/roll_main.csv'); d = d[(d.L == 30) & (d.x == 'past')].reset_index(drop=True)
out = {'BH': int((d.q_bh < 0.05).sum()), 'BY': int((mt(d.p_wcb, method='fdr_by')[1] < 0.05).sum()), 'n': len(d)}
for k in (0, 1):
    s = d.iloc[k::2]; out[f'nonoverlap_set{k + 1}'] = {'starts': list(s.start), 'significant_BH': int((mt(s.p_wcb, method='fdr_bh')[1] < 0.05).sum()), 'n': len(s)}
print(out); json.dump(out, open('results/roll_multiplicity.json', 'w'), indent=1)
