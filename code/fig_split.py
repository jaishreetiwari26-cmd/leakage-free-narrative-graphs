import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md, pandas as pd, numpy as np
from matplotlib.patches import Patch
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'font.size': 7.5, 'axes.linewidth': 0.6, 'mathtext.fontset': 'stix'})
D = pd.Timestamp; start, end = D('2021-01-28'), D('2021-08-16')
C_SEL, C_TR, C_VAL, C_TE = '#9c9c9c', '#257de0', '#84b9f3', '#f47230'
fig, ax = plt.subplots(figsize=(3.45, 2.05), dpi=600)
y = 7.2
ax.barh(y, D('2021-03-01') - start, left=start, height=0.6, color=C_SEL, edgecolor='white', lw=0.6)
ax.text(D('2021-03-04'), y, 'Ticker set and symbol dictionary fixed (posts before 1 Mar)', va='center', fontsize=6.6, color='#222222')
months = pd.period_range('2021-03', '2021-08', freq='M')
for i, m in enumerate(months):
    yy = 5.9 - i * 0.82; ms, me = m.start_time, min(m.end_time.normalize() + pd.Timedelta(days=1), end)
    tr_days = pd.date_range(start, ms - pd.Timedelta(days=1)); cut = tr_days[int(0.8 * len(tr_days))]
    g = pd.Timedelta(days=1)  # one-day embargo before validation and before test
    ax.barh(yy, cut - g - start, left=start, height=0.55, color=C_TR, edgecolor='none')
    ax.barh(yy, ms - g - cut, left=cut, height=0.55, color=C_VAL, edgecolor='none')
    ax.barh(yy, me - ms, left=ms, height=0.55, color=C_TE, edgecolor='none')
    ax.text(start - pd.Timedelta(days=2), yy, f'Fold {i + 1}', ha='right', va='center', fontsize=6.6, color='#222222')
t = D('2021-03-15'); yb = 0.95
ax.barh(yb, pd.Timedelta(days=14), left=t - pd.Timedelta(days=13), height=0.42, color='white', edgecolor='#222222', lw=0.7, hatch='////')
ax.plot([t + pd.Timedelta(days=1)] * 2, [yb - 0.3, yb + 0.3], color='#222222', lw=0.9)
ax.text(t + pd.Timedelta(days=3), yb, r'Graph $G_t$: posts in $[t-13,\,t]$ only; label: day $t+1$', ha='left', va='center', fontsize=6.6, color='#222222')
ax.set_ylim(0.4, 7.7); ax.set_yticks([]); ax.set_xlim(start - pd.Timedelta(days=1), end + pd.Timedelta(days=1))
ax.xaxis.set_major_locator(md.MonthLocator()); ax.xaxis.set_major_formatter(md.DateFormatter('%b'))
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#9c9c9c'); ax.tick_params(axis='x', length=2.5, colors='#5a5a5a', labelcolor='#222222')
h = [Patch(color=C_TR, label='Fit (first 80%)'), Patch(color=C_VAL, label='Threshold (last 20%)'), Patch(color=C_TE, label='Test (used once)')]
fig.legend(handles=h, loc='upper center', ncol=3, frameon=False, fontsize=6.8, handlelength=1.2, columnspacing=0.8, bbox_to_anchor=(0.56, 1.0))
fig.subplots_adjust(left=0.13, right=0.99, bottom=0.11, top=0.9)
fig.savefig('/home/claude/work/fig_split.png')
