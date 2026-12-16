import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.lines import Line2D
r = pd.read_csv('/home/claude/work/roll_main.csv'); r = r[r.L == 30].copy(); r['start'] = pd.to_datetime(r.start)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 8,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
TXT2 = '#5a5a5a'
S = [('past', '#257de0', 'o', '-', 'Past-only'),
     ('static', '#f47230', 's', '--', 'Whole-period (leaky)'),
     ('past_FE', '#00b894', '^', ':', 'Past-only + ticker FE')]
fig, ax = plt.subplots(figsize=(3.45, 2.15), dpi=600)
ax.axhline(0, color='#9c9c9c', lw=0.7, zorder=1)
ax.grid(axis='y', color='#e6e6e6', lw=0.5, zorder=0)
for key, c, m, ls, lab in S:
    g = r[r.x == key]; sig = g.q_bh < 0.05
    ax.plot(g.start, g.beta, color=c, lw=1.4, ls=ls, zorder=2)
    ax.scatter(g.start[sig], g.beta[sig], color=c, marker=m, s=28, zorder=3, edgecolors='white', linewidths=0.6)
    ax.scatter(g.start[~sig], g.beta[~sig], facecolors='white', edgecolors=c, marker=m, s=22, linewidths=1.1, zorder=3)
ax.set_ylabel(r'PageRank coefficient $\beta_4$', color='#222222')
ax.set_xlabel('Start of 30-day window (2021)', color='#222222')
ax.xaxis.set_major_locator(md.MonthLocator()); ax.xaxis.set_major_formatter(md.DateFormatter('%b'))
ax.set_ylim(-0.04, 0.13); ax.set_yticks([-0.03, 0, 0.03, 0.06, 0.09, 0.12])
ax.tick_params(colors=TXT2, labelcolor='#222222', length=2.5)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
for sp in ('left', 'bottom'): ax.spines[sp].set_color('#9c9c9c')
h = [Line2D([0], [0], color=c, ls=ls, lw=1.4, marker=m, ms=4.5, mec='white', mew=0.5) for _, c, m, ls, _ in S]
fig.legend(h, [s[4] for s in S], loc='upper center', ncol=3, frameon=False, fontsize=7, handlelength=2.3,
           columnspacing=0.9, handletextpad=0.35, bbox_to_anchor=(0.55, 1.0), labelcolor='#222222')
k = [Line2D([0], [0], ls='none', marker='o', ms=4.2, color='#555555', mec='white'),
     Line2D([0], [0], ls='none', marker='o', ms=4.2, mfc='white', mec='#555555', mew=1.0)]
ax.legend(k, ['q < 0.05', 'not significant'], loc='upper right', ncol=2, frameon=False, fontsize=6.5,
          handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1, labelcolor='#5a5a5a')
fig.subplots_adjust(left=0.165, right=0.985, bottom=0.17, top=0.88)
fig.savefig('/home/claude/work/fig_roll6.png')
