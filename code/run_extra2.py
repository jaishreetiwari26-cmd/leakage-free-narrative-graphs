import sys, json; sys.path.insert(0, '/home/claude/src')
from core import *
A = ACT + ['L']
p = prep(build_panel(14, alpha=0.95)); yy = label(p)
R, paired, info = evaluate(p, yy, {'All activity': A, 'G': A + GR}, B=500)
print({m: [round(float(x), 3) for x in v] for m, v in paired('G', 'All activity').items()})
