import pandas as pd, re, sys, json
sys.path.insert(0, '/home/claude/src')
from extractor import extract
from collections import Counter
ENT = set(json.load(open('/home/claude/work/s1_info.json'))['top'].keys())
# rebuild the same dictionary as s1 (cashtag >= 5, minus stoplist); restricting to the 63 analysis tickers is what matters here
gold = {3:'RKT',4:'GME',7:'AMC',9:'NAKD',11:'AMC',14:'GME',18:'AAL',19:'NOK',22:'GME',23:'GME',30:'MVIS APHA',33:'AMC GME',35:'GME',36:'GME',
38:'GME',41:'BB',43:'TSLA',49:'UWMC',50:'GME',51:'GME',59:'PLUG',60:'GME',63:'BB',68:'RKT',70:'GME',75:'AAL',79:'CLNE WISH',81:'MVIS',83:'UWMC GME',
85:'GME',86:'GME',87:'NOK AMC GME',88:'AMC',91:'GME BB',94:'GME',95:'GME',97:'GME',98:'GME AMC',106:'AMC',107:'DKNG',108:'AMC',112:'NOK AMC BB',
113:'AMC',114:'GME',120:'PLTR',121:'GME',123:'AMC',124:'PLTR',128:'GME',135:'DIS',137:'GME',140:'GME',141:'GME',146:'GME',149:'GME'}
s = pd.read_csv('/home/claude/work/recall_sample2.csv')
res = {}
for v in (1, 2):
    tp = fp = fn = 0; errs = []
    for i, t in enumerate(s.snip, 1):
        g = set(gold.get(i, '').split()) & ENT
        p = extract(t, ENT, v)
        tp += len(g & p); fp += len(p - g); fn += len(g - p)
        if p != g: errs.append((i, sorted(g - p), sorted(p - g)))
    res[v] = dict(tp=tp, fp=fp, fn=fn, recall=round(tp / (tp + fn), 3), precision=round(tp / (tp + fp), 3), errs=errs)
    print(v, {k: res[v][k] for k in ['tp', 'fp', 'fn', 'recall', 'precision']}); print(errs)
json.dump(res, open('/home/claude/work/recall_check2.json', 'w'), indent=1)
