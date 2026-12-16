import pandas as pd, re, sys, json
sys.path.insert(0, '/home/claude/src')
from extractor import extract
from collections import Counter
ENT = set(json.load(open('/home/claude/work/s1_info.json'))['top'].keys())
# rebuild the same dictionary as s1 (cashtag >= 5, minus stoplist); restricting to the 63 analysis tickers is what matters here
gold = {1:'GME AMC',3:'NOK',12:'GME',14:'OCGN',15:'GME',16:'PLTR',17:'GME',18:'GME',19:'GME',20:'GME',21:'CRSR',22:'AMC GME KOSS',23:'GME',
25:'SNDL',26:'GME AMC',29:'GE',30:'CRSR',31:'GME',34:'GME AMC',36:'GME AMC NOK BB',37:'AMC',38:'RKT',41:'GME',43:'ARKK',46:'BB NOK GME AMC',
47:'SPY',52:'GME',53:'AMC GME',54:'TSLA',56:'TLRY APHA',58:'AMC GME',61:'AMC GME',62:'GME AMC',64:'NOK',68:'GME',69:'GME',70:'TSLA',72:'GME',
73:'GME',74:'GME',77:'AMD',79:'RKT',81:'APHA',82:'AMD',89:'GME',97:'GME',99:'GME',101:'MVIS',103:'AMC GME',104:'BB',106:'WISH',108:'GME',
110:'GME',111:'GME BB NOK AMC',115:'PLTR',119:'GME AMC KOSS',122:'AMC SPCE GME WISH CLOV BABA PLTR AAPL',125:'AMC',126:'AMC',130:'AMC',
136:'NOK',138:'TSLA',144:'AMC',146:'GME',147:'WISH',150:'AMC GME'}
s = pd.read_csv('/home/claude/work/recall_sample.csv')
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
json.dump(res, open('/home/claude/work/recall_check.json', 'w'), indent=1)
