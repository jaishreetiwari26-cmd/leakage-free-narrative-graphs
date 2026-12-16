import pandas as pd, numpy as np, re, time, json, sys
sys.path.insert(0, '/home/claude/src')
from extractor import extract, CASHTAG_ONLY as _CO
from collections import Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
T0 = time.time()
import os
d = pd.read_csv(os.environ.get('WSB_CSV', '/home/claude/data/full/reddit_wsb.csv'))
d['date'] = pd.to_datetime(d['timestamp']).dt.normalize()
d['text'] = (d['title'].fillna('') + ' ' + d['body'].fillna(''))
d = d.drop_duplicates('id')
n_posts = len(d)

cash = re.compile(r'\$([A-Za-z]{1,5})\b')
SELECT_END = '2021-03-01'  # dictionary and ticker set use only posts before the first test month
cc = Counter()
for t in d.loc[d['date'] < SELECT_END, 'text']:
    for m in cash.findall(t):
        cc[m.upper()] += 1
STOP = set('''A I AM AN AND ARE AS AT BE BY DD DO FOR GO HE IF IN IS IT ME MY NO OF OK ON OR SO TO UP US WE YOLO CEO CFO
USA USD EPS ETF IPO SEC FDA ATH IMO LOL OTM ITM ALL NEW ONE BIG CAN NOW OUT GET ANY HAS WSB EOD EOW PM AM
TLDR EDIT FOMO HODL HOLD BUY SELL MOON APE APES RH LMAO WTF FYI IRS GDP CPI FED DOW LOVE NEXT REAL VERY GOOD
TD UK EU CNBC FUD DFV PT DM PDT IV OP RIP SPAC TA TIL YTD UI API AI CEO NYSE NASDAQ OG GG BS CAD EV PS UP TV
RSI VIX DOGE LOW ET PLAY TELL WELL GOLD BANG ROPE RUN MA IQ AG HUGE MOST JUST LIKE WHEN WILL WITH THIS THAT WHAT FROM HAVE YOUR THEY THEM ELSE CASH FREE OPEN PUMP DUMP'''.split())
dictionary = {k for k, v in cc.items() if v >= 5 and k not in STOP and len(k) >= 2}
CASHTAG_ONLY = {'RIDE'}
bare = re.compile(r'\b([A-Z]{2,5})\b')
rows = []
VERSION = int(sys.argv[1]) if len(sys.argv) > 1 else 2
for pid, date, t, sc, cm in zip(d['id'], d['date'], d['text'], d['score'], d['comms_num']):
    ents = extract(t, dictionary, VERSION)
    for e in ents:
        rows.append((pid, date, e, sc, cm))
em = pd.DataFrame(rows, columns=['id', 'date', 'entity', 'score', 'comms'])
tot = em[em.date < SELECT_END].groupby('entity').size().sort_values(ascending=False)
ENT = tot[tot >= 20].index.tolist()   # analysis entities
em = em[em.entity.isin(ENT)]
T1 = time.time()
# sentiment per post (VADER), only posts with an entity
sia = SentimentIntensityAnalyzer()
import pysentiment2 as ps; lm = ps.LM()
pids = em['id'].unique()
txt = d.set_index('id').loc[pids, 'text'].str.slice(0, 2000)
sent = pd.Series([sia.polarity_scores(x)['compound'] for x in txt], index=pids)
em['sent'] = em['id'].map(sent)
lms = pd.Series([lm.get_score(lm.tokenize(x))['Polarity'] for x in txt], index=pids)
em['lm'] = em['id'].map(lms)
T2 = time.time()
em.to_pickle('/home/claude/work/em.pkl' if VERSION == 2 else '/home/claude/work/em_v1pre.pkl')
# post -> entity sets for graphs
info = dict(n_posts=int(n_posts), n_entity_posts=int(em.id.nunique()), n_entity_mentions=int(len(em)),
            dict_size=len(dictionary), n_entities=len(ENT), top=tot[tot>=20].to_dict(),
            first_date=str(d.date.min().date()), last_date=str(d.date.max().date()),
            t_extract=round(T1 - T0, 1), t_sent=round(T2 - T1, 1), t_lm=round(time.time() - T2, 1))
json.dump(info, open('/home/claude/work/s1_info.json' if VERSION == 2 else '/home/claude/work/s1_info_v1pre.json', 'w'), indent=1, default=int)
print(json.dumps(info, indent=1, default=int))
