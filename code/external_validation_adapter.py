"""Convert another Reddit finance dataset (e.g. r/stocks 2021, Kaggle 'leukipp/reddit-finance-data')
into the schema used by this pipeline, then rerun the same past-only pipeline unchanged.

Usage (e.g. in Colab):
    python external_validation_adapter.py submissions_stocks.csv reddit_stocks_as_wsb.csv
    export WSB_CSV=reddit_stocks_as_wsb.csv
    bash run_all.sh      # same dates, same rules, same models
Input columns needed: title, selftext (or body), score, num_comments, created (unix seconds or ISO date), id
"""
import sys, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
body = d['selftext'] if 'selftext' in d else d.get('body', '')
ts = pd.to_datetime(d['created'], unit='s', errors='coerce') if pd.api.types.is_numeric_dtype(d['created']) else pd.to_datetime(d['created'], errors='coerce')
out = pd.DataFrame({'title': d['title'], 'score': d['score'], 'id': d['id'], 'url': '', 'comms_num': d['num_comments'],
                    'created': d['created'], 'body': body, 'timestamp': ts.dt.strftime('%Y-%m-%d %H:%M:%S')})
out = out[(ts >= '2021-01-28') & (ts <= '2021-08-16')]
out.to_csv(dst, index=False); print(len(out), 'posts written to', dst)
