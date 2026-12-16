# Leakage-free evaluation of ticker co-mention centrality (r/WallStreetBets, 2021)

Code and data for *"Graph Centrality and Viral Financial Narratives on Social Media: A Review and Leakage-Free Empirical Evaluation"* by J. Tiwari, R. Karwayun and R. C. Tripathi.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | All scripts used in the paper: pipeline, robustness checks, figures, adapter for other datasets |
| `data/ticker_dictionary.csv` | The 125-symbol dictionary (cashtags used at least 5 times before 1 Mar 2021), the 50 analysis tickers (`selected_for_analysis = 1`), lower-case and cashtag-only flags, company-name aliases |
| `data/stoplist.csv` | Words and ambiguous symbols excluded from matching |
| `validation/` | Extraction validation samples with labels: 200-mention precision check, 150-post development and held-out recall samples (`gold_tickers` column), 100 mentions added by the lower-case/name rules |
| `results/` | Every number reported in the paper (CSV/JSON) |
| `figures/` | Fig. 1 (rolling-window coefficients) and Fig. 2 (temporal data split) |

## 1. Get the data

1. **Posts.** Download `reddit_wsb.csv` from the Kaggle dataset `gpreda/reddit-wallstreetsbets-posts` (53,187 rows; columns `title, score, id, url, comms_num, created, body, timestamp`).
2. **Prices** (exploratory market test only). Daily Yahoo Finance CSVs for GME, AMC, BB, PLTR, AAPL, AMD and NVDA from `github.com/danielverd/meme-stocks` (folder `data and code/`). This is the replication archive of Verdear, Johnson and Wuchty, *npj Complexity* 2025.
3. **Paths.** Set `export WSB_CSV=/path/to/reddit_wsb.csv`. Edit the price-folder path at the top of `run_market.py` and `run_mr3.py`. Each script writes its outputs to the work folder named at its top (default `/home/claude/work/`); change this to your own folder.

## 2. Processing steps

1. `s1_extract.py` merges title and body and removes duplicate post ids. It builds the cashtag dictionary from posts before 1 Mar 2021 and matches tickers by cashtags, upper-case dictionary symbols, lower-case unambiguous tickers and company names (`RIDE` only as `$RIDE`). It keeps the 50 tickers with at least 20 pre-test mentions and scores VADER and Loughran–McDonald sentiment. `python s1_extract.py 1` gives the rule-free (symbols-only) version used as a robustness check.
2. `run_main.py` builds a daily graph from posts in [t−13, t], computes the centralities, SGC and lag features, and runs the rolling-origin detection (Table II).
3. `run_sens.py` produces Table III, `run_roll.py` Fig. 1, `run_cross.py` the cross-section, and `run_market.py` the market test.
4. Revision analyses:
   - `run_extra.py`, `run_extra2.py`: single centralities, damping factors 0.5 and 0.95, 7-day blocks
   - `run_mr1.py`: rule-free extraction
   - `run_mr3.py`: day fixed effects, two-way clustering, residual diagnostics
   - `run_regime.py`: March–April vs May–August
   - `run_refit.py`: check that refits on all training days after choosing the threshold (threshold-free metrics)
   - `roll_multiplicity.py`: Benjamini–Yekutieli and non-overlapping-window counts for Fig. 1
   - `try_mlp.py`: second neural configuration (16 units, α = 0.1)
5. The main pipeline runs with one command: `bash code/run_all.sh`.

No observation after day t enters the features, ticker set, graph or decision threshold for a day-t prediction (see Table IV and Algorithm 1 in the paper).

**Fold protocol (`core.evaluate`).** For each test month, a one-day embargo drops the last day before the test month and before the validation block, because the label of day t uses day t+1. The model is fitted on the first 80% of training days, the F1-maximising threshold is chosen on the last 20% with that same model, and the same model and threshold score the test month. Set `EMBARGO=0` or `REFIT=1` (environment variables) to reproduce the earlier protocol.

## 3. Environment

- Python 3.13, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, NetworkX 3.7, statsmodels 0.15.0, vaderSentiment 3.3.2, pysentiment2 0.1.1, matplotlib 3.11
- Install: `pip install pandas numpy scipy scikit-learn networkx statsmodels vaderSentiment pysentiment2 matplotlib`
- Seeds: models 0; bootstraps 0 (detection), 1 (rolling), 2 (cross-section), 3–4 (robustness); validation samples 5, 7, 11, 23
- Runtime: about 30–40 minutes on a 2-core CPU for everything

## 4. Running on another dataset

`code/external_validation_adapter.py` converts another Reddit finance dataset (for example r/stocks 2021, Kaggle `leukipp/reddit-finance-data`) to this schema. Point `WSB_CSV` at the converted file and rerun `run_all.sh`; the pipeline is unchanged.

## Notes

- Validation labels were made once, by one annotator.
- The Reddit text is not redistributed here. Get it from Kaggle under its terms.

## License

Code: MIT (see `LICENSE`). Dictionary, labels and results: CC BY 4.0.

## Annotation protocol and second annotator

Precision samples are random symbol-matched mentions; recall samples are random posts (the two recall samples share no post). For recall, the annotator reads the same text the extractor sees and lists every analysis ticker named by cashtag, symbol, lower-case symbol or company name, once per post, excluding product names (e.g. "Apple Pay"). Recall is computed over these post–ticker pairs. All current labels come from one annotator. `validation/second_annotator_sheet_heldout.csv` contains the 150 held-out posts with an empty `second_annotator_tickers` column (space-separated symbols) for an independent second annotation.
