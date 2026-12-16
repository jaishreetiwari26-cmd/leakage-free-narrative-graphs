"""Ticker extraction. Consumer-brand aliases (Amazon, Apple, Disney, Facebook, Microsoft, Netflix, Tesla) are excluded because they mostly name products or websites.
 v1 = cashtags + upper-case dictionary match; v2 adds company-name aliases and lower-case unambiguous tickers."""
import re
ALIASES = {
    'GME': ['gamestop', 'game stop'], 'AMC': ['amc entertainment'], 'BB': ['blackberry'], 'NOK': ['nokia'],
    'PLTR': ['palantir'], 'SNDL': ['sundial'], 'TLRY': ['tilray'], 'APHA': ['aphria'], 'OCGN': ['ocugen'],
    'CRSR': ['corsair'], 'SPCE': ['virgin galactic'], 'RKT': ['rocket companies'], 'CLOV': ['clover health'], 'WISH': ['contextlogic'],
    'MVIS': ['microvision'], 'NAKD': ['naked brand'], 'NVDA': ['nvidia'], 'BABA': ['alibaba'],
    'BBBY': ['bed bath'], 'WKHS': ['workhorse'], 'DKNG': ['draftkings'], 'FUBO': ['fubotv'], 'NKLA': ['nikola'], 'MRNA': ['moderna'],
    'RBLX': ['roblox'], 'PLUG': ['plug power'], 'CLNE': ['clean energy fuels'], 'AAL': ['american airlines'],
    'CLF': ['cleveland-cliffs', 'cleveland cliffs'], 'SENS': ['senseonics'], 'RIOT': ['riot blockchain'], 'TSM': ['taiwan semi'],
    'BA': ['boeing'], 'COIN': ['coinbase'], 'GOEV': ['canoo'],
}
LOWER_OK = set('''GME AMC PLTR TSLA NOK SNDL NAKD TLRY SPCE UWMC CLOV CRSR CLNE BBBY NVDA MSFT AMZN BABA WKHS MVIS AAPL AMD KOSS
OCGN APHA NKLA FUBO GOEV EXPR PRPL RBLX MRNA NFLX DKNG SOFI ARKK QQQ SLV VIAC NIO TSM JPM AAL CLF CCL'''.split())
CASHTAG_ONLY = {'RIDE'}
cash = re.compile(r'\$([A-Za-z]{1,5})\b')
bare = re.compile(r'\b([A-Z]{2,5})\b')
lower = re.compile(r'\b([a-z]{3,5})\b')
alias_re = {t: re.compile(r'\b(' + '|'.join(re.escape(a) for a in al) + r')\b', re.I) for t, al in ALIASES.items()}

def extract(text, dictionary, version=2):
    ents = {m.upper() for m in cash.findall(text)} | {m for m in bare.findall(text) if m in dictionary and m not in CASHTAG_ONLY}
    if version >= 2:
        ents |= {m.upper() for m in lower.findall(text) if m.upper() in LOWER_OK}
        ents |= {t for t, r in alias_re.items() if r.search(text)}
    return {e for e in ents if e in dictionary}
