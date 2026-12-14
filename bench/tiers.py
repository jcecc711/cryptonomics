"""Tiered sleeve shares: weight the timeframes by rank of past results, tested walk-forward.

Each year from 2020 the four DI sleeves (12h on DI 21, others 38) are ranked on the 4 years before and given
equal / 40-30-20-10 / 50-25-15-10 / proportional / top-only shares for that year.
Findings (Dec 2026), BTC stack and worst drop:
  equal 2.47x -42% (2020-now), 1.23x -28% (2023-now) | 50/25/15/10 2.57x -45%, 1.21x -29% | top only 2.63x -51%, 1.13x -33%
  Tiers add a little before 2023 and nothing since; the ranking keeps changing (12h first 2020-22, 8h 2023-25,
  12h last going into 2026).

    python bench/tiers.py
"""
import numpy as np, pandas as pd
from data import resample
from indicators import adx
from short_hedge import hourly
from structure import simulate, stats
from trendline import TFS
h1 = hourly(); daily = resample(h1, "1D").close
E = pd.DataFrame(columns=["entry", "exit", "ret"])
cur = {}
for tf, r in TFS.items():
    df = resample(h1, r).loc["2016-01-01":].iloc[:-1]
    d = adx(df, 21 if tf == "12h" else 38, 9); up = (d.di_plus > d.di_minus).to_numpy()
    eq, _ = simulate(df, up, ~up); cur[tf] = eq.resample("1D").last().ffill()
C = pd.DataFrame(cur).dropna()
def score(a, b):   # BTC stack of each timeframe over a window
    w = C.loc[a:b]; p = daily.loc[w.index]
    return (w.iloc[-1] / w.iloc[0]) / (p.iloc[-1] / p.iloc[0])
def weights(sc, how):
    order = sc.sort_values(ascending=False).index
    if how == "equal": return pd.Series(0.25, index=C.columns)
    if how == "tier 40/30/20/10": return pd.Series([.4, .3, .2, .1], index=order)
    if how == "tier 50/25/15/10": return pd.Series([.5, .25, .15, .1], index=order)
    if how == "proportional": s = sc.clip(lower=0); return s / s.sum()
    if how == "top only": return pd.Series([1, 0, 0, 0], index=order)
HOWS = ["equal", "tier 40/30/20/10", "tier 50/25/15/10", "proportional", "top only"]
# walk-forward: each year, rank on the 4 years before, then hold that year (sleeves rebalanced once a year)
periods = [(f"{y}-01-01", f"{y}-12-31") for y in range(2020, 2026)] + [("2026-01-01", None)]
curves = {h: [] for h in HOWS}; picks = []
for a, b in periods:
    train = score(str(pd.Timestamp(a) - pd.DateOffset(years=4))[:10], str(pd.Timestamp(a) - pd.Timedelta(days=1))[:10])
    picks.append((a[:4], " > ".join(train.sort_values(ascending=False).index)))
    w = C.loc[a:b]
    for h in HOWS:
        wt = weights(train, h)
        part = sum(wt[tf] * w[tf] / w[tf].iloc[0] for tf in C.columns)
        curves[h].append(part)
rows = []
for h in HOWS:
    parts, level = [], 1.0
    for p in curves[h]:
        parts.append(p * level); level = float(parts[-1].iloc[-1])
    eq = pd.concat(parts); eq = eq[~eq.index.duplicated()]
    out = {"weighting": h}
    for a, b, lab in (("2020-01-01", None, "2020-now"), ("2020-01-01", "2022-12-31", "2020-22"), ("2023-01-01", None, "2023-now"), ("2025-12-14", None, "last 12m")):
        s = stats(eq, E, daily, a, b); out[lab] = f"{s['BTC stack']:.2f}x {s['worst drop %']:.0f}%"
    rows.append(out)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False)); print()
for y, p in picks: print(y, "ranked on the 4 years before:", p)
print("\nfull-period stacks (hindsight):", score("2017-01-01", "2025-10-26").round(2).to_dict())
