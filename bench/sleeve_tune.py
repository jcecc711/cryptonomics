"""Best settings for the three DI sleeves (8h, 12h, 1d), simulated the way the bot trades.

Hour by hour (Coinbase BTC-USD 1h, 2017 -> now):
  - DI+ / DI- on the sleeve's closed candles; a cross up buys and a cross down sells at the next 1h open
  - stop: a 1h close below entry x (1 - stop) sells at the next open; then wait for a fresh cross up
  - bear filter: in the halving-cycle bear window (days 540-910 after a halving) no buys, and an open long sells
  - 0.03% a side (fee + slippage), as in the other studies
Settings: DI length x stop x bear filter, per timeframe.
Judged three ways:
  1. 2021 -> now (Joe: 2017-20 won't come again) and the last 12 months
  2. walk-forward: every year from 2021, each sleeve takes the setting that scored best on the 4 years before
     (smoothed with the neighbouring DI lengths so one lucky spike can't win), then trades the next, unseen year
  3. robustness: a setting only counts if its neighbours are close behind

Findings (Dec 2026), BTC stack vs holding, since 2021:
  current (8h DI38, 12h DI21, 1d DI38; stop 8%; bear filter on)  all 3: 3.70x, worst drop -24%
  walk-forward picks (re-chosen each year on the 4 before)        all 3: 3.57x, worst drop -29%
  -> re-tuning on past data would not have beaten the current settings.
  Best-in-hindsight alternatives (8h DI42, 1d DI21, 12h no stop) each win in one or two stretches and lose
  in others; 12h's "no stop" edge is one 2021-22 trade the stop cut before it recovered (other years: no change).
  Bear filter: on wins since 2021 (2022), off since 2023; the window ended Oct 2026, next ~Oct 2029.

    python bench/sleeve_tune.py
"""
import itertools
import math

import numpy as np
import pandas as pd

from data import resample
from indicators import adx
from short_hedge import hourly

COST = 0.0003
TFS = {"8h": "8h", "12h": "12h", "1d": "1D"}
LENGTHS = [14, 21, 28, 34, 38, 42, 50, 60]
STOPS = [0, 0.05, 0.08, 0.12, 0.15]
BEARS = [True, False]
CURRENT = {"8h": (38, 0.08, True), "12h": (21, 0.08, True), "1d": (38, 0.08, True)}
HALVINGS = [pd.Timestamp(d) for d in ("2016-07-09", "2020-05-11", "2024-04-20")]
START = "2017-01-01"


def bear_mask(idx):
    m = np.zeros(len(idx), bool)
    for h in HALVINGS:
        m |= (idx >= h + pd.Timedelta(days=540)) & (idx < h + pd.Timedelta(days=910))
    return m


def signals_on_hours(h1, rule, L):
    """DI+ > DI- known at each hour's open: a candle's reading applies from the hour after it closes."""
    df = resample(h1, rule)
    d = adx(df, L, 9)
    up = (d.di_plus > d.di_minus).astype(float)
    up.index = up.index + pd.tseries.frequencies.to_offset(rule)      # known when the candle closes
    return up.reindex(h1.index, method="ffill").fillna(0).astype(bool).to_numpy()


def sim(o, c, up, bear, stop, use_bear):
    """Equity at each hour's close. Decisions use what is known at the hour's open."""
    n = len(o)
    eq = [0.0] * n
    cash, units, held, entry, armed = 1.0, 0.0, False, 0.0, False
    trades = 0
    for i in range(n):
        u = up[i]
        if held:
            stopped = bool(stop) and i > 0 and c[i - 1] < entry * (1 - stop)
            if (not u) or (use_bear and bear[i]) or stopped:
                cash, units, held = units * o[i] * (1 - COST), 0.0, False
                if stopped and u:                  # the bot disarms after a stop: wait for a fresh cross up
                    armed = False
        elif not u:
            armed = True
        elif armed and not (use_bear and bear[i]):
            units, held, entry, trades = cash * (1 - COST) / o[i], True, o[i], trades + 1
            cash = 0.0
        eq[i] = units * c[i] if held else cash
    return np.array(eq), trades


def stats(eq, price, a=None, b=None):
    w, p = eq.loc[a:b], price.loc[a:b]
    w, p = w / w.iloc[0], p / p.iloc[0]
    return {"stack": w.iloc[-1] / p.iloc[-1], "drop": 100 * (w / w.cummax() - 1).min(), "total": 100 * (w.iloc[-1] - 1)}


def main():
    h1 = hourly().loc["2016-06-01":]
    o, c = h1.open.tolist(), h1.close.tolist()
    bear = bear_mask(h1.index).tolist()
    price = h1.close.resample("1D").last()
    curves, trades = {}, {}
    for tf, rule in TFS.items():
        for L in LENGTHS:
            up = signals_on_hours(h1, rule, L).tolist()
            for stop, ub in itertools.product(STOPS, BEARS):
                eq, nt = sim(o, c, up, bear, stop, ub)
                curves[(tf, L, stop, ub)] = pd.Series(eq, h1.index).resample("1D").last()
                trades[(tf, L, stop, ub)] = nt
        print("simulated", tf, flush=True)

    def table(a, b):
        return {k: stats(v, price, a, b) for k, v in curves.items()}

    def smooth(scores, tf, L, stop, ub):         # average with the neighbouring DI lengths
        i = LENGTHS.index(L)
        nb = [LENGTHS[j] for j in (i - 1, i, i + 1) if 0 <= j < len(LENGTHS)]
        return np.mean([math.log(scores[(tf, x, stop, ub)]["stack"]) for x in nb])

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    # 1. recent windows
    for a, b, label in (("2021-01-01", None, "2021 -> now"), ("2023-01-01", None, "2023 -> now"),
                        ("2025-12-14", None, "last 12 months")):
        s = table(a, b)
        print(f"\n=== {label}: top 6 per sleeve, and the current setting ===")
        for tf in TFS:
            keys = sorted([k for k in s if k[0] == tf], key=lambda k: -smooth(s, *k))
            rows = [dict(DI=k[1], stop=f"{k[2]:.0%}" if k[2] else "none", bear="on" if k[3] else "off",
                         stack=round(s[k]["stack"], 2), drop=round(s[k]["drop"], 1),
                         smoothed=round(math.exp(smooth(s, *k)), 2), rank=keys.index(k) + 1) for k in keys[:6]]
            cur = (tf, *CURRENT[tf])
            if cur not in keys[:6]:
                rows.append(dict(DI=cur[1], stop="8%", bear="on", stack=round(s[cur]["stack"], 2),
                                 drop=round(s[cur]["drop"], 1), smoothed=round(math.exp(smooth(s, *cur)), 2),
                                 rank=keys.index(cur) + 1))
            print(f"-- {tf} (current: DI {CURRENT[tf][0]}, stop 8%, bear on)")
            print(pd.DataFrame(rows).to_string(index=False))
    # 2. walk-forward
    print("\n=== walk-forward: settings picked on the 4 years before each year ===")
    years = list(range(2021, 2027))
    picked_eq, current_eq = {tf: [] for tf in TFS}, {tf: [] for tf in TFS}
    for y in years:
        a, b = f"{y}-01-01", f"{y}-12-31"
        train = table(f"{y - 4}-01-01", f"{y - 1}-12-31")
        line = [str(y)]
        for tf in TFS:
            best = max([k for k in train if k[0] == tf], key=lambda k: smooth(train, *k))
            line.append(f"{tf}: DI {best[1]} stop {best[2]:.0%} bear {'on' if best[3] else 'off'}")
            picked_eq[tf].append(curves[best].loc[a:b] / curves[best].loc[a:b].iloc[0])
            cur = (tf, *CURRENT[tf])
            current_eq[tf].append(curves[cur].loc[a:b] / curves[cur].loc[a:b].iloc[0])
        print(" | ".join(line))

    def chain(parts):
        out, lvl = [], 1.0
        for p in parts:
            out.append(p * lvl)
            lvl = float(out[-1].iloc[-1])
        return pd.concat(out)

    rows = []
    for name, src in (("walk-forward picks", picked_eq), ("current settings", current_eq)):
        for tf in TFS:
            s = stats(chain(src[tf]), price, "2021-01-01")
            rows.append(dict(plan=name, sleeve=tf, stack=round(s["stack"], 2), drop=round(s["drop"], 1)))
        blend = sum(chain(src[tf]) for tf in TFS) / len(TFS)
        s = stats(blend, price, "2021-01-01")
        rows.append(dict(plan=name, sleeve="all 3", stack=round(s["stack"], 2), drop=round(s["drop"], 1)))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
