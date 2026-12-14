"""Reverse-engineer rules from Joe's three dots on BTC (Dec 2026 chart):
   BUY ~2026-08-18 (~$64.5k, before the jump), SELL ~2026-10-05 (~$86.5k top), BUY ~2026-12-05 ($42.2k crash low).
Search: rule families x settings that make those trades and few others between Jul 15 and now, then
check every close match on 2017 -> 2025 (the real test: does it make money, or only fit three dots?).

Findings (Dec 2026): 455 rules on 4h-1d. Best fit: 6h price vs EMA21, 4% band -> B 08-19, S 10-08, B 12-09
(within 1-4 days of every dot, no other trades). On 2017 -> Oct 2025 it ends with 0.58x the BTC of holding,
worst drop -52% (the 3 DI sleeves: 3.48x, -45%). Fitting three dots picks a lucky rule, not a good one.

    python bench/dots.py
"""
import itertools

import numpy as np
import pandas as pd

from data import resample
from indicators import adx, ema
from short_hedge import hourly
from structure import simulate

TARGETS = [("BUY", pd.Timestamp("2026-08-18")), ("SELL", pd.Timestamp("2026-10-05")), ("BUY", pd.Timestamp("2026-12-05"))]
WIN = "2026-07-15"
TFS = {"4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h", "1d": "1D"}


def sma(s, n):
    return s.rolling(n).mean()


def states(df):
    """Every candidate rule's long/flat state on closed candles: {name: bool array}."""
    out = {}
    c = df.close
    for L, G in itertools.product((14, 21, 28, 38, 50, 75, 100), (0, 3, 6, 10)):
        d = adx(df, L, 9)
        sp = (d.di_plus - d.di_minus).to_numpy()
        st, on = np.zeros(len(df), bool), False
        for i in range(len(df)):                      # buffer zone: in above +G, out below -G
            if not on and sp[i] > G:
                on = True
            elif on and sp[i] < -G:
                on = False
            st[i] = on
        out[f"DI {L} gap {G}"] = st
    lines = {**{f"EMA{n}": ema(c, n) for n in (8, 13, 21, 34, 55)}, **{f"MA{n}": sma(c, n) for n in (20, 55, 100, 200)}}
    for (a, fa), (b, fb) in itertools.combinations(lines.items(), 2):
        out[f"{a} x {b}"] = (fa > fb).to_numpy() if fa.iloc[-1:].index[0] is not None else None
    for a, fa in lines.items():
        for band in (0, 0.02, 0.04):
            st, on = np.zeros(len(df), bool), False
            r = (c / fa - 1).to_numpy()
            for i in range(len(df)):
                if not on and r[i] > band:
                    on = True
                elif on and r[i] < -band:
                    on = False
                st[i] = on
            out[f"price vs {a} band {int(band * 100)}%"] = st
    return out


def actions(df, st):
    """Trade dates (next open after the closed candle) inside the window."""
    ch = np.flatnonzero(st[1:] != st[:-1]) + 1
    acts = [("BUY" if st[i] else "SELL", df.index[i + 1] if i + 1 < len(df) else df.index[i]) for i in ch]
    return [(a, t) for a, t in acts if t >= pd.Timestamp(WIN)]


def score(acts):
    """Days off each target (nearest action of that kind; 60 if none) + 5 per extra trade."""
    used, err = set(), 0.0
    for kind, t in TARGETS:
        best = min(((abs((x - t).total_seconds()) / 86400, j) for j, (k, x) in enumerate(acts) if k == kind and j not in used),
                   default=(60, None))
        err += min(best[0], 60)
        if best[1] is not None:
            used.add(best[1])
    return err + 5 * (len(acts) - len(used)), len(acts)


def main():
    h1 = hourly()
    rows, keep = [], {}
    for tf, r in TFS.items():
        df = resample(h1, r).loc["2016-01-01":].iloc[:-1]
        for name, st in states(df).items():
            if st is None:
                continue
            acts = actions(df, st)
            s, n = score(acts)
            rows.append(dict(tf=tf, rule=name, score=round(s, 1), trades=n,
                             acts=" ".join(f"{a[0][0]}{a[1]:%m-%d}" for a in acts)))
            keep[(tf, name)] = (df, st)
    t = pd.DataFrame(rows).sort_values("score")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print("rules tried:", len(t))
    print(t.head(25).to_string(index=False))
    # the real test: the top matches on 2017 -> Oct 2025 and since 2021, against holding and the bot's DI 38
    print("\n=== top 15 matches on history (BTC stack vs holding, worst drop, trades/yr) ===")
    price = resample(h1, "1D").close
    out = []
    for _, r in t.head(15).iterrows():
        df, st = keep[(r.tf, r.rule)]
        eq, tr = simulate(df, st, ~st)
        e = eq.resample("1D").last().ffill()
        row = {"tf": r.tf, "rule": r.rule, "fit": r.score}
        for a, b, lab in (("2017-01-01", "2025-10-26", "2017-Oct25"), ("2021-01-01", None, "2021-now")):
            w, p = e.loc[a:b] / e.loc[a:b].iloc[0], price.loc[a:b] / price.loc[a:b].iloc[0]
            yrs = (w.index[-1] - w.index[0]).days / 365.25
            n = ((tr.entry >= w.index[0]) & (tr.entry <= w.index[-1])).sum()
            row[lab] = f"{w.iloc[-1] / p.iloc[-1]:.2f}x {100 * (w / w.cummax() - 1).min():.0f}% {n / yrs:.0f}/yr"
        out.append(row)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
