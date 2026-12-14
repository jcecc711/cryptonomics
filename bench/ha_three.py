"""Three Heikin Ashi candles in a row on the 6h chart, and what followed.

Bull pattern: three green HA candles in a row with no lower wick (the HA low is the HA open), the third
being the first time the run reaches three. Bear pattern: the mirror (red, no upper wick).
Reversal version: the run comes right after an opposite candle at a low point (a red HA candle with the
lowest low of the last N 6h candles) or, for the bear, a green one at a high point.
What followed is measured from the next candle's open (when you could act) to the close N candles later,
against the average of all 6h candles (the baseline drift). Coinbase BTC-USD, 2017 on.

    python bench/ha_three.py
"""
import numpy as np
import pandas as pd

from data import resample
from di_smoothing import heikin_ashi
from short_hedge import hourly

AHEAD = {"6h": 1, "1 day": 4, "3 days": 12, "1 week": 28, "2 weeks": 56}


def pattern(ha, side, n=3, clean=True):
    if side == "bull":
        c = ha.close > ha.open
        if clean:
            c &= ha.low >= ha.open * (1 - 1e-9)
    else:
        c = ha.close < ha.open
        if clean:
            c &= ha.high <= ha.open * (1 + 1e-9)
    run = c.rolling(n).sum() == n
    return run & ~run.shift(1, fill_value=False)        # the run just reached n


def reversal(ha, df, side, look):
    """The clean three-candle run starting right after an opposite candle that sat at a low (or high) point:
    the red candle before three clean greens has the lowest low of the last `look` candles (mirror for highs)."""
    run = pattern(ha, side)
    prev = run.shift(0)                                  # run marks the third candle; the turn candle is 3 back
    if side == "bull":
        turn = (ha.close < ha.open) & (df.low <= df.low.rolling(look).min())
    else:
        turn = (ha.close > ha.open) & (df.high >= df.high.rolling(look).max())
    return run & turn.shift(3, fill_value=False)


def ahead(df, mask):
    o = df.open.shift(-1)
    out = {}
    for k, h in AHEAD.items():
        r = (df.close.shift(-h) / o - 1)[mask].dropna()
        out[k] = r
    return out


def table(df, rows):
    base = {k: (df.close.shift(-h) / df.open.shift(-1) - 1).dropna() for k, h in AHEAD.items()}
    lines = []
    for name, mask in rows:
        a = ahead(df, mask)
        cells = [f"{name:34s} n={int(mask.sum()):4d}"]
        for k in AHEAD:
            r = a[k]
            cells.append(f"{k}: avg {100 * r.mean():+5.1f}% up {100 * (r > 0).mean():3.0f}%")
        lines.append(" | ".join(cells))
    b = ["all 6h candles (baseline)".ljust(34) + " " * 7] + [f"{k}: avg {100 * base[k].mean():+5.1f}% up {100 * (base[k] > 0).mean():3.0f}%" for k in AHEAD]
    lines.append(" | ".join(b))
    print("\n".join(lines))


def main():
    df = resample(hourly(), "6h").loc["2017-01-01":].iloc[:-1]       # drop the candle still forming
    ha = heikin_ashi(df)
    for label, a, b in (("2017 -> now", None, None), ("2017 -> 2021", None, "2021-12-31"), ("2022 -> now", "2022-01-01", None),
                        ("last 12 months", "2025-12-14", None)):
        d, h = df.loc[a:b], ha.loc[a:b]
        print(f"\n=== {label} ===")
        table(d, [("3 green HA, no lower wick", pattern(h, "bull")), ("3 green HA (any wicks)", pattern(h, "bull", clean=False)),
                  ("3 red HA, no upper wick", pattern(h, "bear")), ("3 red HA (any wicks)", pattern(h, "bear", clean=False))])
    print("\n=== Only right after an opposite candle at a low / high point (lowest low / highest high of the last N 6h candles) ===")
    for label, a, b in (("2017 -> now", None, None), ("2022 -> now", "2022-01-01", None), ("last 12 months", "2025-12-14", None)):
        d, h = df.loc[a:b], ha.loc[a:b]
        print(f"-- {label}")
        table(d, [(f"red at {n * 6 // 24}-day low, then 3 green", reversal(h, d, "bull", n)) for n in (12, 20, 40, 120)] +
                 [(f"green at {n * 6 // 24}-day high, then 3 red", reversal(h, d, "bear", n)) for n in (12, 20, 40, 120)])
    print("\n=== The latest 12 of each (clean pattern), what followed ===")
    for side in ("bull", "bear"):
        m = reversal(ha, df, side, 20)
        o = df.open.shift(-1)
        rows = []
        for t in m[m].index[-15:]:
            i = df.index.get_loc(t)
            f = {k: (df.close.iloc[i + h] / o.iloc[i] - 1) if i + h < len(df) else np.nan for k, h in AHEAD.items()}
            lo = df.low.iloc[i + 1:i + 29].min() / o.iloc[i] - 1 if i + 1 < len(df) else np.nan
            hi = df.high.iloc[i + 1:i + 29].max() / o.iloc[i] - 1 if i + 1 < len(df) else np.nan
            rows.append(f"  {t:%Y-%m-%d %H:%M}  close {df.close.iloc[i]:>9,.0f}  " +
                        "  ".join(f"{k} {100 * v:+5.1f}%" for k, v in f.items()) + f"   week range {100 * lo:+.1f}% / {100 * hi:+.1f}%")
        print(f"{'red at a 5-day low, then 3 green (no lower wick)' if side == 'bull' else 'green at a 5-day high, then 3 red (no upper wick)'}:")
        print("\n".join(rows))


if __name__ == "__main__":
    main()
