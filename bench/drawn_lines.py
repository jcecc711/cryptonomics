"""Hand-drawn swing lines on the 12h chart (green under each rally = enter, red over each drop = exit).

Drawn afterwards, such lines catch every swing; in real time a line only exists once a swing has
already moved far enough to draw it. This replays that real-time version: enter when the close is X%
above the lowest low since the last exit (the green line has formed), exit when the close is X% below
the highest high since entry (the red line has formed). Fills at the next open, 0.03% a side. Compared
with the hindsight ideal (buy each 8%+ swing low, sell each swing high), the bot's 12h DI sleeve and holding.

    python bench/drawn_lines.py
"""
import numpy as np
import pandas as pd

from data import resample
from indicators import adx
from short_hedge import hourly
from structure import simulate
from swing_match import zigzag

COST = 0.0003


def reversal(df, x):
    c, h, l = df.close.to_numpy(), df.high.to_numpy(), df.low.to_numpy()
    n = len(df)
    enter, exit_ = np.zeros(n, bool), np.zeros(n, bool)
    held, ext = False, l[0]
    for i in range(n):
        if held:
            ext = max(ext, h[i])
            if c[i] <= ext * (1 - x):
                exit_[i], held, ext = True, False, l[i]
        else:
            ext = min(ext, l[i])
            if c[i] >= ext * (1 + x):
                enter[i], held, ext = True, True, h[i]
    return enter, exit_


def ideal(df, th=0.08):
    piv = zigzag(df, th)
    enter, exit_ = np.zeros(len(df), bool), np.zeros(len(df), bool)
    for i, k, _ in piv:                       # act on the pivot candle's close (hindsight)
        (enter if k == "L" else exit_)[i] = True
    return enter, exit_


def row(name, df, e, x, a, b):
    eq, t = simulate(df, e, x)
    w = eq.loc[a:b] / eq.loc[a:b].iloc[0]
    p = df.close.loc[a:b] / df.close.loc[a:b].iloc[0]
    tr = t[(t.entry >= w.index[0])]
    dd = (w / w.cummax() - 1).min()
    print(f"  {name:38s} {100 * (w.iloc[-1] - 1):+7.1f}%  worst drop {100 * dd:6.1f}%  BTC stack {w.iloc[-1] / p.iloc[-1]:.2f}  "
          f"trades {len(tr):3d}  won {100 * (tr.ret > 0).mean() if len(tr) else 0:3.0f}%")
    return t


def main():
    df = resample(hourly(), "12h").loc["2016-06-01":].iloc[:-1]
    d = adx(df, 38, 9)
    up = (d.di_plus > d.di_minus).to_numpy()
    for a, b, label in (("2026-02-01", None, "Feb 1 2026 -> now (the chart)"), ("2017-01-01", "2025-10-26", "2017 -> Oct 2025")):
        print(f"\n=== {label}, 12h ===")
        w = df.loc[a:b]
        hold = w.close.iloc[-1] / w.close.iloc[0] - 1
        print(f"  {'hold BTC':38s} {100 * hold:+7.1f}%")
        row("hindsight: every 8% swing low/high", df, *ideal(df.loc["2016-06-01":]), a, b)
        row("bot's 12h DI sleeve", df, up, ~up, a, b)
        for x in (0.03, 0.05, 0.08, 0.12):
            t = row(f"real time: enter/exit after a {x:.0%} turn", df, *reversal(df, x), a, b)
            if label.startswith("Feb") and x == 0.05:
                last = t[t.entry >= pd.Timestamp(a)]
    print("\nReal-time 5% version, trade by trade since Feb 1 2026:")
    for r in last.itertuples():
        print(f"  in {r.entry:%b %d %Hh} -> out {r.exit:%b %d %Hh}  {100 * r.ret:+6.1f}%")


if __name__ == "__main__":
    main()
