"""Trend lines from the DI cross, broken by a full candle body, steepening as price pulls away.

The idea (Joe's): when DI+ crosses above DI-, draw a support line through the low wicks of the two candles
before the cross; when DI+ crosses below, a resistance line through their high wicks. The trend is broken
when a whole candle body (open and close) is on the other side of the line. As price separates from the
line, the line steepens: it is redrawn through newer, higher lows (or lower highs), which on a smooth
Heikin Ashi run hugs the move.

The engine, per timeframe (closed candles, fill at the next open, 0.03% a side, long only):
  in a trade  the support line is the exit: sell when a candle body closes fully below it
  flat        the resistance line is the entry: buy when a candle body closes fully above it
  entry mode  "cross": also buy on the DI cross up and sell on the DI cross down (the bot's rule plus lines)
              "lines": trade only on line breaks; the DI crosses just (re)draw the lines
  lines from  the two candles before the cross (or before the break that started the trade / ended it)
  steepen     "none": the line stays as drawn
              "pivot": redraw through the last line point and a newer swing low (high) whenever that is steeper
              "tight": redraw through the last two candles whenever that is steeper (follows a smooth run)
  candles     "real" or "ha" (Heikin Ashi) for both the wicks the line uses and the body that breaks it

Findings (Dec 2026, BTC stack = ends with how many times the BTC of holding; 4-timeframe blend):
                                2017 -> Oct 2025      last 12 months    Feb 2026 -> now
  DI cross (the bot)            2.69, worst -40%      1.89, -15%        +4%
  lines as drawn (cross, none)  0.78, worst -58%      1.93, -17%        +12%
  line as early exit only       1.12, worst -33%      1.82, -12%        +0%
  any steepening                0.1 - 0.5, -20..-75%  1.6 - 1.9         -8 .. +4%
  two closes through / HA / a 3-6% gap before steepening: none rescues the long run.
The lines help in this year's chop and cut every big trend short (the steeper, the sooner), so not adopted.

    python bench/trendline.py
"""
import itertools

import numpy as np
import pandas as pd

from data import resample
from di_smoothing import heikin_ashi
from indicators import adx
from short_hedge import hourly
from structure import simulate, stats

TFS = {"4h": "4h", "8h": "8h", "12h": "12h", "1d": "1D"}
WINDOWS = [("2017-01-01", "2025-10-26", "2017 -> Oct 2025"), ("2025-12-14", None, "last 12 months"),
           ("2026-02-01", None, "Feb 2026 -> now")]


class Line:
    def __init__(self, i1, p1, i2, p2):
        self.i1, self.p1, self.i2, self.p2 = i1, p1, i2, p2
        self.slope = (p2 - p1) / (i2 - i1)

    def at(self, i):
        return self.p2 + self.slope * (i - self.i2)


def run_lines(df, up, mode="cross", steepen="pivot", candles="ha", lines_in=True, lines_out=True, sep=0.0, confirm=1):
    c = heikin_ashi(df) if candles == "ha" else df
    o, cl, hi, lo = (c[k].to_numpy() for k in ("open", "close", "high", "low"))
    top, bot = np.maximum(o, cl), np.minimum(o, cl)
    n = len(df)
    enter, exit_ = np.zeros(n, bool), np.zeros(n, bool)
    held, line, run = False, None, 0

    def support(i):     # through the lows of the two candles before candle i
        return Line(i - 2, lo[i - 2], i - 1, lo[i - 1])

    def resistance(i):
        return Line(i - 2, hi[i - 2], i - 1, hi[i - 1])

    for i in range(3, n):
        cross_up, cross_dn = up[i] and not up[i - 1], up[i - 1] and not up[i]
        if held:
            if cross_up:
                line = support(i)
            if steepen != "none" and line is not None and i - 1 > line.i2:
                if steepen == "tight":
                    cand = Line(i - 2, lo[i - 2], i - 1, lo[i - 1]) if i - 2 >= line.i2 else None
                else:   # a newer swing low (lower than both neighbours), confirmed by candle i
                    j = i - 1
                    cand = Line(line.i2, lo[line.i2], j, lo[j]) if lo[j] <= lo[j - 1] and lo[j] <= lo[i] else None
                far = bot[i] >= line.at(i) * (1 + sep)
                if cand is not None and far and cand.slope > line.slope and cand.at(i) <= bot[i]:
                    line = cand
            run = run + 1 if line is not None and top[i] < line.at(i) else 0
            broke = lines_out and run >= confirm
            if broke or (mode == "cross" and cross_dn):
                exit_[i], held, line, run = True, False, resistance(i), 0
        else:
            if cross_dn:
                line = resistance(i)
            if steepen != "none" and line is not None and i - 1 > line.i2:
                if steepen == "tight":
                    cand = Line(i - 2, hi[i - 2], i - 1, hi[i - 1]) if i - 2 >= line.i2 else None
                else:
                    j = i - 1
                    cand = Line(line.i2, hi[line.i2], j, hi[j]) if hi[j] >= hi[j - 1] and hi[j] >= hi[i] else None
                far = top[i] <= line.at(i) * (1 - sep)
                if cand is not None and far and cand.slope < line.slope and cand.at(i) >= top[i]:
                    line = cand
            run = run + 1 if line is not None and bot[i] > line.at(i) else 0
            broke = lines_in and run >= confirm
            if broke or (mode == "cross" and cross_up):
                enter[i], held, line, run = True, True, support(i), 0
    return enter, exit_


def main():
    h1 = hourly()
    frames = {tf: resample(h1, r).loc["2016-06-01":].iloc[:-1] for tf, r in TFS.items()}
    ups = {}
    for tf, df in frames.items():
        d = adx(df, 38, 9)
        ups[tf] = (d.di_plus > d.di_minus).to_numpy()
    base = [("DI cross (the bot)", None), ("Joe as drawn: cross/none/real", dict(mode="cross", steepen="none", candles="real"))]
    extra = []
    for side, kw in (("early out", dict(lines_in=False)), ("early in", dict(lines_out=False)), ("both", {})):
        for st, sep in (("none", 0), ("pivot", 0), ("pivot", 0.03), ("pivot", 0.06), ("tight", 0.03), ("tight", 0.06)):
            for cd in ("real", "ha"):
                for cf in (1, 2):
                    extra.append((f"{side} / {st} sep{int(sep*100)} / {cd} / {cf} close",
                                  dict(mode="cross", steepen=st, candles=cd, sep=sep, confirm=cf, **kw)))
    variants = base + extra
    rows = {w[2]: {} for w in WINDOWS}
    curves = {}
    for tf, df in frames.items():
        up = ups[tf]
        for name, v in variants:
            e, x = (up, ~up) if v is None else run_lines(df, up, **v)
            eq, t = simulate(df, e, x)
            curves.setdefault(name, {})[tf] = (eq.resample("1D").last().ffill(), t, df.close)
            for a, b, label in WINDOWS:
                rows[label][(name, tf)] = stats(eq, t, df.close, a, b)
    daily = resample(h1, "1D").close
    E = pd.DataFrame(columns=["entry", "exit", "ret"])
    for name in curves:
        for a, b, label in WINDOWS:
            parts = [eq.loc[a:b] / eq.loc[a:b].iloc[0] for eq, _, _ in curves[name].values()]
            rows[label][(name, "all 4")] = stats((sum(parts) / len(parts)).dropna(), E, daily, a, b)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    cols = ["total %", "worst drop %", "BTC stack", "trades/yr", "win %", "median days held", "quick losers %"]
    for a, b, label in WINDOWS:
        t = pd.DataFrame(rows[label]).T[cols]
        print(f"\n=== {label} ===")
        print(t.round(2).to_string())


if __name__ == "__main__":
    main()
