"""Joe's trend lines, version 3: body corners after the cross, broken only by an opposite-colour body.

Long (the short side is the mirror, and for us "short" means sitting in cash):
  1. DI+ crosses above DI-  -> enter (next open).
  2. Let two candles print, then draw the line through the bottom corners of their bodies (min(open, close)).
  3. Each new candle of the trade's colour (green in a long) redraws the line through the last two such
     candles' body corners, steeper or flatter ("adjust=same"). Variants: "steeper" only lets it steepen,
     "none" keeps the first line.
  4. The trend breaks when a candle of the opposite colour (red in a long) closes with its whole body below
     the line -> exit. The DI cross the other way also exits.
  Flat ("short"): the same line drawn on body tops from the cross down; with both=True a green body closing
  wholly above it buys back before the DI cross up.

Findings (Dec 2026, 4-timeframe blend, BTC stack vs holding; bot = 2.69 / 1.89 / +4%):
  exit only (DI cross in, line or DI cross out)   0.03 - 1.01, worst drop -11..-22%   1.77 - 1.92   -3..+5%
  both sides + flip at each break                 0.05 - 1.04, worst drop -47..-76%   1.29 - 1.61   -28..-9%
  Small drawdowns, but each exit sits in cash until the next DI cross and misses the rest of the trend.
  Redrawing through every same-colour candle hugs price; Joe's own lines join tops several candles apart.

    python bench/trendline_body.py
"""
import itertools

import numpy as np
import pandas as pd

from data import resample
from di_smoothing import heikin_ashi
from indicators import adx
from short_hedge import hourly
from structure import simulate, stats
from trendline import TFS, WINDOWS, Line


def run_body(df, up, candles="real", adjust="same", both=False, confirm=1, flip=False, log=None):
    c = heikin_ashi(df) if candles == "ha" else df
    o, cl = c.open.to_numpy(), c.close.to_numpy()
    top, bot = np.maximum(o, cl), np.minimum(o, cl)
    green, red = cl > o, cl < o
    n = len(df)
    enter, exit_ = np.zeros(n, bool), np.zeros(n, bool)
    held = False
    side, start, line, last, run = None, None, None, None, 0    # side "up"/"dn": the trend being ridden
    lines = np.full(n, np.nan)
    for i in range(1, n):
        cross_up, cross_dn = up[i] and not up[i - 1], up[i - 1] and not up[i]
        if cross_up or cross_dn:
            if log is not None:
                log.append((df.index[i], "DI cross " + ("up" if cross_up else "down"), round(cl[i])))
            side, start, line, last, run = ("up" if cross_up else "dn"), i, None, None, 0
            if cross_up and not held:
                enter[i], held = True, True
            elif cross_dn and held:
                exit_[i], held = True, False
            continue
        if side is None:
            continue
        pt = bot if side == "up" else top
        same = green[i] if side == "up" else red[i]
        if line is None:
            if i == start + 2:                     # two candles printed since the cross
                line, last = Line(i - 1, pt[i - 1], i, pt[i]), i
                if log is not None:
                    log.append((df.index[i], f"{side} line drawn", round(line.at(i))))
            continue
        # the break: an opposite-colour body wholly through the line
        through = (red[i] and top[i] < line.at(i)) if side == "up" else (green[i] and bot[i] > line.at(i))
        run = run + 1 if through else (run if not same else 0)
        if through and run >= confirm:
            if log is not None:
                log.append((df.index[i], f"{side} line broken", round(line.at(i))))
            if side == "up" and held:
                exit_[i], held = True, False
            elif side == "dn" and not held and both:
                enter[i], held = True, True
            if flip:                              # the break starts a trend the other way: new line in two candles
                side, start, line, last, run = ("dn" if side == "up" else "up"), i, None, None, 0
            else:
                side, line = None, None           # wait for the next cross
            continue
        if same and adjust != "none":
            cand = Line(last, pt[last], i, pt[i])
            steeper = cand.slope > line.slope if side == "up" else cand.slope < line.slope
            if adjust == "same" or steeper:
                line = cand
            last = i
        lines[i] = line.at(i) if line is not None else np.nan
    return enter, exit_, lines


def main():
    h1 = hourly()
    frames = {tf: resample(h1, r).loc["2016-06-01":].iloc[:-1] for tf, r in TFS.items()}
    ups = {}
    for tf, df in frames.items():
        d = adx(df, 38, 9)
        ups[tf] = (d.di_plus > d.di_minus).to_numpy()
    variants = [("DI cross (the bot)", None)] + [
        (f"{('both+flip' if f else 'both') if b else ('exit+flip' if f else 'exit only')} / adjust {a} / {cd} / {cf} close",
         dict(candles=cd, adjust=a, both=b, confirm=cf, flip=f))
        for b, f, a, cd, cf in itertools.product((False, True), (False, True), ("same", "steeper", "none"), ("real", "ha"), (1, 2))
        if not (f and not b)]
    rows = {w[2]: {} for w in WINDOWS}
    curves = {}
    for tf, df in frames.items():
        up = ups[tf]
        for name, v in variants:
            e, x = (up, ~up) if v is None else run_body(df, up, **v)[:2]
            eq, t = simulate(df, e, x)
            curves.setdefault(name, {})[tf] = eq.resample("1D").last().ffill()
            for a, b, label in WINDOWS:
                rows[label][(name, tf)] = stats(eq, t, df.close, a, b)
    daily = resample(h1, "1D").close
    E = pd.DataFrame(columns=["entry", "exit", "ret"])
    for name, by_tf in curves.items():
        for a, b, label in WINDOWS:
            parts = [eq.loc[a:b] / eq.loc[a:b].iloc[0] for eq in by_tf.values()]
            rows[label][(name, "all 4")] = stats((sum(parts) / len(parts)).dropna(), E, daily, a, b)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    cols = ["total %", "worst drop %", "BTC stack", "trades/yr", "win %", "median days held", "quick losers %"]
    for a, b, label in WINDOWS:
        print(f"\n=== {label} ===")
        print(pd.DataFrame(rows[label]).T[cols].round(2).to_string())
    # where the line is now on 4h (the chart Joe drew on)
    df = resample(h1, "4h").loc["2025-06-01":]
    up = (lambda d: (d.di_plus > d.di_minus).to_numpy())(adx(df, 38, 9))
    log = []
    _, _, lines = run_body(df, up, flip=True, both=True, log=log)
    for row in log[-8:]:
        print(*row)
    print("\n4h now:", df.index[-1], "close", round(df.close.iloc[-1]), "DI up" if up[-1] else "DI down")
    print(pd.DataFrame({"open": df.open, "close": df.close, "line": lines}).tail(14).round(0).to_string())


if __name__ == "__main__":
    main()
