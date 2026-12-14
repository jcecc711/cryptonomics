"""Joe's trend lines, version 4: the line joins swing tops (bottoms) and re-steepens as the move speeds up.

Down move (the up move is the mirror, on body bottoms):
  - Points: the highest body top among the few candles before the DI cross, then the body top of every
    red candle after it ("connecting the red tops").
  - The line is the last edge of the upper hull of those points: the tightest line through two of them with
    every point since the first one on or under it. When the drop speeds up, newer tops fall away and the
    line steepens; when it slows, a top above the line pulls it flatter. It can change many times.
  - "gap": the two points must be at least this many candles apart (stops it hugging neighbours).
  - Broken when a green candle closes with its whole body above the line (confirm = how many in a row).
Trading: the DI cross up buys, the DI cross down sells (the bot). "exit only": a break of the up line also
sells. "flip": a break also starts a line the other way, and a break of the down line buys back.

Findings (Dec 2026, 4-timeframe blend, BTC stack vs holding; bot = 2.69 worst -40% / 1.89 -15% / +4%):
  every red top as a point (hugs price)     0.03 - 0.10, worst -10..-16%   1.79 - 1.92   -2..+8%
  swing tops only, 5 candles, HA, 2 closes  2.07, worst -34%               1.88, -13%    +3%
  wider swings -> closer to the bot: less drawdown, less return, no net gain. Per timeframe it is
  unstable (1d HA 3.42 vs bot 1.64, 1d real 0.29), so the gain there is one trend, not an edge.
  flip (a down-line break buys back) loses everywhere.
  anchor="phase" (the line starts at the extreme of the move before it and restarts at a new extreme, so up
  lines always rise and down lines always fall; what the dashboard draws): about the same, best 2.01 worst -34%.

    python bench/trendline_hull.py
"""
import itertools

import numpy as np
import pandas as pd

from data import resample
from di_smoothing import heikin_ashi
from indicators import adx
from short_hedge import hourly
from structure import simulate, stats
from trendline import TFS, WINDOWS


def _turn(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def run_hull(df, up, candles="real", gap=1, confirm=1, flip=False, look=5, pivot=0, anchor="look", log=None):
    c = heikin_ashi(df) if candles == "ha" else df
    o, cl = c.open.to_numpy(), c.close.to_numpy()
    top, bot = np.maximum(o, cl), np.minimum(o, cl)
    green, red = cl > o, cl < o
    n = len(df)
    enter, exit_ = np.zeros(n, bool), np.zeros(n, bool)
    lines = np.full(n, np.nan)
    held, side, hull, run, phase = False, None, [], 0, 0

    def begin(s, i):
        nonlocal side, hull, run, phase
        side, run = s, 0
        w = range(max(0, i - look), i + 1) if anchor == "look" else range(max(0, phase, i - 200), i + 1)
        phase = i
        j = max(w, key=lambda k: top[k]) if s == "dn" else min(w, key=lambda k: bot[k])
        hull = [(j, top[j] if s == "dn" else bot[j])]
        if log is not None:
            log.append((df.index[i], f"{s} trend starts", round(hull[0][1])))

    def add(p):
        nonlocal hull
        if anchor == "phase" and (p[1] <= hull[0][1] if side == "up" else p[1] >= hull[0][1]):
            hull = [p]                       # a new extreme: restart there, so up lines rise and down lines fall
            return
        while len(hull) >= 2 and (_turn(hull[-2], hull[-1], p) >= 0 if side == "dn" else _turn(hull[-2], hull[-1], p) <= 0):
            hull.pop()
        hull.append(p)

    def line_at(i):
        if len(hull) < 2:
            return None
        b = hull[-1]
        a = next((h for h in reversed(hull[:-1]) if b[0] - h[0] >= gap), None)
        if a is None:
            return None
        return b[1] + (b[1] - a[1]) / (b[0] - a[0]) * (i - b[0])

    for i in range(1, n):
        cross_up, cross_dn = up[i] and not up[i - 1], up[i - 1] and not up[i]
        if cross_up or cross_dn:
            if cross_up and not held:
                enter[i], held = True, True
            elif cross_dn and held:
                exit_[i], held = True, False
            if log is not None:
                log.append((df.index[i], "DI cross " + ("up" if cross_up else "down"), round(df.close.iloc[i])))
            begin("up" if cross_up else "dn", i)
            continue
        if side is None:
            continue
        L = line_at(i)
        through = L is not None and ((red[i] and top[i] < L) if side == "up" else (green[i] and bot[i] > L))
        run = run + 1 if through else 0
        if through and run >= confirm:
            if log is not None:
                log.append((df.index[i], f"{side} line broken", round(L)))
            if side == "up" and held:
                exit_[i], held = True, False
            elif side == "dn" and flip and not held:
                enter[i], held = True, True
            if flip:
                begin("dn" if side == "up" else "up", i)
            else:
                side = None
            continue
        if pivot == 0:
            if side == "up" and green[i]:
                add((i, bot[i]))
            elif side == "dn" and red[i]:
                add((i, top[i]))
        else:                                  # only swing tops / bottoms, confirmed pivot candles later
            j = i - pivot
            if j > hull[-1][0] and j - pivot >= 0:
                w = slice(j - pivot, i + 1)
                if side == "up" and bot[j] == bot[w].min():
                    add((j, bot[j]))
                elif side == "dn" and top[j] == top[w].max():
                    add((j, top[j]))
        L = line_at(i)
        lines[i] = np.nan if L is None else L
    return enter, exit_, lines, (side, hull)


def main():
    h1 = hourly()
    frames = {tf: resample(h1, r).loc["2016-06-01":].iloc[:-1] for tf, r in TFS.items()}
    ups = {}
    for tf, df in frames.items():
        d = adx(df, 38, 9)
        ups[tf] = (d.di_plus > d.di_minus).to_numpy()
    variants = [("DI cross (the bot)", None)] + [
        (f"{'flip' if f else 'exit only'} / {'swings ' + str(pv) if pv else 'every top'} / {cd} / {cf} close",
         dict(candles=cd, pivot=pv, confirm=cf, flip=f))
        for f, pv, cd, cf in itertools.product((False, True), (0, 2, 3, 5), ("real", "ha"), (1, 2))] + [
        (f"MOVE-ANCHOR {'flip' if f else 'exit only'} / swings {pv} / {cd} / {cf} close",
         dict(candles=cd, pivot=pv, confirm=cf, flip=f, anchor="phase"))
        for f, pv, cd, cf in itertools.product((False, True), (2, 3, 5), ("real", "ha"), (1, 2))]
    rows = {w[2]: {} for w in WINDOWS}
    curves = {}
    for tf, df in frames.items():
        up = ups[tf]
        for name, v in variants:
            e, x = (up, ~up) if v is None else run_hull(df, up, **v)[:2]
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
    for tf in ("4h", "12h"):
        df = resample(h1, TFS[tf]).loc["2025-06-01":]
        up = (lambda d: (d.di_plus > d.di_minus).to_numpy())(adx(df, 38, 9))
        log = []
        _, _, lines, (side, hull) = run_hull(df, up, pivot=2, flip=True, log=log)
        print(f"\n{tf} now:", df.index[-1], "close", round(df.close.iloc[-1]), "| trend", side,
              "| line points", [(str(df.index[j])[:16], round(p)) for j, p in hull[-3:]])
        for row in log[-6:]:
            print(" ", *row)
        nxt = lines[-1] + (lines[-1] - lines[-2]) if not np.isnan(lines[-2:]).any() else np.nan
        print("  line now", round(lines[-1]) if not np.isnan(lines[-1]) else None, "| next candle ~", None if np.isnan(nxt) else round(nxt))


if __name__ == "__main__":
    main()
