"""Dip ladder: buy back after a sell on a pullback, not only on the next DI cross up. Scored in BTC.

Joe (Dec 2026): judge the bot by bitcoin stacked, sell on the DI rule as now, and buy back lower.
Rule per sleeve (8h DI38, 12h DI21, 1d DI38; 8% stop; bear window days 540-910 after a halving):
  - sell as now: DI- crosses on top, the 8% stop, or the bear window
  - after a sell at X, the money is in four rungs that buy back at 6 / 10 / 14 / 18% under X;
    a rung whose dip never comes buys on the next fresh DI cross up, as the bot does now
  - a rung bought on a dip holds until DI+ has been on top and crosses back under (or the stop / bear window)
  - no dip buys from day 540 to day 1000 after a halving: the crash runs past the bear window's end
    (cycle bottoms on days 889, 924, 959), and dip buys there caught the last leg down
  - 0.03% a side

Findings (Coinbase 1h, Dec 14 2026), BTC held starting from 1 BTC:
                                          2017->now  2021->now  2023->now
  live bot (plain DI)                         10.97       3.85       1.29
  ladder 6/10/14/18, dip pause to day 1000    30.55       7.63       1.66   (fill at the level when the 1h low touches it)
    fill 0.3% worse than the level            25.52       6.98       1.59
    only after a 1h close under the level     18.19       5.72       1.63   (the most cautious fill; still ahead)
  single dip sizes swing (12%: 18, 14%: 48 BTC since 2017), so the ladder spreads the bet.
  Dip pause: none 26.2 / 6.5 (2026: 1.58x BTC vs 1.83 live), to day 960 33.2 / 8.3, to day 1000 30.6 / 7.6.
  Moving the whole bear window instead (no buys at all) to day 1000 hurt: it missed the early-2023 rise.
  Tight trailing stops (3-12% under the high since entry) all lost BTC: bull pullbacks are ~9% (median),
  60% go past 8%, 20% past 15%, 8% past 20%.
  Bull years still give back some BTC (2023 0.92x, 2024 0.97x vs 0.85 / 0.82 live): no rule out of the
  market part of the time beats holding in a year that goes straight up.

    python bench/dip_ladder.py
"""
import numpy as np
import pandas as pd

from sleeve_tune import COST, CURRENT, HALVINGS, TFS, bear_mask, hourly, signals_on_hours

RUNGS = (0.06, 0.10, 0.14, 0.18)
DIP_PAUSE_END = 1000


def sim(o, lo, c, up, bear, dip_ok, dip, fill="touch", stop=0.08):
    """One rung (dip=0: the plain DI rule). Equity at each hour's close, starting at 1."""
    n = len(o)
    eq = np.zeros(n)
    cash, units, held, entry, armed, x, seen_up = 1.0, 0.0, False, 0.0, False, None, False
    for i in range(n):
        u = up[i]
        if held:
            seen_up = seen_up or u
            if bear[i] or (i and c[i - 1] < entry * (1 - stop)) or (seen_up and not u):
                cash, units, held, x = units * o[i] * (1 - COST), 0.0, False, o[i]
                armed = not u
        else:
            if not u:
                armed = True
            px = None
            if not bear[i]:
                level = x * (1 - dip) if dip and x else None
                if level and dip_ok[i]:
                    if fill == "touch" and lo[i] <= level:
                        px = min(o[i], level)
                    elif fill == "close" and c[i] <= level:
                        px = c[i]
                if px is None and u and armed:
                    px = o[i]
            if px:
                units, held, entry, cash, seen_up = cash * (1 - COST) / px, True, px, 0.0, u
        eq[i] = units * c[i] if held else cash
    return eq


def main():
    h1 = hourly().loc["2016-06-01":]
    o, lo, c = h1.open.to_numpy(), h1.low.to_numpy(), h1.close.to_numpy()
    bear = bear_mask(h1.index)
    pause = np.zeros(len(h1), bool)
    for hv in HALVINGS:
        pause |= (h1.index >= hv + pd.Timedelta(days=540)) & (h1.index < hv + pd.Timedelta(days=DIP_PAUSE_END))
    price = h1.close.resample("1D").last()
    ups = {tf: signals_on_hours(h1, rule, CURRENT[tf][0]) for tf, rule in TFS.items()}

    def stack(w, a, b=None):
        w, p = w.loc[a:b], price.loc[a:b]
        return float((w.iloc[-1] / w.iloc[0]) / (p.iloc[-1] / p.iloc[0]))

    def blend(rungs, fill="touch"):
        parts = [pd.Series(sim(o, lo, c, ups[tf], bear, ~pause, d, fill), h1.index).resample("1D").last()
                 for tf in TFS for d in rungs]
        return sum(parts) / len(parts)

    for name, w in (("live bot (plain DI)", blend((0,))), ("ladder, touch fill", blend(RUNGS)),
                    ("ladder, 1h close fill", blend(RUNGS, "close"))):
        yrs = " ".join(f"{stack(w, f'{y}-01-01', f'{y}-12-31'):.2f}" for y in range(2017, 2027))
        print(f"{name:24s} 2017->now {stack(w, '2017-01-01'):6.2f}  2021->now {stack(w, '2021-01-01'):5.2f}  "
              f"2023->now {stack(w, '2023-01-01'):5.2f}  by year {yrs}", flush=True)


if __name__ == "__main__":
    main()
