"""Market structure on each timeframe: act when a swing high or swing low breaks, instead of on a DI cross.

Each timeframe has its own lines: a swing high is a candle whose high is the highest of the k candles on
each side; it only counts once those k later candles have closed (no hindsight). Resistance is the latest
swing high, support the latest swing low.

Rules (long only, closed candles, fill at the next open, 0.03% a side):
  BOS k            buy on a close above resistance; sell on a close below support
  Donchian L/M     buy on a close above the highest high of the last L candles; sell below the lowest low of M
  DI cross         the bot's DI sleeve (DI 38 / smoothing 9): hold while DI+ is above DI-
  ADX 14           the bot's ADX sleeve: buy when ADX rises through 14 with DI+ on top; sell on DI- on top
  DI in / BOS out  buy on the DI cross up; sell only when support breaks (gives the trade room)
  DI in / both out buy on the DI cross up; sell when DI- is on top AND the close is below support
  ADX in / BOS out the ADX sleeve's entry, but sell only when support breaks
  BOS in / DI out  buy on a resistance break; sell on DI- on top
  DI, early out    the DI sleeve, but also sell as soon as support breaks (catch sell-offs as they start);
                   "+ rebuy" also buys back on a break above resistance while DI+ is still on top

Per timeframe and for an equal 4-timeframe blend (like the bot's sleeves), over 2017 -> Oct 2025,
the last 12 months, and the live period (Nov 18 2026 on).

    python bench/structure.py
"""
import numpy as np
import pandas as pd

from data import resample
from indicators import adx
from short_hedge import hourly

COST = 0.0003
TFS = {"4h": "4h", "8h": "8h", "12h": "12h", "1d": "1D"}
WINDOWS = [("2017-01-01", "2025-10-26", "2017 -> Oct 2025"), ("2025-12-14", None, "last 12 months"),
           ("2026-11-18", None, "since going live (Nov 18)")]


def swings(df, k):
    """Latest confirmed swing high / low as of each candle's close (NaN until the first one)."""
    hi, lo = df.high, df.low
    w = 2 * k + 1
    is_hi = hi == hi.rolling(w, center=True).max()
    is_lo = lo == lo.rolling(w, center=True).min()
    # a pivot at i is known at i + k
    res = hi.where(is_hi).shift(k).ffill()
    sup = lo.where(is_lo).shift(k).ffill()
    return res, sup


def simulate(df, enter, exit_):
    """Long-only: enter / exit are boolean arrays on closed candles; fills at the next open."""
    o, c = df.open.to_numpy(), df.close.to_numpy()
    n = len(df)
    eq = np.ones(n)
    cash, held, entry_px, entry_i = 1.0, False, 0.0, 0
    units = 0.0
    trades = []
    for i in range(n - 1):
        if not held and enter[i]:
            held, entry_px, entry_i = True, o[i + 1], i + 1
            units = cash * (1 - COST) / entry_px
        elif held and exit_[i]:
            new = units * o[i + 1] * (1 - COST)
            trades.append((df.index[entry_i], df.index[i + 1], new / cash - 1))
            cash, held = new, False
        eq[i] = units * c[i] if held else cash
    eq[-1] = units * c[-1] if held else cash
    t = pd.DataFrame(trades, columns=["entry", "exit", "ret"])
    return pd.Series(eq, df.index), t


def rules(df):
    d = adx(df, 38, 9)
    up = (d.di_plus > d.di_minus).to_numpy()
    cross_up = up & ~np.roll(up, 1)
    cross_up[0] = False
    adx_trig = ((d.adx > 14) & (d.adx.shift() <= 14)).to_numpy() & up
    c = df.close
    out = {"DI cross": (up, ~up), "ADX 14": (adx_trig, ~up)}
    for k in (2, 3, 5, 8):
        res, sup = swings(df, k)
        brk_up, brk_dn = (c > res).to_numpy(), (c < sup).to_numpy()
        out[f"BOS k={k}"] = (brk_up, brk_dn)
        out[f"DI in / BOS{k} out"] = (cross_up, brk_dn)
        out[f"DI in / both{k} out"] = (cross_up, brk_dn & ~up)
        out[f"ADX in / BOS{k} out"] = (adx_trig, brk_dn)
        out[f"DI, early out {k}"] = (cross_up, ~up | brk_dn)                    # sell on DI- or a support break
        out[f"DI, early out {k} + rebuy"] = (cross_up | (up & brk_up), ~up | brk_dn)   # and buy back above resistance
        out[f"BOS{k} in / DI out"] = (brk_up, ~up)
    for L, M in ((20, 10), (55, 20), (20, 20)):
        hh = df.high.rolling(L).max().shift(1)
        ll = df.low.rolling(M).min().shift(1)
        out[f"Donchian {L}/{M}"] = ((c > hh).to_numpy(), (c < ll).to_numpy())
    return out


def stats(eq, trades, price, a, b):
    w = eq.loc[a:b]
    p = price.loc[a:b]
    if len(w) < 2:
        return {}
    w, p = w / w.iloc[0], p / p.iloc[0]
    yrs = (w.index[-1] - w.index[0]).days / 365.25
    tr = trades[(trades.entry >= w.index[0]) & (trades.entry <= w.index[-1])] if len(trades) else trades
    days = ((tr.exit - tr.entry).dt.total_seconds() / 86400) if len(tr) else pd.Series(dtype=float)
    return {"total %": 100 * (w.iloc[-1] - 1),
            "yearly %": 100 * (w.iloc[-1] ** (1 / yrs) - 1) if yrs >= 1 else np.nan,
            "worst drop %": 100 * (w / w.cummax() - 1).min(),
            "BTC stack": w.iloc[-1] / p.iloc[-1],
            "trades/yr": len(tr) / max(yrs, 1 / 12) if yrs >= 1 else len(tr),
            "win %": 100 * (tr.ret > 0).mean() if len(tr) else np.nan,
            "median days held": days.median() if len(tr) else np.nan,
            "quick losers %": 100 * ((tr.ret < 0) & (days < 3)).mean() if len(tr) else np.nan}


def main():
    h1 = hourly()
    print(f"Coinbase BTC-USD 1h, {h1.index[0]:%Y-%m-%d} -> {h1.index[-1]:%Y-%m-%d %H:%M}", flush=True)
    curves = {}
    rows = {w[2]: {} for w in WINDOWS}
    for tf, r in TFS.items():
        df = resample(h1, r).loc["2016-01-01":]
        for name, (e, x) in rules(df).items():
            eq, t = simulate(df, e, x)
            curves.setdefault(name, {})[tf] = eq.resample("1D").last().ffill()
            for a, b, label in WINDOWS:
                rows[label][(name, tf)] = stats(eq, t, df.close, a, b)
    daily = resample(h1, "1D").close
    for name, by_tf in curves.items():                   # equal sleeves on all four timeframes
        blend_parts = []
        for tf, eq in by_tf.items():
            blend_parts.append(eq)
        for a, b, label in WINDOWS:
            parts = [e.loc[a:b] / e.loc[a:b].iloc[0] for e in blend_parts]
            blend = sum(parts) / len(parts)
            rows[label][(name, "all 4")] = stats(blend, pd.DataFrame(columns=["entry", "exit", "ret"]), daily, a, b)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    for a, b, label in WINDOWS:
        t = pd.DataFrame(rows[label]).T
        print(f"\n=== {label} ===")
        print(t.round(2).to_string())


if __name__ == "__main__":
    main()
