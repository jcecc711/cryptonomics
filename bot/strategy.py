"""The rules, each run on several timeframes. The bot only acts on closed candles.

DI cross: hold BTC while DI+ is above DI-, cash while it is below. Tested in
bench/exits.py ("DI cross") and, across timeframes, in bench/di_timeframes.py.

ADX trigger: buy when ADX rises through 14 with DI+ on top; sell when DI+
crosses below DI-. Tested in bench/adx14.py and bench/adx_hybrid.py, where a
50/50 blend with the DI cross kept the same return for the risk with smaller
drawdowns.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.indicators import adx  # noqa: E402


def evaluate(candles, di_len=38, adx_smoothing=9):
    """Indicator readings on the last closed candle."""
    d = adx(candles, di_len, adx_smoothing)
    last, prev = d.iloc[-1], d.iloc[-2]
    return {
        "candle_time": candles.index[-1],
        "close": float(candles["close"].iloc[-1]),
        "readings": {"di_plus": round(float(last.di_plus), 2), "di_minus": round(float(last.di_minus), 2),
                     "adx": round(float(last.adx), 2)},
        "trend_up": bool(last.di_plus > last.di_minus),
        "crossed_up": bool(last.di_plus > last.di_minus and prev.di_plus <= prev.di_minus),
        "crossed_down": bool(last.di_plus < last.di_minus and prev.di_plus >= prev.di_minus),
    }


def decide(sig, holding, armed):
    """Return (action, armed).

    `armed` is False only when the bot started mid-uptrend and is waiting for a
    fresh cross; it re-arms as soon as DI+ is back below DI-.
    """
    if holding:
        return ("SELL" if not sig["trend_up"] else None), armed
    if not sig["trend_up"]:
        return None, True
    return ("BUY" if armed else None), armed


def summary(sig, trade, price):
    r = sig["readings"]
    di = f"DI+ {r['di_plus']:.1f} / DI- {r['di_minus']:.1f}"
    if trade:
        pnl = price / trade["entry_price"] - 1
        return f"{di}. Holding since {trade['entry_time'][:16]} at {trade['entry_price']:,.0f} ({pnl:+.1%})."
    if sig["trend_up"]:
        return f"{di}. In cash; DI+ is above DI- but waiting for a fresh cross up."
    return f"{di}. In cash, waiting for DI+ to cross above DI-."


# -- ADX trigger ---------------------------------------------------------------

def evaluate_adx(candles, di_len=38, adx_smoothing=9, level=14.0, lookback=60):
    """Readings on the last closed candle, plus recent trigger candles for catching up."""
    d = adx(candles, di_len, adx_smoothing)
    up = d.di_plus > d.di_minus
    trigger = (d.adx > level) & (d.adx.shift() <= level) & up
    last = d.iloc[-1]
    return {
        "candle_time": candles.index[-1],
        "close": float(candles["close"].iloc[-1]),
        "readings": {"di_plus": round(float(last.di_plus), 2), "di_minus": round(float(last.di_minus), 2),
                     "adx": round(float(last.adx), 2), "level": level},
        "trend_up": bool(up.iloc[-1]),
        "recent": trigger.tail(lookback),
    }


def decide_adx(sig, holding, state):
    """Return (action, state). `state` holds the last candle already processed,
    so a trigger on a candle the bot missed (e.g. while offline) still counts
    as long as DI+ is still on top; on the first run only the latest candle counts."""
    last = state.get("last")
    state = {"last": str(sig["candle_time"])}
    if holding:
        return ("SELL" if not sig["trend_up"] else None), state
    recent = sig["recent"]
    new = recent.iloc[-1:] if last is None else recent[recent.index > pd.Timestamp(last)]
    return ("BUY" if bool(new.any()) and sig["trend_up"] else None), state


def summary_adx(sig, trade, price):
    r = sig["readings"]
    head = f"ADX {r['adx']:.1f} · DI+ {r['di_plus']:.1f} / DI- {r['di_minus']:.1f}"
    if trade:
        pnl = price / trade["entry_price"] - 1
        return f"{head}. Holding since {trade['entry_time'][:16]} at {trade['entry_price']:,.0f} ({pnl:+.1%})."
    if sig["trend_up"]:
        return f"{head}. In cash; DI+ leads, waiting for ADX to rise through {r['level']:g}."
    return f"{head}. In cash; waiting for DI+ to lead and ADX to rise through {r['level']:g}."


# -- 6h Heikin Ashi reversal (an alert only; no sleeve trades on it) ---------------

def heikin_ashi(df):
    c = (df.open + df.high + df.low + df.close) / 4
    o = [(df.open.iloc[0] + df.close.iloc[0]) / 2]
    for x in c.iloc[:-1]:
        o.append((o[-1] + x) / 2)
    o = pd.Series(o, df.index)
    return pd.DataFrame({"open": o, "high": pd.concat([df.high, o, c], axis=1).max(axis=1),
                         "low": pd.concat([df.low, o, c], axis=1).min(axis=1), "close": c})


def ha_reversals(candles, look=20, n=3):
    """Per candle: "bull" where n clean green Heikin Ashi candles in a row (no lower wick) have just followed a
    red one with the lowest low of the last `look` candles; "bear" for the mirror (n clean reds with no upper
    wick right after a green one with the highest high); else None. Tested in bench/ha_three.py: on the 6h
    chart since 2017 a week later BTC was higher 79% of the time after "bull" (14 cases), 18% after "bear" (11)."""
    ha = heikin_ashi(candles)
    green, red = ha.close > ha.open, ha.close < ha.open
    clean_up = green & (ha.low >= ha.open * (1 - 1e-9))
    clean_dn = red & (ha.high <= ha.open * (1 + 1e-9))
    out = pd.Series(None, index=candles.index, dtype=object)
    for side, clean, turn in (
            ("bull", clean_up, red & (candles.low <= candles.low.rolling(look).min())),
            ("bear", clean_dn, green & (candles.high >= candles.high.rolling(look).max()))):
        run = clean.rolling(n).sum() == n
        hit = run & ~run.shift(1, fill_value=False) & turn.shift(n, fill_value=False)
        out[hit] = side
    return out
