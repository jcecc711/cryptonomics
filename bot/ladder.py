"""Dip ladder scoreboard. The sleeves trade the ladder for real (Sleeve.ladder_step in bot/run.py);
this replays it next to the old plain DI rule on the same 1h candles, in BTC, with no orders.

Each sleeve keeps its DI rule for selling (DI- crosses on top, the 8% stop, the bear
window). After a sell at price X, its money is split into rungs that buy back on a
dip: one quarter each at 6%, 10%, 14% and 18% under X (BOT_DIP_LADDER), filled when
a closed 1h candle's low reaches the level. If price never dips that far, a rung
still buys on the next fresh DI cross up, as the bot does now.

No dip buys from day 540 to day 1000 after a halving (BOT_DIP_BLOCK_END): the
crash keeps going past the bear window's end at day 910 (bottoms came on days
889, 924 and 959), so buying dips there catches the last leg down.

Alongside the rungs, a plain copy of the DI rule ("base") runs on the same
candles and fills, so the two are compared like for like. The score is BTC held
(cash counted at today's price): the ladder's BTC divided by the base's.
bench/dip_ladder.py has the backtest.
"""
import pandas as pd

from .regime import BEAR_END, BEAR_START, HALVINGS, NEXT_HALVING_ESTIMATE

KEY = "dip_ladder"
COST = 0.0003           # fee + slippage per side, as in the backtests
NOTIONAL = 1000.0       # tracked dollars per sleeve (base and ladder each)
BACKLOG = 72            # at most this many missed 1h candles are replayed


def days_since_halving(t):
    t = pd.Timestamp(t)
    past = [h for h in HALVINGS + [NEXT_HALVING_ESTIMATE] if h <= t]
    return (t - past[-1]).days if past else None


def in_bear(t):
    d = days_since_halving(t)
    return d is not None and BEAR_START <= d <= BEAR_END


def dips_blocked(t, end):
    d = days_since_halving(t)
    return d is not None and BEAR_START <= d < end


def new_book(cash, held=False, entry=0.0, x=None, armed=True):
    units = cash * (1 - COST) / entry if held else 0.0
    return {"cash": 0.0 if held else cash, "units": units, "held": held, "entry": entry, "x": x,
            "armed": armed, "seen_up": held}


def start(cfg, store, tfs):
    """Books seeded from the live sleeves: holding or not, last sell price, armed."""
    books = {}
    for tf in tfs:
        trade = store.current_trade(tf)
        last = store.rows("SELECT exit_price FROM trades WHERE strategy=? AND exit_time IS NOT NULL"
                          " ORDER BY id DESC LIMIT 1", tf)
        x = last[0]["exit_price"] if last else None
        armed = store.get(f"{tf}.state")
        armed = True if armed is None else bool(armed)
        held, entry = (True, trade["entry_price"]) if trade else (False, 0.0)
        books[tf] = {"base": new_book(NOTIONAL, held, entry, x, armed)}
        for r in cfg.dip_ladder:
            books[tf][f"{r:g}"] = new_book(NOTIONAL / len(cfg.dip_ladder), held, entry, x, armed)
    return books


def step_book(b, rung, t, o, lo, c, up, stop, block_end):
    """One closed 1h candle for one book. Returns an event dict or None."""
    if b["held"]:
        b["seen_up"] = b["seen_up"] or up
        why = ("bear window" if in_bear(t) else
               "stop" if stop and c < b["entry"] * (1 - stop) else
               "DI cross down" if b["seen_up"] and not up else None)
        if why:
            b["cash"], b["units"], b["held"], b["x"] = b["units"] * c * (1 - COST), 0.0, False, c
            b["armed"] = not up                    # after a stop while DI+ leads, wait for a fresh cross
            return {"side": "SELL", "price": c, "why": why}
        return None
    if not up:
        b["armed"] = True
    if in_bear(t):
        return None
    px = why = None
    if rung and b["x"] and not dips_blocked(t, block_end) and lo <= b["x"] * (1 - rung):
        px, why = min(o, b["x"] * (1 - rung)), f"dip {rung:.0%} under the {b['x']:,.0f} sell"
    elif up and b["armed"]:
        px, why = c, "DI cross up"
    if px:
        b["units"], b["cash"], b["held"], b["entry"], b["seen_up"] = b["cash"] * (1 - COST) / px, 0.0, True, px, up
        return {"side": "BUY", "price": px, "why": why}
    return None


def btc(b, price):
    return b["units"] + b["cash"] / price


def step(cfg, store, h1, up, price, now):
    """Replay the closed 1h candles since the last run. `up`: {timeframe: DI+ on top}.
    Returns (events, state); events are the ladder rungs' buys and sells this run."""
    st = store.get(KEY)
    tfs = list(up)
    if not st or set(st["books"]) != set(tfs) or st.get("rungs") != list(cfg.dip_ladder):
        st = {"started": str(now), "rungs": list(cfg.dip_ladder), "books": start(cfg, store, tfs),
              "last_hour": str(h1.index[-1]), "events": [], "start_price": price}
    events = []
    new = h1[h1.index > pd.Timestamp(st["last_hour"])].tail(BACKLOG)
    for t, row in new.iterrows():
        when = t + pd.Timedelta("1h")              # decisions are made once the candle has closed
        for tf in tfs:
            for name, b in st["books"][tf].items():
                rung = 0.0 if name == "base" else float(name)
                e = step_book(b, rung, when, row.open, row.low, row.close, up[tf], cfg.stop_pct, cfg.dip_block_end)
                if e:
                    e.update(time=str(when), tf=tf, book=name)
                    events.append(e)
        st["last_hour"] = str(t)
    st["events"] = (events[::-1] + st["events"])[:200]
    summary = {}
    for tf in tfs:
        bk = st["books"][tf]
        base = btc(bk["base"], price)
        lad = sum(btc(b, price) for n, b in bk.items() if n != "base")
        summary[tf] = {"base_btc": round(base, 8), "ladder_btc": round(lad, 8), "ratio": round(lad / base, 4),
                       "rungs": {n: {"held": b["held"], "x": b["x"], "entry": b["entry"] if b["held"] else None,
                                     "level": round(b["x"] * (1 - float(n)), 2) if b["x"] and not b["held"] else None}
                                 for n, b in bk.items() if n != "base"},
                       "base_held": bk["base"]["held"]}
    tb = sum(s["base_btc"] for s in summary.values())
    tl = sum(s["ladder_btc"] for s in summary.values())
    st.update(summary=summary, total={"base_btc": round(tb, 8), "ladder_btc": round(tl, 8),
                                      "ratio": round(tl / tb, 4) if tb else None},
              price=price, updated=str(now), dips_blocked=dips_blocked(now, cfg.dip_block_end),
              block_ends=str((max(h for h in HALVINGS if h <= pd.Timestamp(now))
                              + pd.Timedelta(days=cfg.dip_block_end)).date()))
    store.set(KEY, st)
    return [e for e in events if e["book"] != "base"], st
