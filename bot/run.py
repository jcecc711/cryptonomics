"""Run the bot.

    python -m bot.run once        evaluate the latest closed candles and act on them
    python -m bot.run loop        run once now, then 5 minutes past every hour
    python -m bot.run status      print the current state
    python -m bot.run web         start the dashboard

The ensemble: each strategy in BOT_STRATEGIES (DI cross and ADX-14 trigger)
runs on each timeframe in BOT_TIMEFRAMES (8h, 12h, 1d), each pair as a
sleeve with an equal share of the money and its own cash and BTC. Paper is the default.
Each DI sleeve trades a dip ladder (BOT_DIP_LADDER): after a sell, its money buys back in
quarters 6/10/14/18% lower, or on the next DI cross up (bench/dip_ladder.py).
Create data/STOP to stop all new orders.
"""
import dataclasses
import fcntl
import logging
import sys
import time
from decimal import Decimal

import pandas as pd

from . import clients, config, ladder, notify, regime, shorts, strategy
from .binanceus import BinanceUS
from .broker import LiveBroker, PaperBroker
from .execution import execute
from .store import Store, now

log = logging.getLogger("bot")


class Sleeve:
    """One strategy ("di" or "adx") on one timeframe, trading its own share of the money."""

    def __init__(self, name, share, mode, broker, store, cfg, kind="di", tf=None):
        self.name, self.share, self.mode = name, share, mode   # e.g. "4h" (DI) or "adx-4h"
        self.kind, self.tf = kind, tf or name
        self.broker, self.store, self.cfg = broker, store, cfg

    # Sleeve balances: what this sleeve owns, separate from the account total.
    @property
    def cash(self):
        return Decimal(self.store.get(f"{self.name}.cash") or "0")

    @property
    def btc(self):
        return Decimal(self.store.get(f"{self.name}.btc") or "0")

    def set_balances(self, cash, btc):
        self.store.set(f"{self.name}.cash", str(cash))
        self.store.set(f"{self.name}.btc", str(btc))

    @property
    def funded(self):
        return self.store.get(f"{self.name}.cash") is not None

    def evaluate(self, candles):
        if self.kind == "adx":
            return strategy.evaluate_adx(candles, self.cfg.di_for(self.tf), self.cfg.adx_smoothing, self.cfg.adx_level)
        return strategy.evaluate(candles, self.cfg.di_for(self.tf), self.cfg.adx_smoothing)

    def summary(self, sig, trade, price):
        return (strategy.summary_adx if self.kind == "adx" else strategy.summary)(sig, trade, price)

    def decide(self, sig, holding):
        key = f"{self.name}.state"
        if self.kind == "adx":
            action, state = strategy.decide_adx(sig, holding, self.store.get(key, {}))
            self.store.set(key, state)
            return action
        armed = self.store.get(key)
        if armed is None:  # first run
            armed = self.cfg.join_open_trend or not sig["trend_up"]
        action, armed = strategy.decide(sig, holding, armed)
        self.store.set(key, armed)
        return action

    def step(self, client, filters_cache):
        key = ("candles", self.tf)        # sleeves on the same timeframe share one download
        if key not in filters_cache:
            filters_cache[key] = client.klines(self.cfg.symbol, self.tf)
        sig = self.evaluate(filters_cache[key])
        if self.kind == "di" and self.cfg.dip_ladder:
            return self.ladder_step(client, filters_cache, sig)
        trade = self.store.current_trade(self.name)
        action = self.decide(sig, trade is not None)
        note = ""
        reg = filters_cache.get("regime")
        if reg and reg.get("calendar_bear") and self.cfg.bear_filter == "halving":
            # bear window: no new longs, and get out of any long still open
            if action == "BUY":
                action, note = None, "bear filter: skipped a buy signal (halving-cycle bear window)"
            elif trade is not None and action is None:
                action, note = "SELL", "bear filter: exiting (halving-cycle bear window)"
        stopped = False
        if trade is not None and action is None and self.cfg.stop_pct:
            # fixed stop: a 1h candle closing well under the entry (a close, so a flash wick can't trip it)
            if ("candles", "1h") not in filters_cache:
                filters_cache[("candles", "1h")] = client.klines(self.cfg.symbol, "1h", limit=3)
            close = float(filters_cache[("candles", "1h")].close.iloc[-1])
            level = trade["entry_price"] * (1 - self.cfg.stop_pct)
            if close < level:
                action, stopped = "SELL", True
                note = (f"stop: 1h close {close:,.2f} is under {level:,.2f} "
                        f"({self.cfg.stop_pct:.0%} below the {trade['entry_price']:,.2f} entry)")
        if action == "BUY" and self.store.get(f"{MANUAL}.handover"):
            adopted = adopt_manual_share(self, client)
            if adopted:     # the BTC is already held: no order, the sleeve just takes its share over
                self.store.record_signal(self.name, sig, "BUY", adopted)
                return sig, action, adopted
        if action and filters_cache.get("price_guard"):
            note, action = f"price guard: {filters_cache['price_guard']}; skipped {action}", None
            stopped = False
        if action and self.cfg.stop_file.exists():
            note, action = f"kill switch ({self.cfg.stop_file.name}) is on, skipped {action}", None
            stopped = False
        elif action:
            if "filters" not in filters_cache:
                filters_cache["filters"] = client.filters(self.cfg.symbol)
            note = (note + "; " if note else "") + self.trade(action, trade, filters_cache["filters"])
            if stopped and self.kind == "di" and self.store.current_trade(self.name) is None:
                self.store.set(f"{self.name}.state", False)   # wait for the next fresh cross, don't buy straight back
        self.store.record_signal(self.name, sig, action or ("HOLD" if self.store.current_trade(self.name) else "WAIT"),
                                 note)
        return sig, action, note

    # -- dip ladder: the sleeve's money in rungs that buy back on dips (bot/ladder.py, bench/dip_ladder.py) --
    @property
    def rung_names(self):
        return [f"{x:g}" for x in self.cfg.dip_ladder]

    def rungs(self, up=None):
        """Rung state; seeded from the sleeve as it stands (holding or not, last sell price, armed).
        A first run mid-uptrend waits for a fresh cross, as the plain rule does."""
        r = self.store.get(f"{self.name}.rungs")
        if r is None or sorted(r) != sorted(self.rung_names):
            trade = self.store.current_trade(self.name)
            last = self.store.rows("SELECT exit_price FROM trades WHERE strategy=? AND exit_time IS NOT NULL"
                                   " ORDER BY id DESC LIMIT 1", self.name)
            armed = self.store.get(f"{self.name}.state")
            armed = (self.cfg.join_open_trend or not up) if armed is None else bool(armed)
            x, seen, ma = last[0]["exit_price"] if last else None, bool(trade), False
            if r:   # the rungs were changed (BOT_DIP_LADDER): carry the old rungs' state over
                old = list(r.values())
                x = next((g["x"] for g in old if g.get("x")), x)
                armed = any(g.get("armed") for g in old if not g["held"]) if not trade else armed
                seen = any(g.get("seen_up") for g in old if g["held"]) if trade else False
                ma = any(g.get("ma") for g in old if g["held"])
            units = self._split(self.btc, len(self.rung_names)) if trade else [Decimal(0)] * len(self.rung_names)
            r = {n: {"held": bool(trade), "units": str(u), "entry": trade["entry_price"] if trade else 0.0,
                     "x": x, "armed": armed, "seen_up": seen, "ma": ma and bool(trade)}
                 for n, u in zip(self.rung_names, units)}
            self.store.set(f"{self.name}.rungs", r)
        return r

    @staticmethod
    def _split(qty, n):
        part = (qty / n).quantize(Decimal("0.00000001"), rounding="ROUND_DOWN")
        return [part] * (n - 1) + [qty - part * (n - 1)]

    def rung_plan(self, up, price, close_1h, days, dips_only=False, ma_cross=None):
        """(sells, buys): rung names with reasons. `up`: DI+ on top (None on the 5-minute dip check);
        `days`: days since the last halving (None if unknown: no bear window, no dip pause);
        `ma_cross`: a reason if the daily close just crossed above the MA: every flat rung buys, bear window or not."""
        r = self.rungs(up)
        on = self.cfg.bear_filter == "halving" and days is not None
        bear = on and regime.BEAR_START <= days <= regime.BEAR_END
        blocked = on and regime.BEAR_START <= days < self.cfg.dip_block_end
        sells, buys = {}, {}
        for n, g in r.items():
            if g["held"]:
                if dips_only:
                    continue
                g["seen_up"] = g["seen_up"] or up
                if bear and not g.get("ma"):     # a rung bought on the MA cross rides out the bear window
                    sells[n] = "bear filter: exiting (halving-cycle bear window)"
                elif self.cfg.stop_pct and close_1h is not None and close_1h < g["entry"] * (1 - self.cfg.stop_pct):
                    sells[n] = f"stop: 1h close {close_1h:,.2f} under {g['entry'] * (1 - self.cfg.stop_pct):,.2f}"
                elif g["seen_up"] and not up:
                    sells[n] = "DI- crossed on top"
                continue
            if not dips_only and not up:
                g["armed"] = True
            if ma_cross:
                buys[n] = ma_cross
                continue
            if bear:
                if not dips_only and up and g["armed"]:
                    self._skipped = "bear filter: skipped a buy signal (halving-cycle bear window)"
                continue
            if g["x"] and not blocked and price <= g["x"] * (1 - float(n)):
                buys[n] = f"dip: {price:,.2f} is {float(n):.0%}+ under the {g['x']:,.2f} sell"
            elif not dips_only and up and g["armed"]:
                buys[n] = "DI+ crossed on top"
        self.store.set(f"{self.name}.rungs", r)
        return sells, buys

    def ladder_trade(self, client, filters_cache, sells, buys, up):
        """Sell the selling rungs' BTC in one order, then buy for the buying rungs in one order."""
        r, notes, acted = self.rungs(), [], []
        if "filters" not in filters_cache:
            filters_cache["filters"] = client.filters(self.cfg.symbol)
        filters = filters_cache["filters"]
        if sells:
            qty = min(sum(Decimal(r[n]["units"]) for n in sells), self.btc, self.broker.balances()[1])
            f = execute("SELL", qty, self.broker, filters, self.store, self.cfg, self.name)
            if f.base > 0:
                self.set_balances(self.cash + f.quote - f.fee_quote, self.btc - f.base)
                done = f.base >= qty * Decimal("0.99")
                for n in sells:
                    g = r[n]
                    if done:
                        g.update(held=False, units="0", x=f.avg_price, armed=not up, ma=False)
                    else:   # part filled: each selling rung keeps its share of what's left
                        g["units"] = str(Decimal(g["units"]) * (1 - f.base / qty))
                if not any(g["held"] for g in r.values()):
                    self.store.close_trade(self.name, f.avg_price, float(f.quote) - f.fee_usd)
                else:
                    self.store.split_close(self.name, float(f.base), f.avg_price)
                acted.append("SELL")
                notes.append(f"sold {f.base} at {f.avg_price:,.2f} ({', '.join(f'{float(n):.0%} rung: {w}' for n, w in sells.items())})")
            else:
                acted.append("SELL")
                notes.append("sell did not fill")
        if buys:
            flat = sum(1 for g in r.values() if not g["held"])
            if self.store.get(f"{MANUAL}.handover"):
                adopted = adopt_manual_share(self, client)
                if adopted:   # the handed-over BTC fills every flat rung at today's price
                    t = self.store.current_trade(self.name)
                    held_units = sum(Decimal(g["units"]) for g in r.values() if g["held"])
                    parts = self._split(self.btc - held_units, flat)
                    for (n, g), u in zip([(n, g) for n, g in r.items() if not g["held"]], parts):
                        g.update(held=True, units=str(u), entry=t["entry_price"], seen_up=bool(up),
                                 ma=buys.get(n, "").startswith("MA"))
                    self.store.set(f"{self.name}.rungs", r)
                    return "BUY", adopted
            budget = min(self.cash * len(buys) / flat, self.broker.balances()[0], Decimal(str(self.cfg.max_order_usd)))
            f = execute("BUY", budget, self.broker, filters, self.store, self.cfg, self.name)
            if f.base > 0:
                got = f.base - f.fee_base
                self.set_balances(self.cash - f.quote - f.fee_quote, self.btc + got)
                self.store.add_to_trade(self.name, f.avg_price, float(got), float(f.quote) + f.fee_usd)
                for n, u in zip(buys, self._split(got, len(buys))):
                    r[n].update(held=True, units=str(u), entry=f.avg_price, seen_up=bool(up),
                                ma=buys[n].startswith("MA"))
                acted.append("BUY")
                notes.append(f"bought {f.base} at {f.avg_price:,.2f} ({', '.join(f'{float(n):.0%} rung: {w}' for n, w in buys.items())})")
            elif budget > 1:
                acted.append("BUY")
                notes.append("buy did not fill")
            else:
                notes.append(f"buy signal ({', '.join(f'{float(n):.0%}' for n in buys)} rungs) but no cash to spend")
        self.store.set(f"{self.name}.rungs", r)
        return ("/".join(acted) or None), "; ".join(notes)

    def ladder_step(self, client, filters_cache, sig):
        up = sig["trend_up"]
        self.store.set(f"{self.name}.up", up)
        if ("candles", "1h") not in filters_cache:
            filters_cache[("candles", "1h")] = client.klines(self.cfg.symbol, "1h", limit=3)
        h1 = filters_cache[("candles", "1h")]
        close = float(h1.close.iloc[-1])
        if "mid" not in filters_cache:
            bid, ask = client.book(self.cfg.symbol)
            filters_cache["mid"] = float((bid + ask) / 2)
        reg = filters_cache.get("regime")
        self._skipped = None
        sells, buys = self.rung_plan(up, filters_cache["mid"], close, reg["days_since_halving"] if reg else None)
        action, note = None, self._skipped
        if (sells or buys) and filters_cache.get("price_guard"):
            note = f"price guard: {filters_cache['price_guard']}; skipped the ladder's orders"
        elif (sells or buys) and self.cfg.stop_file.exists():
            note = f"kill switch ({self.cfg.stop_file.name}) is on, skipped the ladder's orders"
        elif sells or buys:
            action, note = self.ladder_trade(client, filters_cache, sells, buys, up)
        held = sum(g["held"] for g in self.rungs().values())
        self.store.record_signal(self.name, sig, action or ("HOLD" if held else "WAIT"), note or "")
        return sig, action, note

    def ladder_levels(self):
        """Dip buy levels of the rungs in cash: {rung: price}."""
        return {n: g["x"] * (1 - float(n)) for n, g in self.rungs().items() if not g["held"] and g["x"]}

    def trade(self, action, trade, filters):
        quote, base = self.broker.balances()
        if action == "BUY":
            budget = min(self.cash, quote, Decimal(str(self.cfg.max_order_usd)))
            f = execute("BUY", budget, self.broker, filters, self.store, self.cfg, self.name)
            if f.base > 0:
                got = f.base - f.fee_base
                self.set_balances(self.cash - f.quote - f.fee_quote, self.btc + got)
                self.store.open_trade(self.name, f.avg_price, float(got), float(f.quote) + f.fee_usd)
            return f"bought {f.base} at {f.avg_price:,.2f}" if f.base else "buy did not fill"
        qty = min(self.btc, base)
        f = execute("SELL", qty, self.broker, filters, self.store, self.cfg, self.name)
        if f.base > 0:
            self.set_balances(self.cash + f.quote - f.fee_quote, self.btc - f.base)
            if f.base >= Decimal(str(trade["qty"])) * Decimal("0.99"):
                self.store.close_trade(self.name, f.avg_price, float(f.quote) - f.fee_usd)
            else:
                self.store.reduce_trade(self.name, float(f.base))
        return f"sold {f.base} at {f.avg_price:,.2f}" if f.base else "sell did not fill"


def make(cfg, client=None, store=None):
    client = client or BinanceUS(cfg.api_key, cfg.api_secret)
    store = store or Store(cfg.db_path)
    retire_sleeves(cfg, store)
    retire_timeframes(cfg, store)
    specs = cfg.sleeve_specs()
    share = 1 / len(specs)
    live = LiveBroker(client, cfg.symbol, cfg.base_asset, cfg.quote_asset) if cfg.mode == "live" else None
    sleeves = []
    for name, kind, tf in specs:
        broker = live or PaperBroker(client, cfg.symbol, store, cfg.paper_maker_fee, cfg.paper_taker_fee,
                                     cfg.paper_start_usd * share, key=f"paper.{name}")
        sleeves.append(Sleeve(name, share, cfg.mode, broker, store, cfg, kind, tf))
    if store.get(f"{MANUAL}.cash") is not None:          # a manual position is open
        sleeves.append(manual_sleeve(cfg, client, store, live))
    return client, sleeves, store


def retire_sleeves(cfg, store):
    """When a strategy is dropped from BOT_STRATEGIES (e.g. adx), hand each of its sleeves' money to the
    remaining sleeve on the same timeframe: cash, BTC, the paper balances and its share of any manual
    position's loan. Refuses while a retiring sleeve still holds a trade, so no position is orphaned."""
    if "di" not in cfg.strategies:
        return
    for kind in {"adx"} - set(cfg.strategies):
        for tf in cfg.timeframes:
            old, new = f"{kind}-{tf}", tf
            if store.get(f"{old}.cash") is None:
                continue
            if store.current_trade(old):
                raise SystemExit(f"The {old} sleeve still holds BTC. Keep BOT_STRATEGIES={','.join(cfg.strategies)},{kind} "
                                 f"until it sells, then drop {kind}.")
            for k in ("cash", "btc", "paper.{}.quote", "paper.{}.base"):
                src, dst = (k.format(old), k.format(new)) if "{}" in k else (f"{old}.{k}", f"{new}.{k}")
                v = store.get(src)
                if v is not None:
                    store.set(dst, str(Decimal(store.get(dst) or "0") + Decimal(v)))
                    store.set(src, None)
            store.set(f"{old}.state", None)
            lent = store.get(f"{MANUAL}.from")
            if lent and old in lent:
                lent[new] = lent.get(new, 0) + lent.pop(old)
                store.set(f"{MANUAL}.from", lent)
            log.info("retired the %s sleeve: its money now belongs to the %s sleeve", old, new)


RETIRABLE_TFS = ("1h", "2h", "4h", "6h", "8h", "12h", "1d")


def retire_timeframes(cfg, store):
    """When a timeframe is dropped from BOT_TIMEFRAMES (e.g. 4h), split its DI sleeve's money equally among the
    remaining DI sleeves: cash, BTC, the paper balances and its share of any manual position's loan.
    Refuses while the retiring sleeve still holds a trade, so no position is orphaned."""
    keep = [tf for tf in cfg.timeframes] if "di" in cfg.strategies else []
    if not keep:
        return
    q8 = Decimal("0.00000001")
    for old in [tf for tf in RETIRABLE_TFS if tf not in cfg.timeframes]:
        if store.get(f"{old}.cash") is None:
            continue
        if store.current_trade(old):
            raise SystemExit(f"The {old} sleeve still holds BTC. Keep {old} in BOT_TIMEFRAMES until it sells, "
                             f"then drop it.")
        for k in ("cash", "btc", "paper.{}.quote", "paper.{}.base"):
            src = k.format(old) if "{}" in k else f"{old}.{k}"
            v = store.get(src)
            if v is None:
                continue
            total, left = Decimal(v), Decimal(v)
            for i, new in enumerate(keep):
                part = left if i == len(keep) - 1 else (total / len(keep)).quantize(q8)
                left -= part
                dst = k.format(new) if "{}" in k else f"{new}.{k}"
                store.set(dst, str(Decimal(store.get(dst) or "0") + part))
            store.set(src, None)
        store.set(f"{old}.state", None)
        lent = store.get(f"{MANUAL}.from")
        if lent and old in lent:
            share = lent.pop(old) / len(keep)
            for new in keep:
                lent[new] = lent.get(new, 0) + share
            store.set(f"{MANUAL}.from", lent)
        log.info("retired the %s sleeve: its money is split between the %s sleeves", old, ", ".join(keep))


# -- manual position: bought and sold by hand, never by the rules --------------

MANUAL = "manual"


def manual_sleeve(cfg, client, store, live=None):
    broker = live or PaperBroker(client, cfg.symbol, store, cfg.paper_maker_fee, cfg.paper_taker_fee, 0,
                                 key=f"paper.{MANUAL}")
    return Sleeve(MANUAL, 0.0, cfg.mode, broker, store, cfg, kind=MANUAL, tf=MANUAL)


def _move_cash(sleeve, amount):
    """Add (or with a negative amount, take) cash to a sleeve's book; in paper also its simulated broker."""
    sleeve.set_balances(sleeve.cash + amount, sleeve.btc)
    if sleeve.mode == "paper":
        q = f"paper.{sleeve.name}.quote"
        sleeve.store.set(q, str(Decimal(sleeve.store.get(q, "0")) + amount))


def manual_buy(cfg, client, sleeves, store, usd, maker_only=True, wait_min=30):
    """Lend `usd` from the rule sleeves sitting in cash (in proportion to their cash) and buy BTC with it.

    maker_only: post at the best bid and re-post as the market moves, for up to wait_min minutes, and never
    cross the spread (0% fee, no spread). Whatever doesn't fill goes back to the sleeves."""
    fund(sleeves)
    rule = [s for s in sleeves if s.kind != MANUAL]
    if str(usd).lower() == "all":   # every sleeve's cash
        usd = sum((s.cash for s in rule if not store.current_trade(s.name)), Decimal(0))
        usd = usd.quantize(Decimal("0.01"), rounding="ROUND_DOWN")
    usd = Decimal(str(usd)).quantize(Decimal("0.01"))
    if store.current_trade(MANUAL):
        raise SystemExit("There's already a manual position. Sell it first: python -m bot.run manual-sell")
    lenders = [s for s in rule if not store.current_trade(s.name) and s.cash > 0]
    avail = sum((s.cash for s in lenders), Decimal(0))
    if usd <= 0 or usd > avail:
        raise SystemExit(f"Choose an amount between 1 and {avail:,.2f} (the cash the sleeves have).")
    live = next((s.broker for s in rule if s.mode == "live"), None)
    m = next((s for s in sleeves if s.kind == MANUAL), None) or manual_sleeve(cfg, client, store, live)
    if store.get(f"{MANUAL}.cash") is None:
        m.set_balances(Decimal(0), Decimal(0))
    lent = store.get(f"{MANUAL}.from") or {}
    left = usd
    for i, s in enumerate(lenders):
        part = left if i == len(lenders) - 1 else (usd * s.cash / avail).quantize(Decimal("0.01"))
        left -= part
        _move_cash(s, -part)
        lent[s.name] = float(Decimal(str(lent.get(s.name, 0))) + part)
    _move_cash(m, usd)
    store.set(f"{MANUAL}.from", lent)
    # a deliberate one-off buy: the per-sleeve order cap doesn't apply; maker-only unless told otherwise
    m.cfg = dataclasses.replace(cfg, max_order_usd=float(usd) + 1, taker_fallback=not maker_only,
                                maker_timeout_min=wait_min if maker_only else cfg.maker_timeout_min)
    note = m.trade("BUY", None, client.filters(cfg.symbol))
    m.cfg = cfg
    log.info("manual buy of %s: %s", usd, note)
    if not store.current_trade(MANUAL):                  # nothing filled: give the cash back
        _return_manual_cash(m, rule, store)
    elif m.cash > 1:                                     # part filled: the unspent cash goes back too
        left = m.cash
        note += f"; {left:,.2f} not spent went back to the sleeves"
        _return_part(m, rule, store, left)
    return note


def adopt_manual_share(sleeve, client):
    """Handover: at a sleeve's buy signal it takes its share of the manual position's BTC (in proportion to the
    cash it lent) instead of buying, as if it had bought at the current price. Returns a note, or None."""
    store = sleeve.store
    lent = store.get(f"{MANUAL}.from") or {}
    t = store.current_trade(MANUAL)
    mbtc = Decimal(store.get(f"{MANUAL}.btc") or "0")
    if sleeve.name not in lent or not t or mbtc <= 0:
        return None
    total = sum(lent.values())
    share = mbtc if len(lent) == 1 else (mbtc * Decimal(str(lent[sleeve.name] / total))).quantize(Decimal("0.00000001"))
    bid, ask = client.book(sleeve.cfg.symbol)
    px = float((bid + ask) / 2)
    store.set(f"{MANUAL}.btc", str(mbtc - share))
    sleeve.set_balances(sleeve.cash, sleeve.btc + share)
    if sleeve.mode == "paper":
        for key, d in ((f"paper.{MANUAL}.base", -share), (f"paper.{sleeve.name}.base", share)):
            store.set(key, str(Decimal(store.get(key, "0")) + d))
    lent.pop(sleeve.name)
    store.set(f"{MANUAL}.from", lent)
    store.split_close(MANUAL, float(share), px)            # the manual trade's part closes at this price
    store.open_trade(sleeve.name, px, float(share), float(share) * px)   # the sleeve's trade starts here
    note = (f"adopted {share} BTC from the manual position at the buy signal (no order: already held, bought by hand "
            f"at {t['entry_price']:,.0f}); bot entry {px:,.2f}")
    if not lent:                                            # all handed over: leftover cash to this sleeve, done
        left = Decimal(store.get(f"{MANUAL}.cash") or "0")
        sleeve.set_balances(sleeve.cash + left, sleeve.btc)
        for k in ("cash", "btc", "from", "stop", "handover", "buy_trigger"):
            store.set(f"{MANUAL}.{k}", None)              # a waiting buy-back trigger is moot once the bot owns it
        note += "; the manual position is fully handed over"
    log.info("%s: %s", sleeve.name, note)
    return note


def _return_part(m, rule, store, amount):
    """Give `amount` of the manual position's cash back to its lenders, in proportion to what they lent."""
    lent = store.get(f"{MANUAL}.from") or {}
    total = sum(lent.values())
    named = [s for s in rule if s.name in lent]
    left = amount
    for i, s in enumerate(named):
        part = left if i == len(named) - 1 else (amount * Decimal(str(lent[s.name] / total))).quantize(Decimal("0.01"))
        left -= part
        _move_cash(s, part)
        lent[s.name] = float(Decimal(str(lent[s.name])) - part)
    _move_cash(m, -amount)
    store.set(f"{MANUAL}.from", lent)


def manual_sell(cfg, client, sleeves, store):
    m = next((s for s in sleeves if s.kind == MANUAL), None)
    if m is None:
        raise SystemExit("There's no manual position.")
    trade = store.current_trade(MANUAL)
    note = m.trade("SELL", trade, client.filters(cfg.symbol)) if trade and m.btc > 0 else "nothing to sell"
    log.info("manual sell: %s", note)
    if not store.current_trade(MANUAL):
        _return_manual_cash(m, [s for s in sleeves if s.kind != MANUAL], store)
    return note


def _return_manual_cash(m, rule, store):
    """Hand the manual position's cash back to the sleeves it came from, in the same proportions."""
    lent = store.get(f"{MANUAL}.from") or {}
    total = sum(lent.values())
    cash, left = m.cash, m.cash
    named = [s for s in rule if s.name in lent]
    for i, s in enumerate(named):
        part = left if i == len(named) - 1 else (cash * Decimal(str(lent[s.name] / total))).quantize(Decimal("0.01"))
        left -= part
        _move_cash(s, part)
    _move_cash(m, -cash)
    for k in ("cash", "btc", "from", "stop"):
        store.set(f"{MANUAL}.{k}", None)


def manual_stop_check(cfg, client, sleeves, store):
    """Sell the manual position if the last closed 1h candle closed below its stop price."""
    stop = store.get(f"{MANUAL}.stop")
    if not stop or not store.current_trade(MANUAL):
        return None
    h1 = client.klines(cfg.symbol, "1h", limit=3)
    close, when = float(h1.close.iloc[-1]), h1.index[-1]
    if close >= stop:
        return None
    note = manual_sell(cfg, client, sleeves, store)
    msg = f"Stop hit: the 1h candle from {when:%Y-%m-%d %H:%M} UTC closed at {close:,.2f}, below {stop:,.2f}. {note}"
    log.warning("manual position %s", msg)
    notify.send(cfg, f"Manual STOP sold ({cfg.mode.upper()})", msg, priority="high", tags=("warning",))
    sleeves[:] = [s for s in sleeves if s.kind != MANUAL]
    return msg


def fund(sleeves):
    """Give new sleeves their starting cash. Live sleeves split one reading of
    the account's free quote balance, so funding order doesn't matter."""
    new_live = [s for s in sleeves if not s.funded and s.mode == "live"]
    if new_live:
        quote, _ = new_live[0].broker.balances()
        for s in new_live:
            s.set_balances(quote * Decimal(str(s.share)), Decimal(0))
            log.info("%s sleeve funded with %s (%.0f%% of free balance)", s.name, s.cash, 100 * s.share)
    for s in sleeves:
        if not s.funded and s.kind != MANUAL:  # paper: its own simulated balance
            s.set_balances(s.broker.balances()[0], Decimal(0))


def trade_lock(cfg):
    """Held while trading, so a manual command and the hourly run never trade at the same time."""
    f = open(cfg.data_dir / "trade.lock", "w")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def run_once(cfg, client, sleeves, store):
    with trade_lock(cfg):
        return _run_once(cfg, client, sleeves, store)


def _run_once(cfg, client, sleeves, store):
    # a manual position opened or closed from the command line since the last run
    has = any(s.kind == MANUAL for s in sleeves)
    if store.get(f"{MANUAL}.cash") is not None and not has:
        live = next((s.broker for s in sleeves if s.mode == "live"), None)
        sleeves.append(manual_sleeve(cfg, client, store, live))
    elif store.get(f"{MANUAL}.cash") is None and has:
        sleeves[:] = [s for s in sleeves if s.kind != MANUAL]
    for broker in {id(s.broker): s.broker for s in sleeves}.values():
        for o in broker.cancel_leftovers():
            log.warning("cancelled leftover order %s (%s, filled %s)", o["orderId"], o["status"], o["executedQty"])
    fund(sleeves)
    cache, results, ts = {}, {}, now()
    try:
        cache[("candles", "1d")] = client.klines(cfg.symbol, "1d")
        cache["regime"] = regime.assess(cache[("candles", "1d")])
    except Exception:
        log.exception("regime check failed; trading without the bear filter this run")
    if cfg.price_guard:
        # a live price far from the last hourly close means a broken book (a flash crash): don't trade into it
        try:
            h1 = client.klines(cfg.symbol, "1h", limit=3)
            cache[("candles", "1h")] = h1
            bid, ask = client.book(cfg.symbol)
            mid, close = float((bid + ask) / 2), float(h1.close.iloc[-1])
            if abs(mid / close - 1) > cfg.price_guard:
                cache["price_guard"] = f"live price {mid:,.2f} is {mid / close - 1:+.1%} from the last 1h close {close:,.2f}"
                log.warning("price guard: %s; no trading this run", cache["price_guard"])
        except Exception:
            log.exception("price guard check failed")
        notify.once_per_change(cfg, store, "price_guard", cache.get("price_guard"), "Price guard: trading paused this hour",
                               (cache.get("price_guard") or "") + ". Usually a flash crash on a thin order book; "
                               "the bot checks again next hour.", priority="high", tags=("warning",))
    try:
        stopped = manual_stop_check(cfg, client, sleeves, store) if not cache.get("price_guard") else None
    except Exception:
        log.exception("manual stop check failed this run")
        stopped = None
    for s in sleeves:
        if s.kind == MANUAL:
            stop = store.get(f"{MANUAL}.stop")
            results[s.name] = (None, None, f"manual position: stop at {stop:,.0f} (1h close)" if stop
                               else "manual position: sold only by hand")
            continue
        try:
            results[s.name] = s.step(client, cache)
        except Exception as e:  # one sleeve failing shouldn't stop the others
            log.exception("%s sleeve failed", s.name)
            results[s.name] = (None, None, f"error: {e}")

    bid, ask = client.book(cfg.symbol)
    price = float((bid + ask) / 2)
    total_cash = total_btc = 0.0
    report = {}
    for s in sleeves:
        cash, btc = float(s.cash), float(s.btc)
        total_cash, total_btc = total_cash + cash, total_btc + btc
        store.snapshot(ts, s.name, cash, btc, price)
        sig, action, note = results[s.name]
        if s.kind == MANUAL:
            t = store.current_trade(s.name)
            text = (f"Manual position: {t['qty']:.6f} BTC since {t['entry_time'][:16]} at {t['entry_price']:,.0f} "
                    f"({price / t['entry_price'] - 1:+.1%})." if t else "Manual position: cash only.")
        else:
            text = s.summary(sig, store.current_trade(s.name), price) if sig else "No reading this run."
        report[s.name] = {"summary": text, "note": note, "mode": s.mode, "share": s.share}
        log.info("[%s/%s] %s %s", s.name, s.mode, text, note)
    store.snapshot(ts, "total", total_cash, total_btc, price)
    store.set("last_run", {"time": ts, "sleeves": report})
    notify.trade_alerts(cfg, results, price)
    if cfg.short_tracker:
        try:
            track_short(cfg, client, store, cache, price, ts)
        except Exception:
            log.exception("short tracker failed this run")
    if cfg.dip_ladder:
        try:
            track_ladder(cfg, client, store, sleeves, results, price, ts)
        except Exception:
            log.exception("dip ladder tracker failed this run")
    for s in sleeves:   # errors and kill-switch skips: alert when they start, not every hour
        note = results[s.name][2] or ""
        problem = note if note.startswith(("error:", "kill switch")) else None
        notify.once_per_change(cfg, store, f"problem.{s.name}", problem, f"{s.name} sleeve: needs a look",
                               problem or "", priority="high", tags=("warning",))
    if cache.get("regime"):
        r = cache["regime"]
        notify.once_per_change(cfg, store, "regime", r["call"], f"Market regime: {r['call']}",
                               f"{r['phase']}, day {r['days_since_halving']} of the halving cycle. "
                               f"BTC ${price:,.0f}", tags=("compass",))
        store.set("regime", cache["regime"])
        log.info("regime: %s (%s, day %s of the halving cycle)", cache["regime"]["call"],
                 cache["regime"]["phase"], cache["regime"]["days_since_halving"])
    return results


def track_short(cfg, client, store, cache, price, ts):
    for tf in ("4h", "8h"):
        if ("candles", tf) not in cache:
            cache[("candles", tf)] = client.klines(cfg.symbol, tf)
    event, st = shorts.step(cfg, store, cache[("candles", "4h")], cache[("candles", "8h")], price, ts)
    pos = st["open"]
    if pos:
        m = pos["mark"]
        log.info("tracked short: %s contract(s) = %s BTC from %s at %.2f, now %.2f, P/L %+.2f (est.)",
                 pos["contracts"], pos["qty"], pos["opened"], pos["entry"], price, m["net"])
    else:
        log.info("tracked short: none (4h %s, 8h %s)", st["signal"]["4h"], st["signal"]["8h"])
    if event == "open":
        when = f"picked up from {pos['opened']} UTC" if pos["picked_up"] else "now"
        notify.send(cfg, f"SHORT {pos['qty']} BTC (tracked, not placed)",
                    f"8h and 4h both have DI- on top. A Coinbase short of {pos['contracts']} contract(s) "
                    f"= {pos['qty']} BTC at ${pos['entry']:,.0f} ({when}).\nCloses when 4h DI+ crosses back above DI-."
                    f"\nBTC ${price:,.0f}", priority="high", tags=("chart_with_downwards_trend",))
    elif event == "close":
        t = st["closed"][0]
        notify.send(cfg, f"COVER short: {'+' if t['net'] >= 0 else '-'}${abs(t['net']):,.2f} (tracked, not placed)",
                    f"4h DI+ crossed back above DI-. Short of {t['qty']} BTC from ${t['entry']:,.0f} closed at "
                    f"${t['exit']:,.0f} after {t['days']:.1f} days: {t['pct']:+.1f}% on the short, "
                    f"net ${t['net']:+,.2f} after estimated fees and funding.", priority="high",
                    tags=("chart_with_upwards_trend",))


def track_ladder(cfg, client, store, sleeves, results, price, ts):
    up = {s.tf: results[s.name][0]["trend_up"] for s in sleeves if s.kind == "di" and results[s.name][0]}
    if len(up) != sum(s.kind == "di" for s in sleeves):
        log.warning("dip ladder: a sleeve has no reading this run; skipped")
        return
    events, st = ladder.step(cfg, store, client.klines(cfg.symbol, "1h", limit=ladder.BACKLOG + 2), up, price, ts)
    t = st["total"]
    log.info("dip ladder (tracked): %.6f BTC vs %.6f for the plain DI rule (%.3fx)",
             t["ladder_btc"], t["base_btc"], t["ratio"])
    if events:
        lines = [f"{e['tf']} {float(e['book']):.0%} rung: {e['side']} at ${e['price']:,.0f} ({e['why']})" for e in events]
        notify.send(cfg, f"Dip ladder: {len(events)} tracked trade{'s' if len(events) > 1 else ''} (not placed)",
                    "\n".join(lines) + f"\nLadder {t['ladder_btc']:.6f} BTC vs plain DI {t['base_btc']:.6f} "
                    f"({t['ratio']:.3f}x). BTC ${price:,.0f}", tags=("ladder",))


def ma_cross(cfg, client, store):
    """(day, reason) if the last closed daily candle closed above the dip MA after closing at or under it the day
    before and that day isn't handled yet; else None. The daily candles are read once per UTC day."""
    today = str(pd.Timestamp(now()).date())
    if not cfg.dip_ma or store.get("ma_cross.checked") == today:
        return None
    k = client.klines(cfg.symbol, "1d", limit=cfg.dip_ma + 2)
    ma = k.close.rolling(cfg.dip_ma).mean()
    if len(k) < cfg.dip_ma + 1 or ma.iloc[-2] != ma.iloc[-2]:
        store.set("ma_cross.checked", today)
        return None
    day, c = str(k.index[-1].date()), k.close
    if c.iloc[-1] > ma.iloc[-1] and c.iloc[-2] <= ma.iloc[-2] and store.get("ma_cross.done") != day:
        return day, f"MA{cfg.dip_ma}: the {day} daily close {c.iloc[-1]:,.2f} crossed above it ({ma.iloc[-1]:,.2f})"
    store.set("ma_cross.checked", today)
    return None


def dip_check(cfg, client, sleeves, store):
    """Every 5 minutes: buy any rung whose dip level the live price has reached, and every flat rung on a
    daily close crossing above the dip MA (bear window and dip pause included)."""
    rule = [s for s in sleeves if s.kind == "di"]
    if not cfg.dip_ladder or cfg.stop_file.exists():
        return []
    cross = ma_cross(cfg, client, store)
    if not cross and not any(s.ladder_levels() for s in rule):
        return []
    bid, ask = client.book(cfg.symbol)
    price = float((bid + ask) / 2)
    done, cache, days = [], {}, ladder.days_since_halving(pd.Timestamp(now()))
    for s in rule:
        _, buys = s.rung_plan(store.get(f"{s.name}.up"), price, None, days, dips_only=True,
                              ma_cross=cross and cross[1])
        if buys:
            action, note = s.ladder_trade(client, cache, {}, buys, store.get(f"{s.name}.up"))
            log.info("%s dip ladder: %s", s.name, note)
            done.append((s.name, action, note))
    if cross:
        store.set("ma_cross.done", cross[0])
        store.set("ma_cross.checked", str(pd.Timestamp(now()).date()))
    if done:
        notify.send(cfg, f"Dip ladder buy ({cfg.mode.upper()})",
                    "\n".join(f"{n}: {note}" for n, _, note in done) + f"\nBTC ${price:,.0f}",
                    priority="high", tags=("chart_with_upwards_trend",))
    return done


def buy_triggers(store):
    t = store.get(f"{MANUAL}.buy_trigger")
    return [] if not t else (t if isinstance(t, list) else [t])


def buy_trigger_check(cfg, client, sleeves, store):
    """Buy (maker-only) when a trigger set with manual-buy-trigger fires, checked on the last closed 5-minute
    candle: "above" fires on a close above the price (a breakout), "below" when the low touches it (a dip).
    Triggers are one-cancels-the-other: the first to fire buys and clears the rest."""
    trigs = buy_triggers(store)
    if not trigs or store.current_trade(MANUAL):
        return None
    k = client.klines(cfg.symbol, "5m", limit=3)
    c = k.iloc[-1]
    when = k.index[-1]
    hit = next((t for t in trigs if (float(c.close) > t["price"] if t.get("side", "above") == "above"
                                    else float(c.low) <= t["price"])), None)
    if not hit:
        return None
    store.set(f"{MANUAL}.buy_trigger", None)             # fires once, and cancels the other trigger
    note = manual_buy(cfg, client, sleeves, store, hit.get("amount", "all"), maker_only=True,
                      wait_min=int(hit.get("wait", 30)))
    if hit.get("stop") and store.current_trade(MANUAL):
        store.set(f"{MANUAL}.stop", float(hit["stop"]))
        note += f"; stop set at {float(hit['stop']):,.2f}"
    how = (f"closed at {float(c.close):,.2f}, above {hit['price']:,.2f}" if hit.get("side", "above") == "above"
           else f"traded down to {float(c.low):,.2f}, at or below {hit['price']:,.2f}")
    msg = f"Buy trigger: the 5m candle from {when:%Y-%m-%d %H:%M} UTC {how}. {note}"
    log.warning("manual position %s", msg)
    notify.send(cfg, f"Buy trigger filled ({cfg.mode.upper()})", msg, priority="high", tags=("chart_with_upwards_trend",))
    return msg


def loop(cfg, client, sleeves, store, every_sec=3600):
    while True:
        try:
            run_once(cfg, client, sleeves, store)
            notify.once_per_change(cfg, store, "run", None, "", "")
            clients.run_all(cfg, client, make, run_once)
        except Exception as e:
            log.exception("run failed; will retry next cycle")
            notify.once_per_change(cfg, store, "run", type(e).__name__, "Bot run failed",
                                   f"{e}\nIt will retry every hour; check the server log.", priority="high",
                                   tags=("warning",))
        next_run = time.time() - time.time() % every_sec + every_sec + 300   # 5 minutes past each hour
        while next_run - time.time() > 60:              # meanwhile, a buy trigger is watched every 5 minutes
            time.sleep(min(300, next_run - time.time() - 30))
            if store.get(f"{MANUAL}.buy_trigger"):
                try:
                    with trade_lock(cfg):
                        buy_trigger_check(cfg, client, sleeves, store)
                except Exception:
                    log.exception("buy trigger check failed")
            if cfg.dip_ladder:
                try:
                    with trade_lock(cfg):
                        dip_check(cfg, client, sleeves, store)
                except Exception:
                    log.exception("dip ladder check failed")
        time.sleep(max(0, next_run - time.time()))


def main(argv=None):
    argv = argv or sys.argv[1:]
    cmd = argv[0] if argv else "once"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = config.load()

    if cmd == "web":
        from .web import serve
        serve(cfg)
        return
    client, sleeves, store = make(cfg)
    if cmd == "alert-test":
        on = notify.channels(cfg)
        if not on:
            import secrets
            raise SystemExit("No alerts set up. In .env, set BOT_ALERT_EMAIL, BOT_SMTP_USER and "
                             "BOT_SMTP_PASSWORD for email, and/or BOT_NTFY_TOPIC for the ntfy app, e.g.\n"
                             f"  BOT_NTFY_TOPIC=cryptonomics-{secrets.token_hex(6)}")
        ok = notify.send(cfg, f"test ({cfg.mode})", "Alerts are working. You'll get one for every "
                         "trade, a regime change, or a problem.", tags=("white_check_mark",))
        print(f"sent via {', '.join(on)}" if ok else "failed: see the log line(s) above")
        return
    if cmd == "client-add":
        if len(argv) < 3:
            raise SystemExit('Usage: python -m bot.run client-add "Full Name" <starting dollars>')
        c, password = clients.add(cfg, argv[1], argv[2].replace("$", "").replace(",", ""))
        print(f"Added {c['name']} with ${c['start_usd']:,.0f} (paper). Their portal login:\n"
              f"  username: {c['id']}\n  password: {password}\n"
              "The password is shown only now; reset it with: python -m bot.run client-password " + c["id"])
        return
    if cmd == "client-password":
        if len(argv) < 2:
            raise SystemExit("Usage: python -m bot.run client-password <client id>")
        cl = clients.load(cfg)
        c = next((x for x in cl if x["id"] == argv[1]), None)
        if not c:
            raise SystemExit(f"No client {argv[1]!r}. See: python -m bot.run client-list")
        password = clients.set_password(c)
        clients.save(cfg, cl)
        print(f"New password for {c['id']}: {password}")
        return
    if cmd == "client-list":
        cl = clients.load(cfg)
        if not cl:
            print("No clients yet. Add one: python -m bot.run client-add \"Full Name\" 250000")
        bid, ask = client.book(cfg.symbol)
        for c in cl:
            r = clients.report(cfg, c, float((bid + ask) / 2))
            print(f"{c['id']:24} {c['name']:24} start ${r['start_usd']:>12,.0f}  now ${r['value']:>12,.2f}  "
                  f"{100 * r['ret']:+6.2f}%  in BTC {100 * r['in_btc']:.0f}%  since {r['inception']}")
        return
    if cmd == "manual-handover":
        on = (argv[1].lower() if len(argv) > 1 else "on") != "off"
        if on and not store.current_trade(MANUAL):
            raise SystemExit("There's no manual position to hand over.")
        store.set(f"{MANUAL}.handover", True if on else None)
        print("Handover on: at each sleeve's next buy signal it takes its share of the manual BTC (no order) and "
              "then trades it by its rules, selling on its next sell signal. Until then the BTC is just held."
              if on else "Handover off: the manual position is sold only by hand again.")
        return
    if cmd == "manual-buy-trigger":
        if len(argv) < 2:
            raise SystemExit("Usage: python -m bot.run manual-buy-trigger <price | off> [all | <dollars>] "
                             "[--stop PRICE] [--wait MINUTES]\n  buys (maker-only) once a 5-minute candle closes above the price")
        if argv[1].lower() == "off":
            store.set(f"{MANUAL}.buy_trigger", None)
            print("Buy triggers removed.")
            return
        holding = bool(store.current_trade(MANUAL))     # then the trigger waits until the position is sold
        bid, ask = client.book(cfg.symbol)
        mid = float((bid + ask) / 2)
        price = float(argv[1].replace("$", "").replace(",", ""))
        side = "above" if price > mid else "below"         # above the market: a breakout; below: a dip
        rest = [a for a in argv[2:] if not a.startswith("--") and not a.replace(".", "").isdigit()
                or a == "all"]
        nums = [a for a in argv[2:] if a.replace(".", "").replace(",", "").replace("$", "").isdigit()]
        flags_vals = {argv[i + 1] for i, a in enumerate(argv[:-1]) if a in ("--stop", "--wait")}
        amounts = [a for a in rest + nums if a not in flags_vals]
        amount = (amounts[0] if amounts else "all").replace("$", "").replace(",", "")
        trig = {"price": price, "side": side, "amount": amount,
                "wait": int(argv[argv.index("--wait") + 1]) if "--wait" in argv else 30}
        if "--stop" in argv:
            trig["stop"] = float(argv[argv.index("--stop") + 1].replace("$", "").replace(",", ""))
        trigs = [t for t in buy_triggers(store) if t.get("side", "above") != side] + [trig]   # one per side
        store.set(f"{MANUAL}.buy_trigger", trigs)
        rule = ("a 5-minute candle closes above" if side == "above" else "price trades down to")
        print(f"Buy trigger set: buys {amount} ({cfg.mode}) when {rule} {price:,.2f} (BTC now {mid:,.2f}); "
              "checked every 5 minutes." + (f" Then a stop at {trig['stop']:,.2f}." if "stop" in trig else ""))
        if len(trigs) > 1:
            print("Both triggers are set; whichever fires first buys and cancels the other.")
        if holding:
            print("You still hold the manual position, so the trigger waits: it is watched only once the "
                  "position is sold (its stop or manual-sell). A full handover to the sleeves cancels it.")
        return
    if cmd == "manual-stop":
        if len(argv) < 2:
            raise SystemExit("Usage: python -m bot.run manual-stop <price | off>, e.g. manual-stop 62000")
        if argv[1].lower() == "off":            # the open position's stop, and any stop waiting on a buy trigger
            had = bool(store.get(f"{MANUAL}.stop"))
            store.set(f"{MANUAL}.stop", None)
            trigs = buy_triggers(store)
            pending = sum(1 for x in trigs if x.get("stop"))
            if trigs:
                store.set(f"{MANUAL}.buy_trigger", [{k: v for k, v in x.items() if k != "stop"} for x in trigs])
            print(("Stop removed from the manual position: it is sold only by hand. " if had else
                   "The manual position has no stop. " if store.current_trade(MANUAL) else "")
                  + (f"Removed the stop from {pending} waiting buy trigger(s)." if pending else
                     "No buy trigger had a stop." if trigs else ""))
            return
        if not store.current_trade(MANUAL):
            raise SystemExit("There's no manual position to put a stop on.")
        stop = float(argv[1].replace("$", "").replace(",", ""))
        store.set(f"{MANUAL}.stop", stop)
        print(f"Stop set: the manual position is sold if a 1h candle closes below {stop:,.2f} "
              "(checked every hour at :05).")
        return
    if cmd in ("manual-buy", "manual-sell"):
        with trade_lock(cfg):
            client, sleeves, store = make(cfg, client, store)   # fresh view inside the lock
            if cmd == "manual-buy":
                if len(argv) < 2:
                    raise SystemExit("Usage: python -m bot.run manual-buy <dollars | all> [--now] [--wait MINUTES]\n"
                                     "  default: maker-only at the best bid (no spread, 0% fee), re-posted for up to 30 min\n"
                                     "  --now: after the wait, cross the spread for whatever hasn't filled")
                wait = int(argv[argv.index("--wait") + 1]) if "--wait" in argv else 30
                if cfg.mode == "live":
                    print(f"LIVE: buying with real money ({argv[1]}), maker-only for up to {wait} min...")
                note = manual_buy(cfg, client, sleeves, store, argv[1].replace("$", "").replace(",", ""),
                                  maker_only="--now" not in argv, wait_min=wait)
                t = store.current_trade(MANUAL)
                notify.send(cfg, f"Manual BUY ({cfg.mode.upper()})", note, priority="high", tags=("hand",))
            else:
                note = manual_sell(cfg, client, sleeves, store)
                notify.send(cfg, f"Manual SELL ({cfg.mode.upper()})", note, priority="high", tags=("hand",))
        print(note)
        return
    if cmd == "status":
        last = store.get("last_run")
        if not last:
            print("No runs yet.")
        for name, r in (last or {}).get("sleeves", {}).items():
            print(f"[{name} {r['mode']} {r['share']:.0%}] {r['summary']}")
        for s in sleeves:
            print(f"{s.name}: cash {s.cash:.2f}, BTC {s.btc}")
        if store.get(f"{MANUAL}.stop"):
            print(f"manual stop: sells if a 1h candle closes below {store.get(f'{MANUAL}.stop'):,.2f}")
        lent = store.get(f"{MANUAL}.from") or {}
        if store.get(f"{MANUAL}.handover"):
            print(f"handover: on; {len(lent)} sleeve(s) still to take their share at their next buy signal: "
                  + ", ".join(sorted(lent)))
        for trig in buy_triggers(store):
            rule = "a 5m candle closes above" if trig.get("side", "above") == "above" else "price trades down to"
            print(f"buy trigger: buys {trig['amount']} when {rule} {trig['price']:,.2f}"
                  + (f", then a stop at {trig['stop']:,.2f}" if trig.get("stop") else ""))
        st = store.get(shorts.KEY)
        if st:
            pos = st["open"]
            if pos:
                m = pos["mark"]
                print(f"tracked short (not placed): {pos['qty']} BTC from {pos['opened']} at {pos['entry']:,.2f}, "
                      f"BTC {st['price']:,.2f}, P/L {m['net']:+,.2f} est. ({m['pct']:+.1f}%)")
            else:
                print(f"tracked short: none (4h {st['signal']['4h']}, 8h {st['signal']['8h']})")
            print(f"tracked shorts closed: {len(st['closed'])}, realized {st['realized']:+,.2f} est.")
        return

    lock = open(cfg.data_dir / "bot.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another bot process is already running")
    if cmd == "once":
        run_once(cfg, client, sleeves, store)
        clients.run_all(cfg, client, make, run_once)
    elif cmd == "loop":
        loop(cfg, client, sleeves, store)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
