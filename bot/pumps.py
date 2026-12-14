"""Pump scanner: every Coinbase USD coin, scored by buying pressure on 5-minute candles.

Coinbase's public candles don't say which side each trade came from, so buying pressure is estimated
from where each candle closes in its range, weighted by its volume (a close at the high counts its whole
volume as buying, at the low as selling, in the middle as neither). Summed over recent candles and divided
by their volume, that gives a pressure from -1 (all selling) to +1 (all buying).

  BUY  when, on the last closed 5m candle:
       - the last hour's volume is at least SURGE x the coin's usual hourly volume (median of the prior day),
       - buying pressure over the last 30 minutes is at least PRESSURE_IN,
       - the price is up at least RISE over the last hour, and
       - the coin trades enough to get in and out (24h volume at least MIN_USD_24H).
  SELL when buying fades: pressure over the last 15 minutes drops below PRESSURE_OUT, or the price falls
       TRAIL below its high since the buy (a safety net), or after MAX_HOLD_MIN.

Signals only, paper-tracked: nothing here places orders. The study in bin/pump_study.py tests these rules
on Coinbase history, fees included.
"""
import threading
import time

import numpy as np
import pandas as pd
import requests

API = "https://api.exchange.coinbase.com"
BAR = 300                      # 5-minute candles
SURGE = 3.0                    # last hour's volume vs the usual hour
PRESSURE_IN = 0.35
RISE = 0.03
PRESSURE_OUT = 0.0
TRAIL = 0.04
MAX_HOLD_MIN = 240
MIN_USD_24H = 500_000
FEE = 0.006                    # per side: Coinbase's taker fee at the lowest tier (quick in and out = taker)

_session = requests.Session()
_session.headers["User-Agent"] = "cryptonomics-dashboard"


def _get(path, params=None):
    r = _session.get(API + path, params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def universe(min_usd=MIN_USD_24H):
    """Coinbase USD coins that are trading, with 24h stats: [{id, base, last, open, usd_24h}], biggest first."""
    products = {p["id"]: p for p in _get("/products")
                if p["quote_currency"] == "USD" and p["status"] == "online" and not p.get("trading_disabled")
                and not p.get("fx_stablecoin") and not p.get("cancel_only")}
    out = []
    for pid, s in _get("/products/stats").items():
        if pid not in products or not s.get("stats_24hour"):
            continue
        d = s["stats_24hour"]
        try:
            last, open_, vol = float(d["last"]), float(d["open"]), float(d["volume"])
        except (TypeError, ValueError, KeyError):
            continue
        usd = vol * last
        if last > 0 and open_ > 0 and usd >= min_usd:
            out.append({"id": pid, "base": products[pid]["base_currency"], "last": last, "open": open_,
                        "change_24h": last / open_ - 1, "usd_24h": usd})
    return sorted(out, key=lambda x: -x["usd_24h"])


def candles(pid, start=None, end=None):
    """Up to 300 closed-or-forming 5m candles, oldest first, as a DataFrame (open/high/low/close/volume)."""
    params = {"granularity": BAR}
    if start is not None:
        params["start"] = pd.Timestamp(start, unit="s", tz="UTC").isoformat()
        params["end"] = pd.Timestamp(end, unit="s", tz="UTC").isoformat()
    rows = _get(f"/products/{pid}/candles", params)
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"]).astype(float)
    df = df.sort_values("time").drop_duplicates("time")
    df.index = pd.to_datetime(df.time.astype("int64"), unit="s", utc=True)
    return df[["open", "high", "low", "close", "volume"]]


def features(df):
    """Per candle: surge, pressure_30m, pressure_15m, rise_1h (vectorised, so the study and the scanner agree).
    Missing 5m candles (no trades) count as zero volume."""
    df = df.asfreq(f"{BAR}s")
    df["volume"] = df.volume.fillna(0)
    df["close"] = df.close.ffill()
    for c in ("open", "high", "low"):
        df[c] = df[c].fillna(df.close)
    rng = (df.high - df.low).replace(0, np.nan)
    signed = (df.volume * ((df.close - df.low) - (df.high - df.close)) / rng).fillna(0)
    hour = df.volume.rolling(12).sum()
    usual = hour.shift(12).rolling(288, min_periods=144).median()
    out = pd.DataFrame(index=df.index)
    out["close"], out["high"], out["open"] = df.close, df.high, df.open
    out["usd_1h"] = (df.volume * df.close).rolling(12).sum()
    out["surge"] = hour / usual.replace(0, np.nan)
    out["pressure_30m"] = signed.rolling(6).sum() / df.volume.rolling(6).sum().replace(0, np.nan)
    out["pressure_15m"] = signed.rolling(3).sum() / df.volume.rolling(3).sum().replace(0, np.nan)
    out["rise_1h"] = df.close / df.close.shift(12) - 1
    return out


def is_buy(f, surge=SURGE, pressure=PRESSURE_IN, rise=RISE):
    return bool(f.surge >= surge and f.pressure_30m >= pressure and f.rise_1h >= rise)


def exit_reason(f, peak, held_min, out=PRESSURE_OUT, trail=TRAIL, max_hold=MAX_HOLD_MIN, tp=None, entry=None):
    if not np.isnan(f.pressure_15m) and f.pressure_15m < out:
        return "buying faded"
    if f.close <= peak * (1 - trail):
        return f"fell {trail:.0%} from its high"
    if tp and entry and f.close >= entry * (1 + tp):
        return f"took profit at +{tp:.0%}"
    if held_min >= max_hold:
        return f"held {max_hold // 60}h" if max_hold >= 60 else f"held {max_hold}m"
    return None


def simulate(feat, fee=FEE, surge=SURGE, pressure=PRESSURE_IN, rise=RISE,
             out=PRESSURE_OUT, trail=TRAIL, max_hold=MAX_HOLD_MIN, tp=None):
    """Trades the rules would have made on one coin's features: buy and sell at the next candle's open.
    The same rules as the live scanner (is_buy / exit_reason), on arrays so a settings search is quick."""
    sg, p30, p15, r1 = (feat[c].to_numpy() for c in ("surge", "pressure_30m", "pressure_15m", "rise_1h"))
    close, high, opn, t = feat.close.to_numpy(), feat.high.to_numpy(), feat.open.to_numpy(), feat.index
    with np.errstate(invalid="ignore"):
        buy = (sg >= surge) & (p30 >= pressure) & (r1 >= rise)
    cand = np.flatnonzero(buy[:-1])
    trades, i, n, hold_bars = [], 0, len(feat), max_hold / 5
    for c in cand:
        if c < i:
            continue
        e = c + 1                                   # bought at this candle's open
        entry, peak = opn[e], opn[e]
        why, j = None, e
        while j < n - 1:
            peak = max(peak, high[j])
            if not np.isnan(p15[j]) and p15[j] < out:
                why = "buying faded"
            elif close[j] <= peak * (1 - trail):
                why = f"fell {trail:.0%} from its high"
            elif tp and close[j] >= entry * (1 + tp):
                why = f"took profit at +{tp:.0%}"
            elif j - e + 1 >= hold_bars:
                why = f"held {max_hold // 60}h" if max_hold >= 60 else f"held {max_hold}m"
            if why:
                break
            j += 1
        if not why:
            break                                   # still open at the end of the data
        x = opn[j + 1]
        gross = x / entry - 1
        trades.append({"entry_time": t[e], "exit_time": t[j + 1], "entry": entry, "exit": x, "gross": gross,
                       "net": (1 + gross) * (1 - fee) / (1 + fee) - 1, "why": why,
                       "minutes": (j + 1 - e) * 5})
        i = j + 1
    return trades


# -- live scanner (runs in the dashboard process) ------------------------------

class Scanner:
    """Sweeps every liquid Coinbase USD coin's 5m candles in the background and keeps:
    bubbles (one per coin, for the map), and paper trades opened and closed by the rules."""

    def __init__(self, store=None, lock=None, every=120, rate=4.0, max_coins=250):
        self.store, self.lock = store, lock or threading.Lock()
        self.every, self.rate, self.max_coins = every, rate, max_coins
        self.bubbles, self.updated, self.error = {}, None, None
        self.open = {}                       # coin -> {entry, time, peak}
        self.closed = []                     # newest last
        self._thread = None
        if store is not None:
            with self.lock:
                saved = store.get("pumps") or {}
            self.open, self.closed = saved.get("open", {}), saved.get("closed", [])

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="pump-scanner")
            self._thread.start()
        return self

    def _loop(self):
        while True:
            t0 = time.time()
            try:
                self.sweep()
                self.error = None
            except Exception as e:           # Coinbase down or rate-limited: keep the last map, try again
                self.error = str(e)
            time.sleep(max(10, self.every - (time.time() - t0)))

    def sweep(self, coins=None, fetch=candles, now=None):
        coins = list(coins if coins is not None else universe()[: self.max_coins])
        listed = {c["id"] for c in coins}
        for pid in self.open:                # a coin with an open paper trade stays watched until it's sold
            if pid not in listed:
                coins.append({"id": pid, "base": pid.split("-")[0], "change_24h": 0.0, "usd_24h": 0.0})
        for c in coins:
            try:
                feat = features(fetch(c["id"]))
            except Exception:
                continue
            if len(feat) < 2:
                continue
            f = feat.iloc[-2]                # the last closed candle (the last row is still forming)
            price = float(feat.close.iloc[-1])
            self._step(c["id"], f, price, now or time.time())
            self.bubbles[c["id"]] = self._bubble(c, f, price)
            if fetch is candles:
                time.sleep(1 / self.rate)
        self.updated = now or time.time()
        self._save()

    def _step(self, pid, f, price, now):
        pos = self.open.get(pid)
        if pos is None:
            if not any(np.isnan(v) for v in (f.surge, f.pressure_30m, f.rise_1h)) and is_buy(f):
                self.open[pid] = {"entry": price, "time": now, "peak": price}
            return
        pos["peak"] = max(pos["peak"], float(f.high), price)
        why = exit_reason(f, pos["peak"], (now - pos["time"]) / 60)
        if why:
            gross = price / pos["entry"] - 1
            self.closed.append({"coin": pid, "entry": pos["entry"], "exit": price, "entry_time": pos["time"],
                                "exit_time": now, "gross": gross, "net": (1 + gross) * (1 - FEE) / (1 + FEE) - 1,
                                "why": why})
            self.closed = self.closed[-200:]
            del self.open[pid]

    def _bubble(self, c, f, price):
        num = lambda v: None if v is None or np.isnan(v) else round(float(v), 4)
        pos = self.open.get(c["id"])
        return {"id": c["id"], "base": c["base"], "price": price, "change_24h": round(c["change_24h"], 4),
                "usd_24h": round(c["usd_24h"]), "rise_1h": num(f.rise_1h), "surge": num(f.surge),
                "pressure": num(f.pressure_30m), "pressure_15m": num(f.pressure_15m),
                "signal": "BUY" if pos else None,
                "pnl": round(price / pos["entry"] - 1, 4) if pos else None}

    def _save(self):
        if self.store is not None:
            with self.lock:
                self.store.set("pumps", {"open": self.open, "closed": self.closed})

    def report(self):
        recent = [t for t in self.closed if t["exit_time"] >= time.time() - 900]   # sold in the last 15 min
        sells = {t["coin"]: t for t in recent}
        bubbles = []
        for b in self.bubbles.values():
            b = dict(b)
            if not b["signal"] and b["id"] in sells:
                b["signal"], b["pnl"] = "SELL", round(sells[b["id"]]["net"], 4)
            bubbles.append(b)
        net = [t["net"] for t in self.closed]
        return {"updated": self.updated, "error": self.error, "fee": FEE, "bubbles": bubbles,
                "open": [{"coin": k, **v, "price": self.bubbles.get(k, {}).get("price")} for k, v in self.open.items()],
                "closed": self.closed[-50:][::-1],
                "stats": {"trades": len(net), "wins": sum(1 for x in net if x > 0),
                          "avg_net": float(np.mean(net)) if net else None,
                          "total_net": float(np.prod([1 + x for x in net]) - 1) if net else None},
                "rules": {"surge": SURGE, "pressure_in": PRESSURE_IN, "rise": RISE, "pressure_out": PRESSURE_OUT,
                          "trail": TRAIL, "max_hold_min": MAX_HOLD_MIN, "min_usd_24h": MIN_USD_24H}}
