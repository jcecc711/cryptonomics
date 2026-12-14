"""Do the pump-scanner rules (bot/pumps.py) make money on Coinbase, after fees?

Downloads 5m candles for the most-traded Coinbase USD coins (cached in data/pump_cache) and replays
the rules: buy at the next candle's open after a BUY, sell at the next open after a SELL.

  python3 bin/pump_study.py [days] [coins]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bot import pumps  # noqa: E402

CACHE = Path(__file__).resolve().parents[1] / "data" / "pump_cache"


def history(pid, days):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{pid}_{days}.pkl"
    if f.exists() and time.time() - f.stat().st_mtime < 6 * 3600:
        return pd.read_pickle(f)
    end = int(time.time()) // 300 * 300
    start = end - days * 86400
    parts, t = [], start
    while t < end:
        e = min(end, t + 299 * 300)
        for attempt in range(4):
            try:
                parts.append(pumps.candles(pid, t, e))
                break
            except Exception:
                time.sleep(1 + attempt * 2)
        time.sleep(0.15)
        t = e
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    df.to_pickle(f)
    return df


def summarize(name, trades):
    if not trades:
        print(f"{name:42s} no trades")
        return
    t = pd.DataFrame(trades)
    g, n = t.gross, t.net
    print(f"{name:42s} trades {len(t):4d}  win {100 * (n > 0).mean():4.0f}%  avg gross {100 * g.mean():+5.2f}%  "
          f"avg net {100 * n.mean():+5.2f}%  median net {100 * n.median():+5.2f}%  "
          f"hold {t.minutes.median():4.0f}m  coins {t.coin.nunique()}")


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    # choose coins by 30-day volume, not today's, so today's pumps don't pick the sample
    import requests
    stats = requests.get(pumps.API + "/products/stats", timeout=20).json()
    coins = []
    for c in pumps.universe(min_usd=0):
        s30 = stats.get(c["id"], {}).get("stats_30day", {})
        coins.append((float(s30.get("volume") or 0) * c["last"], c["id"]))
    coins = [pid for usd, pid in sorted(coins, reverse=True) if usd / 30 >= pumps.MIN_USD_24H][:n]
    print(f"{len(coins)} coins, {days} days of 5m candles", flush=True)
    feats = {}
    for i, pid in enumerate(coins):
        try:
            feats[pid] = pumps.features(history(pid, days))
        except Exception as e:
            print("skip", pid, e)
        if i % 20 == 19:
            print(f"  {i + 1} downloaded", flush=True)

    def run(name, fee=pumps.FEE, **kw):
        out = []
        for pid, f in feats.items():
            for t in pumps.simulate(f, fee=fee, **kw):
                t["coin"] = pid
                out.append(t)
        summarize(name, out)
        return out

    print("\nDefault rules (surge 3x, pressure 0.35, +3% in 1h; out: 15m pressure < 0, 4% trail, 4h)")
    base = run("taker fees 0.6%/side (Coinbase, low tier)")
    run("fees 0.4%/side (Coinbase maker / higher tier)", fee=0.004)
    run("fees 0.1%/side (Binance-like)", fee=0.001)
    run("no fees", fee=0.0)
    print("\nVariations (0.6%/side):")
    run("stronger surge 5x", surge=5)
    run("rise 5%", rise=0.05)
    run("pressure 0.5", pressure=0.5)
    run("exit: pressure < -0.2", out=-0.2)
    run("exit: trail 8%, no pressure exit", out=-2, trail=0.08)
    run("exit: hold 1h only (no other exit)", out=-2, trail=1, max_hold=60)
    run("exit: hold 4h only", out=-2, trail=1, max_hold=240)
    if base:
        t = pd.DataFrame(base)
        print("\nWhy the default sold:", t.why.value_counts().to_dict())
        print("Best 5:", t.nlargest(5, "net")[["coin", "entry_time", "net"]].to_string(index=False))
        print("Worst 5:", t.nsmallest(5, "net")[["coin", "entry_time", "net"]].to_string(index=False))
    # what a coin does after a BUY, regardless of exits: the edge before any exit rule
    fw = {12: [], 48: []}
    for f in feats.values():
        sig = (f.surge >= pumps.SURGE) & (f.pressure_30m >= pumps.PRESSURE_IN) & (f.rise_1h >= pumps.RISE)
        opn = f.open.shift(-1)
        for h in fw:
            r = (f.close.shift(-h) / opn - 1)[sig].dropna()
            fw[h] += list(r)
    for h, r in fw.items():
        print(f"After a BUY signal, {h * 5 // 60}h later: avg {100 * np.mean(r):+.2f}%, median {100 * np.median(r):+.2f}%, "
              f"up {100 * np.mean(np.array(r) > 0):.0f}% of {len(r)} signal candles")


if __name__ == "__main__":
    main()
