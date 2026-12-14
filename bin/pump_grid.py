"""Search the pump-scanner settings (bot/pumps.py) on Coinbase history, then check the pick on later data.

The first part of the period chooses the settings; the last part (never seen while choosing) says whether
they still work. Fees are Coinbase's lowest-tier taker fee, 0.6% a side.

  python3 bin/pump_grid.py [days] [coins]
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bot import pumps  # noqa: E402
from pump_study import history  # noqa: E402

ENTRY = {"surge": (2, 3, 5), "pressure": (0.25, 0.4, 0.55), "rise": (0.02, 0.03, 0.05)}
EXIT = {"out": (0.0, -0.2, -0.4, -9), "trail": (0.03, 0.05, 0.08, 0.15), "max_hold": (60, 240, 720),
        "tp": (None, 0.05, 0.1)}


def score(trades):
    if len(trades) < 15:
        return None
    n = np.array([t["net"] for t in trades])
    return {"trades": len(n), "avg": n.mean(), "median": np.median(n), "win": (n > 0).mean(),
            "sum": n.sum(), "worst": n.min()}


def run(feats, fee=pumps.FEE, **kw):
    out = []
    for pid, f in feats.items():
        for t in pumps.simulate(f, fee=fee, **kw):
            t["coin"] = pid
            out.append(t)
    return out


def fmt(s):
    return (f"trades {s['trades']:4d}  win {100 * s['win']:3.0f}%  avg {100 * s['avg']:+5.2f}%  "
            f"median {100 * s['median']:+5.2f}%  sum {100 * s['sum']:+7.1f}%  worst {100 * s['worst']:+5.1f}%")


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    import requests
    stats = requests.get(pumps.API + "/products/stats", timeout=20).json()
    coins = []
    for c in pumps.universe(min_usd=0):
        s30 = stats.get(c["id"], {}).get("stats_30day", {})
        coins.append((float(s30.get("volume") or 0) * c["last"], c["id"]))
    coins = [pid for usd, pid in sorted(coins, reverse=True) if usd / 30 >= 250_000][:n]
    print(f"{len(coins)} coins, {days} days", flush=True)
    full = {}
    for i, pid in enumerate(coins):
        try:
            full[pid] = pumps.features(history(pid, days))
        except Exception as e:
            print("skip", pid, e, flush=True)
        if i % 25 == 24:
            print(f"  {i + 1} downloaded", flush=True)
    cut = max(f.index[-1] for f in full.values()) - pd.Timedelta(days=days // 3)
    train = {k: f[f.index < cut] for k, f in full.items()}
    test = {k: f[f.index >= cut - pd.Timedelta(days=1)] for k, f in full.items()}   # a day of warm-up
    print(f"choose on data before {cut:%b %d}, check on {cut:%b %d} onward\n", flush=True)

    # 1) entries, with a plain exit (hold 4h): is there any edge after the BUY at all?
    rows = []
    for vals in itertools.product(*ENTRY.values()):
        e = dict(zip(ENTRY, vals))
        s = score(run(train, **e, out=-9, trail=1, max_hold=240))
        if s:
            rows.append((s["avg"], e, s))
    rows.sort(key=lambda r: -r[0])
    print("Entries (exit: hold 4h, no other exit), best average first, choosing period:")
    for _, e, s in rows[:8]:
        print(f"  {e}  {fmt(s)}")
    # 2) exits, for the 4 best entries
    best = []
    for _, e, _ in rows[:4]:
        for vals in itertools.product(*EXIT.values()):
            x = dict(zip(EXIT, vals))
            s = score(run(train, **e, **x))
            if s:
                best.append((s["avg"], e, x, s))
    best.sort(key=lambda r: -r[0])
    print("\nBest entry + exit combinations, choosing period:")
    for _, e, x, s in best[:10]:
        print(f"  {e} {x}\n      {fmt(s)}")
    print("\nThe same top 10 on the later period they never saw:")
    for _, e, x, _ in best[:10]:
        s = score(run(test, **e, **x))
        print(f"  {e} {x}\n      {fmt(s) if s else 'fewer than 15 trades'}")
    print("\nCurrent defaults on both periods:")
    for name, d in (("choose", train), ("check", test)):
        s = score(run(d))
        print(f"  {name}: {fmt(s) if s else 'fewer than 15 trades'}")
    # robustness: average result of each exit setting across all entries' top-4 (not just the single best)
    df = pd.DataFrame([{**x, "tp": str(x["tp"]), "avg": a} for a, e, x, s in best])
    print("\nWhich exit settings help, averaged over the top entries (choosing period, avg net per trade):")
    for k in EXIT:
        print(" ", k, (df.groupby(k).avg.mean() * 100).round(2).to_dict())


if __name__ == "__main__":
    main()
