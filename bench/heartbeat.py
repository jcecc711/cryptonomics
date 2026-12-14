"""Learn Joe's swing labels on BTC 4h, 2021 -> now.

Labels: the hindsight-best long/cash path with a 3% charge per switch (ideal()), which reproduces his dots
in Aug-Dec 2026 (B 08-01 / S 09-03 / B 09-16 / S 09-23 / B 12-05). About 48 trades a year.
Rules (bench/dots.py families on 4h: DI length x buffer, price vs EMA/MA with a band, MA crosses) are
scored on 2021-2023 by how many labelled buys/sells they hit within 3 days (precision x recall), and the
best ones are then checked on 2024-2026, unseen: dot hits and money (BTC stack, worst drop, trades/yr).

Findings (Dec 2026): best dot matchers (price vs EMA8/13/MA20 with a 2% band) catch ~80% of the labelled
dots in 2021-23 and 57-78% in 2024-now, but end at ~1.0x the BTC of holding with -50..-60% drops; DI 38 on 4h
catches ~55% yet made 2.04x / 1.39x with -39% / -37%. Swings of 8-15% leave nothing after a few % of lag on each
side plus costs; the money is in the long runs.

    python bench/heartbeat.py
"""
import numpy as np
import pandas as pd

from data import resample
from dots import states
from short_hedge import hourly
from structure import simulate

PEN, TOL = 0.03, pd.Timedelta(days=3)
TRAIN, TEST = ("2021-01-01", "2023-12-31"), ("2024-01-01", None)


def ideal(close, pen):
    r = np.log(close).diff().fillna(0).to_numpy()
    n = len(r)
    V, B = np.zeros((n, 2)), np.zeros((n, 2), int)
    V[0] = [0, -pen]
    for i in range(1, n):
        for s in (0, 1):
            stay, sw = V[i - 1, s] + (r[i] if s else 0), V[i - 1, 1 - s] - pen + (r[i] if s else 0)
            V[i, s], B[i, s] = (stay, s) if stay >= sw else (sw, 1 - s)
    st, s = np.zeros(n, int), int(V[-1, 1] > V[-1, 0])
    for i in range(n - 1, -1, -1):
        st[i], s = s, B[i, s]
    return st.astype(bool)


def events(idx, st):
    ch = np.flatnonzero(st[1:] != st[:-1]) + 1
    return [("B" if st[i] else "S", idx[i]) for i in ch]


def match(rule_ev, label_ev, a, b):
    inw = lambda e: [x for x in e if x[1] >= pd.Timestamp(a) and (b is None or x[1] <= pd.Timestamp(b))]
    R, L = inw(rule_ev), inw(label_ev)
    hit = sum(any(k == k2 and abs(t - t2) <= TOL for k2, t2 in R) for k, t in L)
    good = sum(any(k == k2 and abs(t - t2) <= TOL for k2, t2 in L) for k, t in R)
    rec, prec = hit / max(len(L), 1), good / max(len(R), 1)
    return rec, prec, len(R), len(L)


def main():
    h1 = hourly()
    df = resample(h1, "4h").loc["2016-01-01":].iloc[:-1]
    lab = ideal(df.close.loc["2021-01-01":], PEN)
    lab_ev = events(df.loc["2021-01-01":].index, lab)
    price = resample(h1, "1D").close
    rows = []
    for name, st in states(df).items():
        if st is None:
            continue
        ev = events(df.index[1:], st[:-1])         # acted on at the next candle's open
        r1, p1, n1, l1 = match(ev, lab_ev, *TRAIN)
        r2, p2, n2, l2 = match(ev, lab_ev, *TEST)
        rows.append(dict(rule=name, f_train=2 * r1 * p1 / max(r1 + p1, 1e-9), hit_train=r1, prec_train=p1,
                         f_test=2 * r2 * p2 / max(r2 + p2, 1e-9), hit_test=r2, prec_test=p2, st=st))
    t = pd.DataFrame(rows).sort_values("f_train", ascending=False)
    out = []
    base = {"rule": "DI 38 gap 0"}
    for _, r in pd.concat([t.head(12), t[t.rule == "DI 38 gap 0"]]).iterrows():
        eq, tr = simulate(df, r.st, ~r.st)
        e = eq.resample("1D").last().ffill()
        row = dict(rule=r.rule, **{k: f"{100 * r[k]:.0f}%" for k in ("hit_train", "prec_train", "hit_test", "prec_test")})
        for a, b, lab_ in (TRAIN + ("2021-23",), TEST + ("2024-now",)):
            w, p = e.loc[a:b] / e.loc[a:b].iloc[0], price.loc[a:b] / price.loc[a:b].iloc[0]
            yrs = (w.index[-1] - w.index[0]).days / 365.25
            n = ((tr.entry >= w.index[0]) & (tr.entry <= w.index[-1])).sum()
            row[lab_] = f"{w.iloc[-1] / p.iloc[-1]:.2f}x {100 * (w / w.cummax() - 1).min():.0f}% {n / yrs:.0f}/yr"
        out.append(row)
    st = lab
    eq, tr = simulate(df.loc["2021-01-01":], st, ~st)
    pd.set_option("display.width", 250)
    print(f"labels: {len(lab_ev)} buys+sells since 2021; perfect hindsight would make "
          f"{eq.iloc[-1]:.0f}x the money (only for scale)")
    print("hit = share of your labelled dots the rule caught within 3 days; prec = share of the rule's trades that were on a dot")
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
