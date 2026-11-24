"""Backtest: "price wanders away after a spread blowout, returns to the blowout
price, then goes to the opposite side".

Formalisation
-------------
1. Blowout event as in backtest.py: spread jumps from <= 2 ticks to >= K ticks.
   Reference level P0 = mid price at the blowout quote.
2. Excursion: within MAX_WAIT_S after the blowout the mid moves away from P0 by
   at least X bps. The side of that move is `side` (+1 up, -1 down).
3. Return: after the excursion the mid comes back to P0 (crosses or touches it),
   still within MAX_WAIT_S of the blowout.
4. Entry at the return moment in the direction OPPOSITE to the excursion
   (wandered up and came back -> SHORT), market order after LATENCY_MS.
5. Outcomes:
   * p_opp: probability that, after the return, the mid reaches P0 - side*X
     (the opposite side, same distance) before P0 + side*X (back to the
     excursion side), within BARRIER_S. 50 % = coin flip.
   * barrier trade: take profit / stop loss at the same X bps, exit by market,
     taker fees both sides; timeout at BARRIER_S.
   * fixed holds: exit after H seconds.
Control: the same procedure started from random moments (P0 = mid at a random
quote) instead of blowouts. If blowout levels are special, their numbers must
differ from the control.

Usage: python spread_impulse/retest.py DATA_DIR
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

from backtest import TAKER_FEE_BPS, apply_cooldown, find_signals, infer_tick, load_day, quote_at

K_LIST = [10, 20, 50]
X_LIST_BPS = [5, 10, 20]
MAX_WAIT_S = 600
BARRIER_S = 600
LATENCY_MS = 50
HOLDS_S = [30, 120, 600]
N_RANDOM_PER_DAY = 4000
ENTRY_COOLDOWN_MS = 1000
RNG = np.random.default_rng(1)


def scan(ts, bid, ask, mid, start_idx, x_bps):
    """For each start index find excursion+return. Returns list of
    (entry_quote_idx, direction, p0)."""
    out = []
    n = len(ts)
    for s in start_idx:
        t0 = ts[s]
        end = np.searchsorted(ts, t0 + MAX_WAIT_S * 1000, side="right")
        if end >= n:  # need full window inside the day
            continue
        p0 = mid[s]
        dev = (mid[s + 1:end] - p0) / p0 * 1e4
        far = np.nonzero(np.abs(dev) >= x_bps)[0]
        if len(far) == 0:
            continue
        a = far[0]
        side = 1 if dev[a] > 0 else -1
        back = np.nonzero(side * dev[a + 1:] <= 0)[0]
        if len(back) == 0:
            continue
        b = s + 1 + a + 1 + back[0]
        out.append((b, -side, p0))
    return out


def outcomes(ts, bid, ask, mid, entries, x_bps):
    rows = []
    n = len(ts)
    last_t = -10**18
    for b, d, p0 in entries:
        tb = ts[b]
        if tb - last_t < ENTRY_COOLDOWN_MS:
            continue
        last_t = tb
        e = quote_at(ts, tb + LATENCY_MS)
        end = np.searchsorted(ts, ts[e] + BARRIER_S * 1000, side="right")
        if end >= n or e >= n - 1:
            continue
        entry = ask[e] if d > 0 else bid[e]
        r = {}
        # probability of reaching the opposite side first (mid barriers around P0)
        dev = (mid[b:end] - p0) / p0 * 1e4 * d  # positive = towards "opposite side"
        win = np.nonzero(dev >= x_bps)[0]
        lose = np.nonzero(dev <= -x_bps)[0]
        wi = win[0] if len(win) else np.inf
        li = lose[0] if len(lose) else np.inf
        r["opp_first"] = float(wi < li) if (wi != np.inf or li != np.inf) else np.nan
        # barrier trade around executed entry price
        exitp = np.where(d > 0, bid[e:end], ask[e:end])
        pnl_path = d * (exitp - entry) / entry * 1e4
        tp = np.nonzero(pnl_path >= x_bps)[0]
        sl = np.nonzero(pnl_path <= -x_bps)[0]
        ti = tp[0] if len(tp) else np.inf
        si = sl[0] if len(sl) else np.inf
        k = min(ti, si)
        k = len(pnl_path) - 1 if k == np.inf else int(k)
        r["barrier_net"] = pnl_path[k] - 2 * TAKER_FEE_BPS
        for h in HOLDS_S:
            x = quote_at(ts, ts[e] + h * 1000)
            ex = bid[x] if d > 0 else ask[x]
            r[f"hold{h}_net"] = d * (ex - entry) / entry * 1e4 - 2 * TAKER_FEE_BPS
            r[f"hold{h}_mid"] = d * (mid[x] - mid[b]) / mid[b] * 1e4
        rows.append(r)
    return rows


def main(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "*.zip")))
    acc = {}
    for f in files:
        sym = os.path.basename(f).split("-")[0]
        ts, bid, ask = load_day(f)
        tick = infer_tick(bid, ask)
        mid = (bid + ask) / 2
        print(os.path.basename(f), file=sys.stderr)
        starts = {}
        for k in K_LIST:
            idx, kind, direction = find_signals(bid, ask, tick, k)
            starts[f"K{k}"] = idx[apply_cooldown(ts[idx])]
        starts["random"] = np.sort(RNG.integers(1, len(ts) - 1, N_RANDOM_PER_DAY))
        for name, st in starts.items():
            for x in X_LIST_BPS:
                ent = scan(ts, bid, ask, mid, st, x)
                acc.setdefault((sym, name, x), []).extend(outcomes(ts, bid, ask, mid, ent, x))

    rows = []
    for (sym, name, x), lst in sorted(acc.items()):
        if not lst:
            continue
        df = pd.DataFrame(lst)
        of = df["opp_first"].dropna()
        p = of.mean()
        se = np.sqrt(p * (1 - p) / max(len(of), 1))
        r = {"symbol": sym, "start": name, "X_bps": x, "n": len(df),
             "p_opp%": 100 * p, "±2se%": 200 * se,
             "barrier_net": df["barrier_net"].mean()}
        for h in HOLDS_S:
            r[f"mid{h}s"] = df[f"hold{h}_mid"].mean()
            r[f"net{h}s"] = df[f"hold{h}_net"].mean()
        rows.append(r)
    res = pd.DataFrame(rows).round(2)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    print(res.to_string(index=False))
    res.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "retest_results.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
