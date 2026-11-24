"""Backtest: "enter with the big player when the bid/ask spread blows out".

Idea being tested
-----------------
Wait for a moment when the best ask and best bid suddenly move apart (an
impulse widening of the spread). Interpret it as a large player pushing money
in, and open a position in the same direction.

Formalisation
-------------
* Data: Binance USD-M futures bookTicker dumps (every change of best bid/ask,
  ms timestamps) from data.binance.vision.
* Spread is measured in ticks. "Normal" spread = <= NORMAL_TICKS.
* Signal: the previous quote had a normal spread and the current one has a
  spread >= K ticks (sudden jump, not a slow drift).
* Direction = which side moved:
    - ask jumped up, bid did not fall  -> aggressive buyer swept the asks -> LONG
    - bid fell, ask did not rise       -> aggressive seller swept the bids -> SHORT
    - both sides moved away            -> liquidity withdrawal, direction = sign
      of mid change (reported separately)
* Execution: market order after LATENCY ms (long buys at ask, short sells at
  bid), exit with a market order HOLD seconds later. Taker fee per side.
* Also reported: the "pure prediction" mid-to-mid move from the signal quote,
  with zero latency and no spread / fees. If even this is ~0 the signal has no
  directional information at all.
* Baseline: the same trade at random moments.

Usage: python spread_impulse/backtest.py DATA_DIR
DATA_DIR holds files named SYMBOL-YYYY-MM-DD.zip (raw bookTicker zips).
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

NORMAL_TICKS = 2
K_LIST = [5, 10, 20, 50]
LATENCIES_MS = [0, 50, 250]
HOLDS_S = [1, 5, 30, 120]
TAKER_FEE_BPS = 5.0  # 0.05 % per side, Binance futures VIP0 taker
COOLDOWN_MS = 1000
RNG = np.random.default_rng(0)


def load_day(path: str):
    df = pd.read_csv(
        path,
        usecols=["best_bid_price", "best_ask_price", "transaction_time"],
        dtype={"best_bid_price": "float64", "best_ask_price": "float64", "transaction_time": "int64"},
    )
    df = df.sort_values("transaction_time", kind="stable")
    # keep last quote per millisecond
    df = df.drop_duplicates("transaction_time", keep="last")
    return (
        df["transaction_time"].to_numpy(),
        df["best_bid_price"].to_numpy(),
        df["best_ask_price"].to_numpy(),
    )


def infer_tick(bid, ask):
    sp = ask - bid
    return float(np.round(np.min(sp[sp > 0]), 10))


def find_signals(bid, ask, tick, k):
    st = np.round((ask - bid) / tick).astype(np.int64)
    prev = st[:-1]
    cur = st[1:]
    idx = np.nonzero((prev <= NORMAL_TICKS) & (cur >= k))[0] + 1
    d_ask = ask[idx] - ask[idx - 1]
    d_bid = bid[idx] - bid[idx - 1]
    kind = np.full(idx.shape, "withdraw", dtype=object)
    kind[(d_ask > 0) & (d_bid >= 0)] = "buy_sweep"
    kind[(d_bid < 0) & (d_ask <= 0)] = "sell_sweep"
    dmid = (ask[idx] + bid[idx] - ask[idx - 1] - bid[idx - 1]) / 2
    direction = np.sign(dmid).astype(int)
    direction[kind == "buy_sweep"] = 1
    direction[kind == "sell_sweep"] = -1
    return idx, kind, direction


def apply_cooldown(ts_sig):
    keep = []
    last = -10**18
    for i, t in enumerate(ts_sig):
        if t - last >= COOLDOWN_MS:
            keep.append(i)
            last = t
    return np.array(keep, dtype=np.int64)


def quote_at(ts, t):
    """index of the last quote with timestamp <= t (state of the book at t)."""
    return np.searchsorted(ts, t, side="right") - 1


def evaluate(ts, bid, ask, sig_idx, direction):
    """Returns dict of arrays of PnL in bps for each (latency, hold)."""
    mid = (bid + ask) / 2
    t0 = ts[sig_idx]
    out = {}
    for hold in HOLDS_S:
        # pure prediction: mid at signal -> mid after hold
        j = quote_at(ts, t0 + hold * 1000)
        ok = j < len(ts) - 1
        pure = direction * (mid[j] - mid[sig_idx]) / mid[sig_idx] * 1e4
        out[("pure", hold)] = pure[ok]
        for lat in LATENCIES_MS:
            e = quote_at(ts, t0 + lat)
            x = quote_at(ts, t0 + lat + hold * 1000)
            ok = x < len(ts) - 1
            entry = np.where(direction > 0, ask[e], bid[e])
            exit_ = np.where(direction > 0, bid[x], ask[x])
            gross = direction * (exit_ - entry) / entry * 1e4
            out[(lat, hold)] = (gross - 2 * TAKER_FEE_BPS)[ok]
            out[("gross", lat, hold)] = gross[ok]
    return out


def main(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "*.zip")))
    symbols = sorted({os.path.basename(f).split("-")[0] for f in files})
    rows = []
    for sym in symbols:
        acc = {}  # (k, kind) -> list of dicts
        base_acc = []
        sweep_size = {}
        for f in sorted(glob.glob(os.path.join(data_dir, f"{sym}-*.zip"))):
            ts, bid, ask = load_day(f)
            tick = infer_tick(bid, ask)
            print(f"{os.path.basename(f)}: {len(ts):,} quotes, tick={tick}", file=sys.stderr)
            for k in K_LIST:
                idx, kind, direction = find_signals(bid, ask, tick, k)
                keep = apply_cooldown(ts[idx])
                idx, kind, direction = idx[keep], kind[keep], direction[keep]
                for kd in ["buy_sweep", "sell_sweep", "withdraw", "ALL"]:
                    m = np.ones(len(idx), bool) if kd == "ALL" else (kind == kd)
                    m &= direction != 0
                    if m.sum() == 0:
                        continue
                    acc.setdefault((k, kd), []).append(evaluate(ts, bid, ask, idx[m], direction[m]))
                    if kd == "ALL":
                        sp_bps = (ask[idx[m]] - bid[idx[m]]) / bid[idx[m]] * 1e4
                        sweep_size.setdefault(k, []).append(sp_bps)
            # random baseline
            n = 5000
            ridx = RNG.integers(1, len(ts) - 1, n)
            rdir = RNG.choice([-1, 1], n)
            base_acc.append(evaluate(ts, bid, ask, ridx, rdir))

        def merge(lst):
            keys = lst[0].keys()
            return {kk: np.concatenate([d[kk] for d in lst]) for kk in keys}

        groups = {key: merge(v) for key, v in acc.items()}
        groups[("random", "baseline")] = merge(base_acc)
        for (k, kd), res in groups.items():
            for hold in HOLDS_S:
                pure = res[("pure", hold)]
                r = {
                    "symbol": sym, "K_ticks": k, "type": kd, "hold_s": hold,
                    "n": len(pure),
                    "pure_mid_bps": pure.mean(),
                    "pure_hit%": (pure > 0).mean() * 100,
                }
                for lat in LATENCIES_MS:
                    r[f"gross_lat{lat}"] = res[("gross", lat, hold)].mean()
                    r[f"net_lat{lat}"] = res[(lat, hold)].mean()
                rows.append(r)
        for k, v in sweep_size.items():
            v = np.concatenate(v)
            print(f"{sym} K={k}: median spread at signal {np.median(v):.2f} bps, n={len(v)}", file=sys.stderr)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    res = res.round(2)
    print(res.to_string(index=False))
    res.to_csv(os.path.join(os.path.dirname(__file__), "results.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
