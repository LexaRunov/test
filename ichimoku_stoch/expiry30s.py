"""Ichimoku (5/2/4) + Stochastic (12/2/2) crossover on 1-minute candles,
binary option with 30-second expiry.

Signals are computed on 1m candles (built from Binance 1s klines). The option
is opened at the close of the signal candle (+ an optional click delay) and
settled 30 s later, using 1-second close prices.

Usage: python ichimoku_stoch/expiry30s.py K1S_DIR
K1S_DIR: Binance monthly 1s kline zips SYMBOL-1s-YYYY-MM.zip.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

from backtest import indicators, signals

EXPIRY_S = 30
DELAYS_S = [0, 2]
PAYOUTS = [0.80, 0.85, 0.92]


def load_1s(symbol, d):
    parts = []
    for f in sorted(glob.glob(os.path.join(d, f"{symbol}-1s-*.zip"))):
        parts.append(pd.read_csv(f, header=None, usecols=[0, 2, 3, 4], names=["t", "high", "low", "close"]))
    df = pd.concat(parts, ignore_index=True)
    unit = "us" if df["t"].iloc[0] > 1e14 else "ms"
    df.index = pd.to_datetime(df["t"], unit=unit)
    df = df.drop(columns="t").sort_index()
    df = df[~df.index.duplicated()]
    return df


def main(d):
    symbols = sorted({os.path.basename(f).split("-")[0] for f in glob.glob(os.path.join(d, "*.zip"))})
    rows = []
    for sym in symbols:
        s = load_1s(sym, d)
        # 1-second close on a complete grid (seconds without trades keep last price)
        grid = pd.date_range(s.index[0], s.index[-1], freq="1s")
        px = s["close"].reindex(grid).ffill().to_numpy()
        t0 = grid[0]
        m = s.resample("1min").agg({"high": "max", "low": "min", "close": "last"}).dropna()
        m["open"] = np.nan
        mid_date = m.index[0] + (m.index[-1] - m.index[0]) / 2
        tk, kj, k, dd = indicators(m)
        # index (in px) of the second that closes each minute candle
        close_sec = ((m.index - t0).total_seconds().astype(int) + 59).to_numpy()
        print(f"{sym}: {m.index[0]} .. {m.index[-1]}, {len(m):,} minutes", file=sys.stderr)
        variants = [(r, w, z) for r in ("std", "fast") for w in (0, 1, 2) for z in (False, True)]
        variants.append(("baseline_call", -1, False))
        for reading, w, zone in variants:
            if reading == "baseline_call":
                call = np.ones(len(m), bool)
                put = np.zeros(len(m), bool)
            else:
                call, put = signals(tk, kj, k, dd, reading, w, zone)
            direction = np.where(call, 1, np.where(put, -1, 0))
            for delay in DELAYS_S:
                ent = close_sec + delay
                ex = ent + EXPIRY_S
                ok = (direction != 0) & (ex < len(px))
                diff = direction[ok] * (px[ex[ok]] - px[ent[ok]])
                first = (m.index < mid_date)[ok]
                for period, mask in (("all", np.ones(len(diff), bool)), ("1st half", first), ("2nd half", ~first)):
                    dv = diff[mask]
                    W, L = int((dv > 0).sum()), int((dv < 0).sum())
                    n = W + L
                    p = W / n if n else np.nan
                    row = {"symbol": sym, "period": period, "reading": reading, "window": w, "zone": zone,
                           "delay_s": delay, "trades": n, "ties": int((dv == 0).sum()), "win%": 100 * p,
                           "±2se%": 200 * np.sqrt(p * (1 - p) / n) if n else np.nan}
                    for pay in PAYOUTS:
                        row[f"EV@{int(pay * 100)}%"] = p * pay - (1 - p)
                    rows.append(row)
    res = pd.DataFrame(rows).round(3)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_1m_30s.csv")
    res.to_csv(out, index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    a = res[res.period == "all"]
    print(a.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
