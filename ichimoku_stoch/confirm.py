"""Refined rule (user feedback), 1m timeframe, 30 s expiry:
1. Both crosses happen (Tenkan/Kijun and %K/%D) in the same direction
   (same candle or within `window` candles).
2. Stochastic in the extreme zone at the cross: CALL only if %K < LOW,
   PUT only if %K > HIGH (oversold / overbought).
3. Confirmation: wait for the NEXT 1m candle to close in the signal direction
   (close > open for CALL, close < open for PUT).
4. Open the option at the close of the confirmation candle (+ click delay),
   settle 30 s later on 1-second prices.

Usage: python ichimoku_stoch/confirm.py K1S_DIR
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

from backtest import indicators, signals
from expiry30s import load_1s

EXPIRY_S = 30
DELAYS_S = [0, 2]
ZONES = [(20, 80), (30, 70), (50, 50), (None, None)]


def main(d):
    symbols = sorted({os.path.basename(f).split("-")[0] for f in glob.glob(os.path.join(d, "*.zip"))})
    rows = []
    for sym in symbols:
        s = load_1s(sym, d)
        grid = pd.date_range(s.index[0], s.index[-1], freq="1s")
        px = s["close"].reindex(grid).ffill().to_numpy()
        t0 = grid[0]
        m = s.resample("1min").agg({"high": "max", "low": "min", "close": "last"}).dropna()
        sec = (m.index - t0).total_seconds().astype(int).to_numpy()
        m["open"] = px[np.maximum(sec - 1, 0)]  # price just before the minute starts
        tk, kj, k, dd = indicators(m)
        close_sec = sec + 59
        o, c = m["open"].to_numpy(), m["close"].to_numpy()
        mid_date = m.index[0] + (m.index[-1] - m.index[0]) / 2
        half1 = np.asarray(m.index < mid_date)
        for reading in ("std", "fast"):
            for w in (0, 1):
                call, put = signals(tk, kj, k, dd, reading, w, False)
                for lo, hi in ZONES:
                    cz, pz = call.copy(), put.copy()
                    if lo is not None:
                        cz &= k < lo
                        pz &= k > hi
                    for confirm in (False, True):
                        if confirm:
                            # entry candle = next candle, which must close in the signal direction
                            c_ok = np.zeros(len(m), bool)
                            p_ok = np.zeros(len(m), bool)
                            c_ok[1:] = cz[:-1] & (c[1:] > o[1:])
                            p_ok[1:] = pz[:-1] & (c[1:] < o[1:])
                        else:
                            c_ok, p_ok = cz, pz
                        direction = np.where(c_ok, 1, np.where(p_ok, -1, 0))
                        for delay in DELAYS_S:
                            ent = close_sec + delay
                            ex = ent + EXPIRY_S
                            ok = (direction != 0) & (ex < len(px))
                            diff = direction[ok] * (px[ex[ok]] - px[ent[ok]])
                            h1 = half1[ok]
                            row = {"symbol": sym, "reading": reading, "window": w,
                                   "zone": "none" if lo is None else f"{lo}/{hi}",
                                   "confirm": confirm, "delay_s": delay}
                            for name, mask in (("all", np.ones(len(diff), bool)), ("h1", h1), ("h2", ~h1)):
                                dv = diff[mask]
                                W, L = (dv > 0).sum(), (dv < 0).sum()
                                p = W / (W + L) if W + L else np.nan
                                row[f"n_{name}"] = int(W + L)
                                row[f"win%_{name}"] = round(100 * p, 2)
                            p = row["win%_all"] / 100
                            row["±2se%"] = round(200 * np.sqrt(p * (1 - p) / row["n_all"]), 2) if row["n_all"] else np.nan
                            row["EV@85%"] = round(p * 0.85 - (1 - p), 3)
                            row["EV@92%"] = round(p * 0.92 - (1 - p), 3)
                            rows.append(row)
        print(f"{sym} done", file=sys.stderr)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_confirm.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
