"""Refined rule + trend filter, 1m timeframe, 30 s expiry.

Entry rule (see confirm.py): both crosses in the same direction, optional
Stochastic zone, optional confirmation candle. NEW: trade only with the trend.

Trend definitions (evaluated on the signal candle, no look-ahead):
  ema50     : close above EMA50 (1m) and EMA50 rising over the last 5 candles -> uptrend
  ema200    : same with EMA200 (1m)
  htf15     : 15-minute EMA20 (built from completed 15m candles) rising and the
              1m close above it -> uptrend
  cloud     : close above both Senkou Span A and B of the Ichimoku (5/2/4),
              spans shifted forward by Kijun period (2) -> uptrend
CALL only in an uptrend, PUT only in a downtrend.

Each setting is run on two independent 6-month periods; a real edge must show
up in both.

Usage: python ichimoku_stoch/trend.py IN_SAMPLE_1S_DIR OUT_OF_SAMPLE_1S_DIR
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
DELAY_S = 2
ZONES = [(None, None), (30, 70), (20, 80)]
TRENDS = ["none", "ema50", "ema200", "htf15", "cloud"]


def trend_masks(m):
    c = m["close"]
    out = {"none": (np.ones(len(m), bool), np.ones(len(m), bool))}
    for name, span in (("ema50", 50), ("ema200", 200)):
        e = c.ewm(span=span, adjust=False).mean()
        rising = e > e.shift(5)
        falling = e < e.shift(5)
        out[name] = ((c > e) & rising).to_numpy(), ((c < e) & falling).to_numpy()
    # higher timeframe: 15m EMA20 from completed 15m candles only
    c15 = c.resample("15min").last()
    e15 = c15.ewm(span=20, adjust=False).mean()
    up15 = (e15 > e15.shift(1))
    dn15 = (e15 < e15.shift(1))
    # a 15m candle labelled T is complete at T+15min -> shift labels forward
    e15_avail = e15.copy()
    e15_avail.index = e15_avail.index + pd.Timedelta(minutes=15)
    up15.index = e15_avail.index
    dn15.index = e15_avail.index
    e15_1m = e15_avail.reindex(m.index, method="ffill")
    up_1m = up15.reindex(m.index, method="ffill").fillna(False).astype(bool)
    dn_1m = dn15.reindex(m.index, method="ffill").fillna(False).astype(bool)
    out["htf15"] = ((c > e15_1m) & up_1m).to_numpy(), ((c < e15_1m) & dn_1m).to_numpy()
    # Ichimoku cloud with the user's settings (5/2/4), displaced by 2
    h, l = m["high"], m["low"]
    tenkan = (h.rolling(5).max() + l.rolling(5).min()) / 2
    kijun = (h.rolling(2).max() + l.rolling(2).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(2)
    span_b = ((h.rolling(4).max() + l.rolling(4).min()) / 2).shift(2)
    top = np.maximum(span_a, span_b)
    bot = np.minimum(span_a, span_b)
    out["cloud"] = (c > top).to_numpy(), (c < bot).to_numpy()
    return out


def run_period(d):
    rows = []
    for f_sym in sorted({os.path.basename(f).split("-")[0] for f in glob.glob(os.path.join(d, "*.zip"))}):
        s = load_1s(f_sym, d)
        grid = pd.date_range(s.index[0], s.index[-1], freq="1s")
        px = s["close"].reindex(grid).ffill().to_numpy()
        t0 = grid[0]
        m = s.resample("1min").agg({"high": "max", "low": "min", "close": "last"}).dropna()
        sec = (m.index - t0).total_seconds().astype(int).to_numpy()
        m["open"] = px[np.maximum(sec - 1, 0)]
        tk, kj, k, dd = indicators(m)
        tm = trend_masks(m)
        o, c = m["open"].to_numpy(), m["close"].to_numpy()
        close_sec = sec + 59
        for reading in ("std", "fast"):
            call0, put0 = signals(tk, kj, k, dd, reading, 0, False)
            for lo, hi in ZONES:
                cz, pz = call0.copy(), put0.copy()
                if lo is not None:
                    cz &= k < lo
                    pz &= k > hi
                for tr in TRENDS:
                    up, dn = tm[tr]
                    ct, pt = cz & up, pz & dn
                    for confirm in (False, True):
                        if confirm:
                            cc = np.zeros(len(m), bool)
                            pc = np.zeros(len(m), bool)
                            cc[1:] = ct[:-1] & (c[1:] > o[1:])
                            pc[1:] = pt[:-1] & (c[1:] < o[1:])
                        else:
                            cc, pc = ct, pt
                        direction = np.where(cc, 1, np.where(pc, -1, 0))
                        ent = close_sec + DELAY_S
                        ex = ent + EXPIRY_S
                        ok = (direction != 0) & (ex < len(px))
                        diff = direction[ok] * (px[ex[ok]] - px[ent[ok]])
                        W, L = int((diff > 0).sum()), int((diff < 0).sum())
                        rows.append({"symbol": f_sym, "reading": reading,
                                     "zone": "none" if lo is None else f"{lo}/{hi}",
                                     "trend": tr, "confirm": confirm, "n": W + L,
                                     "win%": 100 * W / (W + L) if W + L else np.nan})
        print(f"{d}: {f_sym} done", file=sys.stderr)
    return pd.DataFrame(rows)


def main(d_in, d_oos):
    a = run_period(d_in)
    b = run_period(d_oos)
    k = ["symbol", "reading", "zone", "trend", "confirm"]
    j = a.merge(b, on=k, suffixes=("_in", "_oos"))
    j["n_total"] = j["n_in"] + j["n_oos"]
    j["win%_total"] = (j["win%_in"] * j["n_in"] + j["win%_oos"] * j["n_oos"]) / j["n_total"]
    p = j["win%_total"] / 100
    j["±2se%"] = 200 * np.sqrt(p * (1 - p) / j["n_total"])
    j["EV@85%"] = p * 0.85 - (1 - p)
    j["EV@92%"] = p * 0.92 - (1 - p)
    j = j.round(3)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_trend.csv")
    j.to_csv(out, index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    print(j.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
