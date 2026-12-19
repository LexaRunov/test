"""Backtest: Ichimoku (5/2/4) + Stochastic (12/2/2, SMA) crossover for
binary options (Pocket Option style: "up or down after N candles").

Rule from the user: buy or sell when BOTH indicators cross.
  * Ichimoku cross: Tenkan-sen (period 5) crosses Kijun-sen (period 2).
    Senkou Span B (4) does not take part in a cross.
    NB: with these settings Kijun (2) is FASTER than Tenkan (5), so it is not
    obvious which cross is "bullish". Both readings are tested:
      std : CALL when Tenkan crosses ABOVE Kijun   (classic reading)
      fast: CALL when Kijun  crosses ABOVE Tenkan  (fast line over slow line)
  * Stochastic cross: %K crosses %D. CALL when %K crosses above %D.
  * "Both crossed": the two crosses in the same direction happen on the same
    candle (w=0) or within 1-2 candles of each other (w=1, w=2).
  * Optional filter "zone": CALL only if %K < 50 at the signal, PUT only if > 50
    (crossing from the oversold / overbought side).
Trade: enter at the close of the signal candle, outcome = close after E candles
vs entry close. Equal price = refund (excluded). Win rate is compared with the
break-even of a binary option: p* = 1 / (1 + payout).

Usage: python ichimoku_stoch/backtest.py KLINES_DIR
KLINES_DIR: Binance monthly kline zips SYMBOL-1m-YYYY-MM.zip.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

TIMEFRAMES = ["1min", "5min"]
EXPIRIES = [1, 2, 3, 5]  # in candles
WINDOWS = [0, 1, 2]
PAYOUTS = [0.80, 0.85, 0.92]
COLS = ["open_time", "open", "high", "low", "close", "volume"]


def load(symbol, kdir):
    parts = []
    for f in sorted(glob.glob(os.path.join(kdir, f"{symbol}-1m-*.zip"))):
        df = pd.read_csv(f, header=None, usecols=range(6), names=COLS)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    unit = "us" if df["open_time"].iloc[0] > 1e14 else "ms"
    df.index = pd.to_datetime(df["open_time"], unit=unit)
    return df[["open", "high", "low", "close"]].astype(float).sort_index()


def resample(df, tf):
    if tf == "1min":
        return df
    return df.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def indicators(df):
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(5).max() + l.rolling(5).min()) / 2
    kijun = (h.rolling(2).max() + l.rolling(2).min()) / 2
    hh, ll = h.rolling(12).max(), l.rolling(12).min()
    raw_k = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    k = raw_k.rolling(2).mean()
    d = k.rolling(2).mean()
    return tenkan.to_numpy(), kijun.to_numpy(), k.to_numpy(), d.to_numpy()


def cross_up(a, b):
    out = np.zeros(len(a), bool)
    out[1:] = (a[:-1] <= b[:-1]) & (a[1:] > b[1:])
    return out


def recent(x, w):
    """True if x happened at this candle or within the previous w candles."""
    if w == 0:
        return x
    s = pd.Series(x.astype(int)).rolling(w + 1, min_periods=1).max().to_numpy()
    return s > 0


def signals(tenkan, kijun, k, d, reading, w, zone):
    if reading == "std":
        i_up, i_dn = cross_up(tenkan, kijun), cross_up(kijun, tenkan)
    else:
        i_up, i_dn = cross_up(kijun, tenkan), cross_up(tenkan, kijun)
    s_up, s_dn = cross_up(k, d), cross_up(d, k)
    # signal on the candle where the second of the two crosses happens
    call = (i_up & recent(s_up, w)) | (s_up & recent(i_up, w))
    put = (i_dn & recent(s_dn, w)) | (s_dn & recent(i_dn, w))
    if zone:
        call &= k < 50
        put &= k > 50
    both = call & put
    call &= ~both
    put &= ~both
    return call, put


def evaluate(close, call, put, e):
    fut = np.roll(close, -e)
    valid = np.arange(len(close)) < len(close) - e
    diff = fut - close
    res = []
    for m, sgn in ((call, 1), (put, -1)):
        m = m & valid
        res.append(sgn * diff[m])
    r = np.concatenate(res)
    wins, losses = (r > 0).sum(), (r < 0).sum()
    return wins, losses, int((r == 0).sum())


def main(kdir):
    symbols = sorted({os.path.basename(f).split("-")[0] for f in glob.glob(os.path.join(kdir, "*.zip"))})
    rows = []
    for sym in symbols:
        raw = load(sym, kdir)
        mid_date = raw.index[0] + (raw.index[-1] - raw.index[0]) / 2
        for tf in TIMEFRAMES:
            df = resample(raw, tf)
            for half, part in (("all", df), ("1st half", df[df.index < mid_date]), ("2nd half", df[df.index >= mid_date])):
                t, kj, k, d = indicators(part)
                close = part["close"].to_numpy()
                variants = [(r, w, z) for r in ("std", "fast") for w in WINDOWS for z in (False, True)]
                for reading, w, zone in variants:
                    call, put = signals(t, kj, k, d, reading, w, zone)
                    for e in EXPIRIES:
                        wins, losses, ties = evaluate(close, call, put, e)
                        n = wins + losses
                        p = wins / n if n else np.nan
                        row = {"symbol": sym, "tf": tf, "period": half, "reading": reading, "window": w,
                               "zone": zone, "expiry": e, "trades": n, "ties": ties,
                               "win%": 100 * p, "±2se%": 200 * np.sqrt(p * (1 - p) / n) if n else np.nan}
                        for pay in PAYOUTS:
                            row[f"EV@{int(pay * 100)}%"] = p * pay - (1 - p)  # per $1 staked
                        rows.append(row)
                # baseline: every candle, always CALL
                for e in EXPIRIES:
                    allc = np.ones(len(close), bool)
                    wins, losses, ties = evaluate(close, allc, np.zeros_like(allc), e)
                    n = wins + losses
                    p = wins / n
                    rows.append({"symbol": sym, "tf": tf, "period": half, "reading": "baseline_call", "window": -1,
                                 "zone": False, "expiry": e, "trades": n, "ties": ties, "win%": 100 * p,
                                 "±2se%": 200 * np.sqrt(p * (1 - p) / n),
                                 **{f"EV@{int(pay * 100)}%": p * pay - (1 - p) for pay in PAYOUTS}})
        print(f"{sym}: {raw.index[0]} .. {raw.index[-1]}, {len(raw):,} 1m candles", file=sys.stderr)
    res = pd.DataFrame(rows).round(3)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.csv")
    res.to_csv(out, index=False)
    print(f"saved {out}, {len(res)} rows", file=sys.stderr)
    return res


if __name__ == "__main__":
    main(sys.argv[1])
