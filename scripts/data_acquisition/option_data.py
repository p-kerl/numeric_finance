"""
Pull current option chain snapshots for US underlyings via yfinance.
One-off snapshot: all expiries, calls+puts, with bid/ask/last/IV/OI/volume,
plus spot price captured at the same instant. Saves one CSV per symbol.

Requirements: pip install yfinance pandas
"""

import time
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

# ---- config ---------------------------------------------------------
SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "JPM", "XOM", "JNJ", "KO", "CAT"]
OUTDIR = "../../data/option_prices/"
MIN_OI = 0
# ---------------------------------------------------------------------


def snapshot_symbol(sym: str) -> tuple[pd.DataFrame, float, str]:
    t = yf.Ticker(sym)

    # spot FIRST (same instant as the chain, roughly)
    spot = t.fast_info["last_price"]
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    frames = []
    for expiry in t.options:                     # all expiration dates
        try:
            ch = t.option_chain(expiry)
        except Exception as e:
            print(f"  {sym} {expiry}: FAILED ({e})")
            continue

        for kind, tbl in (("call", ch.calls), ("put", ch.puts)):
            df = tbl.copy()
            df["symbol"] = sym
            df["expiry"] = expiry
            df["type"] = kind
            df["spot_at_capture"] = spot
            df["captured_utc"] = ts
            frames.append(df)

    if not frames:
        raise RuntimeError(f"No chain data returned for {sym}")

    out = pd.concat(frames, ignore_index=True)

    # hygiene columns
    out["mid"] = (out["bid"] + out["ask"]) / 2
    out["rel_spread"] = (out["ask"] - out["bid"]) / out["mid"].replace(0, pd.NA)
    out["years_to_expiry"] = (
        pd.to_datetime(out["expiry"]) - pd.Timestamp(ts[:10])
    ).dt.days / 365.25

    if MIN_OI > 0:
        out = out[out["openInterest"] >= MIN_OI]

    return out, spot, ts


def main():
    all_syms = []
    for sym in SYMBOLS:
        print(f"Pulling {sym} ...")
        try:
            df, spot, ts = snapshot_symbol(sym)
        except Exception as e:
            print(f"  {sym}: SKIPPED ({e})")
            continue

        fname = f"{OUTDIR}/{sym}_chain_{ts[:10]}_{ts[11:13]}{ts[14:16]}.csv"
        df.to_csv(fname, index=False)
        n_liquid = ((df["volume"].fillna(0) > 0) | (df["openInterest"].fillna(0) > 0)).sum()
        print(f"  spot={spot:.2f}  contracts={len(df)}  liquid={n_liquid}  -> {fname}")
        all_syms.append(sym)

        time.sleep(1)   # be polite to the endpoint

    print(f"\nDone: {len(all_syms)}/{len(SYMBOLS)} symbols saved.")
    print("Note: quotes are ~15 min delayed; 'impliedVolatility' is Yahoo's"
          " Black-Scholes IV (spot-basis, handles American style by its own"
          " convention) — recompute IV yourself for calibration.")


if __name__ == "__main__":
    main()
