from datetime import datetime
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from numeric_finance import HestonSpec
from numeric_finance import Calibration

DATA_DIR = '../data/option_prices'
TICKER = 'NVDA'

RISKFREE = .045

def find_newest(ticker: str, folder: str = DATA_DIR) -> Path:
    pattern = re.compile(rf"^{ticker}_chain_(\d{{4}}-\d{{2}}-\d{{2}}_\d{{4}})\.csv$")
    matches = []

    for f in Path(folder).iterdir():
        m = pattern.match(f.name)
        if m:
            ts = datetime.strptime(m.group(1), "%Y-%m-%d_%H%M")
            matches.append((ts, f))

    if not matches:
        raise FileNotFoundError(f"No file matching '{ticker}_chain_*.csv' found")
    else:
        matches.sort(key=lambda x: x[0])
        newest_ts, newest = matches[-1]

    if len(matches) > 1:
        print(f"[WARN] {len(matches)} matching files found, using newest:"
              f"{newest.name} ({newest_ts:%Y-%m-%d %H:%M}"
              f"Skipped: {', '.join(f.name for _, f in matches[:-1])}")

    return newest

def _quote_is_recent(last_trade_dates: pd.Series, max_age_days: float) -> pd.Series:
    """True where the last trade date is within max_age_days of the newest
    quote in the chain (the chain's own clock, robust to weekend captures)."""
    ltt = pd.to_datetime(last_trade_dates, utc=True, errors='coerce')
    chain_time = ltt.max()
    return (chain_time - ltt).dt.total_seconds() <= max_age_days * 86400


def _log_filter_survival(before: pd.DataFrame, after: pd.DataFrame, spot: float) -> None:
    n0 = len(before)
    n1 = len(after)
    print(f"[FILTER] {n0} quotes in, {n1} survive ({n1 / n0:.0%})")
    per_expiry = after.groupby(['years_to_expiry', 'type']).size().unstack(fill_value=0)
    print(per_expiry)

def filter_options_data(
        data: pd.DataFrame,
        spot: float,
        riskfree: float = 0.0,
        type: str = 'both',
        min_open_interest: float = 10,
        max_spread_width: float = .5,
        min_years_to_expiry: float = 10 / 365,
        max_quote_age_days: float = 1.0,
) -> pd.DataFrame:
    needed_cols = ['openInterest', 'bid', 'ask', 'strike', 'impliedVolatility',
                   'years_to_expiry', 'type', 'lastTradeDate']
    if any(x not in data.columns for x in needed_cols):
        raise ValueError('Please ensure the options data has correct column names')

    if type not in ['call', 'put', 'both']:
        raise ValueError('Type must be one of [call, put, both]')

    data['mid'] = (data['bid'] + data['ask']) / 2

    # --- Static-arbitrage guard: mid must exceed discounted intrinsic. ---------
    # Below-intrinsic mids are stale marks (quotes predating a spot move);
    # forward-discounted intrinsic allows a little positive time value slack
    # around ATM without admitting crossed data.
    disc_strikes = data['strike'] * np.exp(-riskfree * data['years_to_expiry'])
    data['intrinsic'] = np.where(
        data['type'] == 'call',
        np.maximum(spot - disc_strikes, 0),
        np.maximum(disc_strikes - spot, 0),
    )
    data['staleness_ok'] = _quote_is_recent(data['lastTradeDate'], max_quote_age_days)

    filtered_data = data.query(
        'openInterest >= @min_open_interest '
        'and bid > 0 '
        'and ask > bid '
        'and mid > .5 '
        'and (ask - bid)/mid <= @max_spread_width '
        'and years_to_expiry >= @min_years_to_expiry '
        'and intrinsic < mid '          # strictly above intrinsic: requires positive time value
        'and staleness_ok'
    )

    # Report survival per stage so the sample composition is visible.
    _log_filter_survival(data, filtered_data, spot)

    return filtered_data

def main():
    df = pd.read_csv(find_newest(TICKER))

    spot = df['spot_at_capture'].iloc[0]
    df = filter_options_data(df, spot=spot, riskfree=RISKFREE)

    initial_spec = HestonSpec()



    try:
        start_time = datetime.now()
        plain_price_fitted_spec = Calibration.calibrate_riskneutral(
            specification=initial_spec,
            starting_price=df['spot_at_capture'].iloc[0],
            riskfree=RISKFREE,
            strikes=df['strike'].to_numpy(),
            maturities=df['years_to_expiry'].to_numpy(),
            mid_prices=df['mid'].to_numpy(),
            call_bools=df['type'].to_numpy() == 'call',
            implied_vols=df['impliedVolatility'].to_numpy(),
            scheme='plain_price'
        )

        end_time = datetime.now()

        print("\n Plain price: \n")
        print(plain_price_fitted_spec)
        print(f"Calibration time: {end_time - start_time}")
    except:
        print("Plain price calibration failed.")

    try:
        start_time = datetime.now()
        iv_fitted_spec = Calibration.calibrate_riskneutral(
            specification=initial_spec,
            starting_price=df['spot_at_capture'].iloc[0],
            riskfree=RISKFREE,
            strikes=df['strike'].to_numpy(),
            maturities=df['years_to_expiry'].to_numpy(),
            mid_prices=df['mid'].to_numpy(),
            call_bools=df['type'].to_numpy() == 'call',
            implied_vols=df['impliedVolatility'].to_numpy(),
            scheme='implied_vol'
        )
        end_time = datetime.now()

        print("\n Implied Volatility (YF IVs): \n")
        print(iv_fitted_spec)
        print(f"Calibration time: {end_time - start_time}")
    except:
        print("Implied volatility calibration failed.")

    try:
        start_time = datetime.now()
        iv_fitted_spec = Calibration.calibrate_riskneutral(
            specification=initial_spec,
            starting_price=df['spot_at_capture'].iloc[0],
            riskfree=RISKFREE,
            strikes=df['strike'].to_numpy(),
            maturities=df['years_to_expiry'].to_numpy(),
            mid_prices=df['mid'].to_numpy(),
            call_bools=df['type'].to_numpy() == 'call',
            implied_vols=None,
            scheme='implied_vol'
        )
        end_time = datetime.now()

        print("\n Implied Volatility (generated IVs): \n")
        print(iv_fitted_spec)
        print(f"Calibration time: {end_time - start_time}")
    except:
        print("Implied volatility calibration failed.")

    try:
        start_time = datetime.now()
        vega_fitted_spec = Calibration.calibrate_riskneutral(
            specification=initial_spec,
            starting_price=df['spot_at_capture'].iloc[0],
            riskfree=RISKFREE,
            strikes=df['strike'].to_numpy(),
            maturities=df['years_to_expiry'].to_numpy(),
            mid_prices=df['mid'].to_numpy(),
            call_bools=df['type'].to_numpy() == 'call',
            implied_vols=df['impliedVolatility'].to_numpy(),
            scheme='vega_linearized'
        )
        end_time = datetime.now()

        print("\n Vega Linearized (YF IVs): \n")
        print(vega_fitted_spec)
        print(f"Calibration time: {end_time - start_time}")
    except:
        print("Vega linearized calibration failed")

    try:
        start_time = datetime.now()
        vega_fitted_spec = Calibration.calibrate_riskneutral(
            specification=initial_spec,
            starting_price=df['spot_at_capture'].iloc[0],
            riskfree=RISKFREE,
            strikes=df['strike'].to_numpy(),
            maturities=df['years_to_expiry'].to_numpy(),
            mid_prices=df['mid'].to_numpy(),
            call_bools=df['type'].to_numpy() == 'call',
            implied_vols=None,
            scheme='vega_linearized'
        )
        end_time = datetime.now()

        print("\n Vega Linearized (Generated IVs): \n")
        print(vega_fitted_spec)
        print(f"Calibration time: {end_time - start_time}")
    except:
        print("Vega linearized calibration failed")

if __name__ == '__main__':
    main()

