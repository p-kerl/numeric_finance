from datetime import datetime
import re
from pathlib import Path

import pandas as pd


DATA_DIR = '../data/option_prices'
TICKER = 'AAPL'

def find_newest(ticker: str, folder: str = DATA_DIR) -> Path:
    pattern = re.compile(rf"^{TICKER}_chain_(\d{{4}}-\d{{2}}-\d{{2}}_\d{{4}})\.csv$")
    matches = []

    for f in Path(DATA_DIR).iterdir():
        m = pattern.match(f.name)
        if m:
            ts = datetime.strptime(m.group(1), "%Y-%m-%d_%H%M")
            matches.append((ts, f))

    if not matches:
        raise FileNotFoundError(f"No file matching '{TICKER}_chain_*.csv' found")
    else:
        matches.sort(key=lambda x: x[0])
        newest_ts, newest = matches[-1]

    if len(matches) > 1:
        print(f"[WARN] {len(matches)} matching files found, using newest:"
              f"{newest.name} ({newest_ts:%Y-%m-%d %H:%M}"
              f"Skipped: {', '.join(f.name for _, f in matches[:-1])}")

    return newest

def filter_options_data(
        data: pd.DataFrame,
        type: str = 'both',
        min_open_interest: float = 10,
        max_spread_width: float = .5,
) -> pd.DataFrame:
    needed_cols = ['openInterest', 'bid', 'ask', 'strike', 'impliedVolatility', 'years_to_expiry', 'type']
    if any(x not in data.columns for x in needed_cols):
        raise ValueError('Please ensure the options data has correct column names')

    if type not in ['call', 'put', 'both']:
        raise ValueError('Type must be one of [call, put, both]')

    data['mid'] = (data['bid'] + data['ask']) / 2

    filtered_data = data.query(
        'openInterest >= @min_open_interest '
        'and bid > 0 '
        'and ask > bid '
        'and mid > .5 '
        'and (ask - bid)/mid <= @max_spread_width'
    )

    return filtered_data

def main():
    df = pd.read_csv(find_newest(TICKER))

    df = filter_options_data(df)

    print(df.head())

if __name__ == '__main__':
    main()

