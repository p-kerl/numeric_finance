from datetime import datetime
import re
from pathlib import Path

import pandas as pd


DATA_DIR = "../data/option_prices"
TICKER = "AAPL"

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

df = pd.read_csv(newest)

print(df.head())