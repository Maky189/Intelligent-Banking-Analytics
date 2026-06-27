"""
download_data.py - fetch the 8 PKDD'99 / Berka tables into data/raw/.

The raw tables (notably trans.asc, ~66 MB) are NOT committed to the repository.
Run this once after cloning:

    python src/download_data.py
"""
from __future__ import annotations

import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.abspath(os.path.join(HERE, "..", "data", "raw"))
os.makedirs(RAW, exist_ok=True)

# Public mirror of the Berka / PKDD'99 Discovery Challenge dataset.
BASE = "https://raw.githubusercontent.com/jlacko/berka-dataset/master"
TABLES = ["account", "card", "client", "disp", "district", "loan", "order", "trans"]


def main():
    for name in TABLES:
        dest = os.path.join(RAW, f"{name}.asc")
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"  [skip] {name}.asc already present")
            continue
        url = f"{BASE}/{name}.asc"
        print(f"  [get ] {name}.asc ...", end="", flush=True)
        urllib.request.urlretrieve(url, dest)
        print(f" {os.path.getsize(dest)//1024} KB")
    print("Done. Now run:  python src/data_prep.py")


if __name__ == "__main__":
    main()
