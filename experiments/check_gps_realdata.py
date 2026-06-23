from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.gps import load_frames


RESULTS_ROOT = Path(
    os.environ.get("CALM_RESULTS_ROOT", str(ROOT / "results"))
)
TABLE_DIR = RESULTS_ROOT / "tables"


if __name__ == "__main__":
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for restrict in (False, True):
        rct, ehr, meta = load_frames(restrict_rct_to_ehr_sites=restrict)
        rows.append(meta)
        label = "EHR-site-restricted RCT" if restrict else "all-site RCT"
        print(f"{label}: raw_rct_n={meta['raw_rct_n']}, analysis_rct_n={meta['rct_n']}, ehr_n={meta['ehr_n']}")
        print("RCT site counts:")
        print(rct["site"].value_counts().sort_index().to_string())
        print("EHR site counts:")
        print(ehr["site"].value_counts().sort_index().to_string())
        print()

    out = TABLE_DIR / "realdata_gps_data_diagnostic.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")
