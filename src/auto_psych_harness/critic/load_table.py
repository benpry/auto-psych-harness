"""Load a critic workspace table exactly as the harness passes it to ``test_statistic``.

``prepare_critic_workspace`` copies this file into the critic's workspace as ``load_table.py``
and writes ``data/schema.json``: for the visible table and for the replicates, each column's
pandas dtype and, for a column of NumPy arrays, the arrays' dtype. JSON alone loses both
(pandas turns digit strings such as ``"1000"`` into integers, and arrays come back as lists),
so a statistic tried on a plain ``pd.read_json`` table can behave and time differently when
scored. Standalone: it needs only numpy and pandas, never the harness.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_table(path: str | Path) -> pd.DataFrame:
    """The table at ``path`` (``data/visible.jsonl`` or ``data/replicates/rep_*.jsonl``) with
    the harness's column order, dtypes and NumPy array values."""
    path = Path(path)
    is_replicate = path.parent.name == "replicates"
    data_dir = path.parent.parent if is_replicate else path.parent
    schema = json.loads((data_dir / "schema.json").read_text(encoding="utf-8"))
    columns = schema["replicates" if is_replicate else "visible"]
    df = pd.read_json(path, orient="records", lines=True, dtype=False)
    for column, spec in columns.items():
        if spec["array"] is not None:
            df[column] = [None if v is None else np.asarray(v, dtype=spec["array"]) for v in df[column]]
        elif str(df[column].dtype) != spec["dtype"]:
            df[column] = df[column].astype(spec["dtype"])
    return df[list(columns)]
