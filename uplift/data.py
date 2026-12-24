"""Get the data, check it is the same file, and split it once."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"
SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
ROWS = 13_979_592
SEED = 7
FEATURES = [f"f{i}" for i in range(12)]
SHARES = {"fit": 0.5, "choose": 0.2, "closed": 0.3}


def download(folder: Path) -> Path:
    path = folder / "criteo-uplift-v2.1.csv.gz"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    with path.open("rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != SHA256:
        raise ValueError(f"{path} is not the file this study used")
    return path


def split(rows: int, seed: int = SEED) -> np.ndarray:
    """One part name per row. It depends only on the row count and the seed, never on the data."""
    draw = np.random.default_rng(seed).random(rows)
    edges = np.cumsum(list(SHARES.values()))
    return np.array(list(SHARES))[np.searchsorted(edges[:-1], draw, side="right")]


def load(folder: Path, limit: int | None = None) -> pd.DataFrame:
    """The whole file, or a random slice for a rehearsal. The file is sorted, so its first rows all got the ad."""
    kinds = {f: "float32" for f in FEATURES} | {"treatment": "int8", "conversion": "int8", "visit": "int8"}
    parts, seen = [], 0
    for chunk in pd.read_csv(download(folder), usecols=list(kinds), dtype=kinds, chunksize=1_000_000):
        seen += len(chunk)
        parts.append(chunk if limit is None else chunk.sample(frac=limit / ROWS, random_state=SEED))
    if seen != ROWS:
        raise ValueError(f"expected {ROWS:,} rows, got {seen:,}")
    df = pd.concat(parts, ignore_index=True)
    df["part"] = pd.Categorical(split(len(df)))
    return df
