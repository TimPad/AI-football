"""Archive adapter: the caller supplies the original tracks and video in a private folder."""

from functools import lru_cache
from pathlib import Path

import polars as pl


@lru_cache(maxsize=1)
def base(game):
    return pl.read_parquet(Path('sources') / game / 'tracks.parquet')


def vid(game):
    return Path('sources') / game / 'match.mp4'
