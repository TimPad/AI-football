"""Compatibility entry point. Production processing lives in aifootball.processor.opponents."""

import argparse
from pathlib import Path

from aifootball.processor.opponents import (
    Samples,
    ShirtReader,
    analyse,
    digest,
    extract,
    features,
    inputs,
    keysets,
    private_path,
    process,
    read,
    visible_tracks,
    write_private,
)

__all__ = [
    'Samples',
    'ShirtReader',
    'analyse',
    'digest',
    'extract',
    'features',
    'inputs',
    'keysets',
    'process',
    'read',
    'visible_tracks',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = private_path(args.out)
    write_private(out, process(read(args.config)))


if __name__ == '__main__':
    main()
