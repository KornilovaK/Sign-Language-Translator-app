"""Inspect metadata of a Slovo landmarks Parquet block without loading face data."""
import argparse
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

parser = argparse.ArgumentParser()
parser.add_argument('path', type=Path)
args = parser.parse_args()
parquet = pq.ParquetFile(args.path)
columns = ['gloss', 'signer_id', 'split', 'fps', 'num_frames_extracted',
           'extractor_name', 'extractor_version', 'normalization_version']
table = parquet.read(columns=columns)
rows = table.to_pylist()
print(f'Rows: {len(rows)}; distinct glosses: {len(set(r["gloss"] for r in rows))}; '
      f'distinct signers: {len(set(r["signer_id"] for r in rows))}')
for name in ('split', 'fps', 'extractor_name', 'extractor_version', 'normalization_version'):
    print(f'{name}: {dict(Counter(r[name] for r in rows))}')
counts = Counter(r['gloss'] for r in rows)
print('Examples per gloss, min/max:', min(counts.values()), max(counts.values()))
print('Schema:')
print(parquet.schema_arrow)
