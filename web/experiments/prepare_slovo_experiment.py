"""Prepare a small signer-disjoint, reproducible Slovo experiment.

Only the mirror's train metadata is used. Original mirror test data is untouched.
Downloads and derived coordinates stay under web/data, which is gitignored.
"""
import argparse
import csv
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/slovo-experiment'
CSV = ROOT / 'data/slovo-video-pilot/train_filtered.csv'
REVISION = '6af3979cf9f3c35444bf93552378ef1863f0c884'
BASE = f'https://huggingface.co/datasets/zavman/rsl-top100-slovo/resolve/{REVISION}/videos/train'
# Candidate mapping only: original class indices have not been independently validated.
CLASS_IDS = {'я': 0, 'ты': 2, 'вы': 12, 'школа': 1}
# These videos were examined in an earlier feasibility check. Keep their signers
# in training, so neither validation nor test reuses previously inspected people.
PREVIOUSLY_EXAMINED = {
    'bf768330-c7aa-4a4c-a38b-d76c2ba68bb3',
    '82b2225c-58b0-4097-a2dc-9bed952134e9',
    '1c8f6162-0276-4b40-be89-1866c6788518',
    '29702c64-67ae-4eae-96a4-aa9da8535d8e',
}

def build_manifest():
    with CSV.open(encoding='utf-8', newline='') as file:
        rows = [r for r in csv.DictReader(file) if r['text'] in CLASS_IDS]
    ids = sorted({r['user_id'] for r in rows})
    observed_signers = {r['user_id'] for r in rows if r['attachment_id'] in PREVIOUSLY_EXAMINED}
    if len(rows) != 60 or len(ids) < 6:
        raise ValueError('Unexpected CSV selection; inspect metadata before continuing')
    best = None
    rng = random.Random(20261219)
    for _ in range(25000):
        perm = rng.sample(ids, len(ids))
        assignments = {u: ('train' if i < len(ids)-6 else 'val' if i < len(ids)-3 else 'test')
                       for i, u in enumerate(perm)}
        if any(assignments[u] != 'train' for u in observed_signers):
            continue
        counts = {(s, c): sum(assignments[r['user_id']] == s and r['text'] == c for r in rows)
                  for s in ('train', 'val', 'test') for c in CLASS_IDS}
        if any(counts[(s,c)] == 0 for s in ('train','val','test') for c in CLASS_IDS):
            continue
        # Balance both class coverage and roughly 60/20/20 samples; no model outputs involved.
        targets = {'train': 9, 'val': 3, 'test': 3}
        score = sum((counts[(s,c)] - targets[s]) ** 2 for s in targets for c in CLASS_IDS)
        if best is None or score < best[0]:
            best = (score, assignments, counts)
    if not best:
        raise ValueError('Cannot create signer-disjoint split covering all classes')
    _, assign, counts = best
    result = []
    for row in rows:
        result.append({'video_id': row['attachment_id'], 'signer_id': row['user_id'],
                       'label': row['text'], 'class_id': CLASS_IDS[row['text']],
                       'split': assign[row['user_id']], 'source_split': row['split'],
                       'url': f'{BASE}/{quote(row["text"],safe="")}/{row["attachment_id"]}.mp4'})
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / 'manifest.json'
    path.write_text(json.dumps({'source': BASE, 'revision': REVISION,
                                'label_mapping': 'tentative Android UI mapping; not independently verified',
                                'mirrored_input': True, 'seed': 20261219, 'samples': result},
                               ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for s in ('train','val','test'):
        print(s, {c: counts[(s,c)] for c in CLASS_IDS}, flush=True)
    print('signer counts', {s:len({r['signer_id'] for r in result if r['split']==s}) for s in ('train','val','test')},flush=True)
    return result

def download(record):
    path = DATA / 'videos' / (record['video_id'] + '.mp4')
    if path.exists() and path.stat().st_size > 1000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    for attempt in range(3):
        try:
            with urlopen(record['url'], timeout=35) as response, tmp.open('wb') as out:
                while chunk := response.read(1024*1024):
                    out.write(chunk)
            if tmp.stat().st_size < 1000:
                raise ValueError('Unexpectedly small video')
            tmp.replace(path)
            return path
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(1 + attempt)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    records = build_manifest()
    if not args.download:
        return
    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download, r): r for r in records}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:
                failures.append((futures[future]['video_id'], str(exc)))
            if i % 10 == 0 or i == len(futures):
                print(f'downloaded/processed {i}/{len(futures)}, errors {len(failures)}', flush=True)
    if failures:
        print('Download errors:', failures)
        raise SystemExit(1)
    print('All videos available locally; total bytes:', sum((DATA/'videos'/f'{r["video_id"]}.mp4').stat().st_size for r in records))

if __name__ == '__main__':
    main()
