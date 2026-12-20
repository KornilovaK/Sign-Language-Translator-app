"""Attach frame geometry to existing train rows without touching split identities."""
import json
from pathlib import Path
import numpy as np


def export(features, prepared):
    ratios = {}
    for path in sorted(features.glob('*/*.npz')):
        with np.load(path, allow_pickle=False) as data:
            for uid, w, h in zip(data['video_id'].tolist(), data['width'], data['height'], strict=True):
                if uid in ratios or w <= 0 or h <= 0:
                    raise ValueError(uid)
                ratios[uid] = float(w) / float(h)
    rows = json.loads((prepared / 'train.json').read_bytes())
    values = {row['video_id']: ratios[row['video_id']] for row in rows}
    (prepared / 'train_aspects.json').write_text(json.dumps(values, sort_keys=True), encoding='utf8')


if __name__ == '__main__':
    from preprocessing.slovo_data import DATA, OUT
    export(DATA / 'features', OUT)
