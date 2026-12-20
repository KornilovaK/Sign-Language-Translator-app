"""Exploratory check on the original demo clips, not a quality benchmark."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
from demo.app import Session

parser = argparse.ArgumentParser()
parser.add_argument('--mirror', action='store_true')
args = parser.parse_args()
video_dir = Path(__file__).resolve().parents[1].parent / 'android/hands/src/main/res/raw'
for path in sorted(video_dir.glob('*.mp4')):
    session = Session()
    cap = cv2.VideoCapture(str(path))
    frames = hands = 0
    predictions = Counter()
    start = time.monotonic()
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if args.mirror:
                image = cv2.flip(image, 1)
            height, width = image.shape[:2]
            image = cv2.resize(image, (480, max(1, int(height * 480 / width))))
            ok, jpeg = cv2.imencode('.jpg', image)
            if not ok:
                continue
            result = session.process(jpeg.tobytes())
            frames += 1
            hands += bool(result['hands'])
            if result['prediction']:
                predictions[result['prediction']['label']] += 1
    finally:
        cap.release()
        session.close()
    print(json.dumps({'video': path.name, 'frames': frames, 'frames_with_hands': hands,
                      'predictions': dict(predictions), 'processing_seconds': round(time.monotonic()-start, 2)}, ensure_ascii=False), flush=True)
