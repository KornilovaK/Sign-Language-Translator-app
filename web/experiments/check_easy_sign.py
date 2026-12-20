"""Sanity check on demo videos using ai-forever/easy_sign S3D, not a benchmark."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
labels = {}
for line in (ROOT / 'models/easy_sign_labels.txt').read_text(encoding='utf-8').splitlines():
    index, label = line.split('\t', 1)
    labels[int(index)] = label
options = ort.SessionOptions()
options.intra_op_num_threads = 4
model = ort.InferenceSession(str(ROOT / 'models/easy_sign_S3D.onnx'), sess_options=options,
                             providers=['CPUExecutionProvider'])
for path in sorted((ROOT.parent / 'android/hands/src/main/res/raw').glob('*.mp4')):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (224, 224)))
    cap.release()
    if not frames:
        continue
    indices = np.linspace(0, len(frames)-1, 32).astype(int)
    clip = (np.stack([frames[i] for i in indices]).astype(np.float32) / 255).transpose(3, 0, 1, 2)[None]
    start = time.monotonic()
    scores = model.run(None, {model.get_inputs()[0].name: clip})[0][0]
    top = np.argsort(scores)[-3:][::-1]
    print(json.dumps({'video': path.name, 'top3': [labels.get(int(i), str(i)) for i in top],
                      'inference_seconds': round(time.monotonic()-start, 3)}, ensure_ascii=False), flush=True)
