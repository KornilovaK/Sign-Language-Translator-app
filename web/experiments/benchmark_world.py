"""Measure CPU hand-world-landmark extraction on a video; save only numeric coordinates."""
import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('video', type=Path)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--width', type=int, default=480)
parser.add_argument('--mirror', action='store_true')
args = parser.parse_args()
if args.width < 1:
    parser.error('--width must be positive')

start = time.perf_counter()
landmarker = mp.tasks.vision.HandLandmarker.create_from_options(
    mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(Path(__file__).resolve().parents[1] / 'models/hand_landmarker.task')),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2))
capture = cv2.VideoCapture(str(args.video))
if not capture.isOpened():
    landmarker.close()
    raise SystemExit(f'Cannot open {args.video}')
fps = capture.get(cv2.CAP_PROP_FPS)
if not np.isfinite(fps) or fps <= 0:
    capture.release()
    landmarker.close()
    raise SystemExit('Missing or invalid video FPS; cannot assign frame timestamps')
width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
startup_seconds = time.perf_counter()-start
coordinates, mask, timestamps = [], [], []
start = time.perf_counter()
try:
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if args.mirror:
            frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (args.width, max(1, round(args.width*frame.shape[0]/frame.shape[1]))))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp = round(len(coordinates) * 1000 / fps)
        timestamp = max(timestamp, timestamps[-1] + 1) if timestamps else timestamp
        result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
        values = np.zeros((2, 21, 3), dtype=np.float32)
        present = np.zeros(2, dtype=np.bool_)
        for side, landmarks in zip(result.handedness, result.hand_world_landmarks):
            name = side[0].category_name
            if name not in ('Left', 'Right'):
                continue
            index = 0 if name == 'Left' else 1
            values[index] = [[p.x, p.y, p.z] for p in landmarks]
            present[index] = True
        coordinates.append(values)
        mask.append(present)
        timestamps.append(timestamp)
finally:
    capture.release()
    landmarker.close()
seconds = time.perf_counter()-start
if not coordinates:
    raise SystemExit('No frames read; no output written')
args.out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.out, world_xyz=np.stack(coordinates), present=np.stack(mask),
                    timestamp_ms=np.asarray(timestamps, dtype=np.int64), source_fps=fps,
                    mirrored=args.mirror, hand_order=np.array(['Left', 'Right']))
print(f'Video: {args.video.name}, {width}x{height}, {fps:.2f} fps')
print(f'Frames: {len(coordinates)}, with at least one hand: {sum(m.any() for m in mask)}')
print(f'Initialization: {startup_seconds:.2f} s; decode + resize + CPU inference: {seconds:.2f} s; '
      f'{len(coordinates)/seconds:.1f} frames/s')
print(f'Saved: {args.out} ({args.out.stat().st_size} bytes); '
      f'mirrored: {args.mirror}; slots: MediaPipe Left, Right')
