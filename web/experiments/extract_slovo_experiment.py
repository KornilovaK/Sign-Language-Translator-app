"""Extract 20-frame world-landmark inputs for the local, signer-split pilot."""
import hashlib
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/slovo-experiment'
manifest = json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/hand_landmarker.task')),
    running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2)
output = DATA/'features'
output.mkdir(parents=True, exist_ok=True)
report = []
start_time = time.monotonic()
for index, row in enumerate(manifest['samples'], 1):
    filename = row['video_id']
    video = DATA/'videos'/f'{filename}.mp4'
    target = output/f'{filename}.npz'
    if not video.exists():
        raise SystemExit(f'Missing video: {video}')
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f'Cannot decode: {video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        raise SystemExit(f'Invalid fps: {video}')
    seq, seen, frame_count, timestamps = [], [], 0, []
    try:
        # New tracker for each clip so temporal state cannot leak between recordings.
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                image = cv2.flip(image, 1)  # matches current original-model webcam path
                h, w = image.shape[:2]
                image = cv2.resize(image, (480, max(1, round(480*h/w))))
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                timestamp = max(round(frame_count*1000/fps), timestamps[-1]+1 if timestamps else 0)
                timestamps.append(timestamp)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=image), timestamp)
                values = np.zeros((2,21,3), dtype=np.float32)
                present = np.zeros(2, dtype=np.bool_)
                for side, hand in zip(result.handedness, result.hand_world_landmarks):
                    name = side[0].category_name
                    if name not in ('Left', 'Right'):
                        continue
                    j = 0 if name == 'Left' else 1
                    values[j] = [[p.x,p.y,p.z] for p in hand]
                    present[j] = True
                seq.append(values)
                seen.append(present)
                frame_count += 1
    finally:
        cap.release()
    if not seq:
        raise SystemExit(f'No frames: {video}')
    frames = np.stack(seq)
    mask = np.stack(seen)
    valid = frames[mask.any(axis=1)]
    status = 'ok' if len(valid) >= 20 else 'insufficient_detected_frames'
    if status == 'ok':
        selected = np.linspace(0,len(valid)-1,20).round().astype(int)
        features = valid[selected].reshape(20,126).astype(np.float32)
        np.savez_compressed(target, x=features, world_xyz=frames, present=mask,
                            timestamps_ms=np.asarray(timestamps,dtype=np.int64),
                            fps=fps, mirrored=True, source_sha256=hashlib.sha256(video.read_bytes()).hexdigest())
    else:
        target.unlink(missing_ok=True)
    report.append({'video_id':filename, 'split':row['split'], 'label':row['label'],
                   'total_frames':frame_count,'detected_frames':len(valid),'status':status})
    if index % 10 == 0 or index == len(manifest['samples']):
        print(f'extracted {index}/{len(manifest["samples"])}; skipped {sum(x["status"] != "ok" for x in report)}; {time.monotonic()-start_time:.1f}s', flush=True)
(DATA/'extraction-report.json').write_text(json.dumps({'records':report},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
