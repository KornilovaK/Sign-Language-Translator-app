"""Local experiment: modern hand landmarks and the original gesture classifier."""
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import uuid

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "android/hands/src/main/ml/model.tflite"
LANDMARKER = ROOT / "models/hand_landmarker.task"
EASY_MODEL = ROOT / "models/easy_sign_S3D.onnx"
EASY_LABELS = ROOT / "models/easy_sign_labels.txt"
LABELS = ["Я", "в школе", "ты / тебя / с тобой", "Привет", "дела", "До свидания", "зовут", "Как", "люблю", "нет", "Здравствуйте", "Можно", "Вы / Вас / с Вами", "Познакомиться", "где", "учишься / учитесь"]
app = FastAPI()
app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')
sessions = {}
sessions_lock = threading.Lock()

class Session:
    def __init__(self, model_name='original', swap_hands=False):
        self.model_name = model_name
        self.swap_hands = swap_hands
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2)
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.interpreter = Interpreter(model_path=str(MODEL), num_threads=2)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        if list(self.input['shape']) != [1, 20, 126] or list(self.output['shape']) != [1, 16]:
            raise RuntimeError('Unexpected gesture model input or output shape')
        self.frames = []
        self.missing = 0
        self.since_prediction = 0
        self.timestamp = 0
        self.last_used = time.monotonic()
        self.lock = threading.Lock()
        self.executor = None
        self.future = None
        if model_name == 'easy':
            if not EASY_MODEL.is_file() or not EASY_LABELS.is_file():
                self.landmarker.close()
                raise RuntimeError('Отсутствует модель easy_sign или список меток')
            options = ort.SessionOptions()
            options.intra_op_num_threads = 3
            self.easy_model = ort.InferenceSession(str(EASY_MODEL), sess_options=options, providers=['CPUExecutionProvider'])
            self.easy_labels = {}
            for line in EASY_LABELS.read_text(encoding='utf-8').splitlines():
                index, label = line.split('\t', 1)
                self.easy_labels[int(index)] = label
            self.video_frames = deque(maxlen=32)
            self.video_count = 0
            self.executor = ThreadPoolExecutor(max_workers=1)

    def close(self):
        if self.executor:
            self.executor.shutdown(wait=True, cancel_futures=True)
        self.landmarker.close()

    def predict_easy(self, frames):
        clip = (np.stack(frames).astype(np.float32) / 255).transpose(3, 0, 1, 2)[None]
        scores = self.easy_model.run(None, {self.easy_model.get_inputs()[0].name: clip})[0][0]
        scores = np.exp(scores - np.max(scores))
        scores /= scores.sum()
        indices = [int(i) for i in np.argsort(scores)[::-1] if self.easy_labels.get(int(i)) not in (None, 'no')][:3]
        if not indices or self.easy_labels.get(int(np.argmax(scores))) == 'no':
            return None
        i = indices[0]
        return {'label': self.easy_labels[i], 'score': float(scores[i]), 'index': i,
                'alternatives': [{'label': self.easy_labels[j], 'score': float(scores[j])} for j in indices]}

    def collect_video(self, image):
        prediction = None
        if self.future and self.future.done():
            prediction = self.future.result()
            self.future = None
        # easy_sign's published OpenCV example passes BGR frames resized to 224x224.
        self.video_frames.append(cv2.resize(image, (224, 224)))
        self.video_count += 1
        if len(self.video_frames) == 32 and self.future is None and self.video_count >= 10:
            self.future = self.executor.submit(self.predict_easy, list(self.video_frames))
            self.video_count = 0
        return prediction

    def process(self, encoded):
        with self.lock:
            self.last_used = time.monotonic()
            image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise HTTPException(400, 'Не удалось прочитать кадр')
            easy_prediction = self.collect_video(image) if self.model_name == 'easy' else None
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.timestamp = max(self.timestamp + 1, int(time.monotonic() * 1000))
            result = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.timestamp)
            if not result.hand_world_landmarks:
                self.missing += 1
                if self.missing >= 5:
                    self.frames.clear()
                    self.since_prediction = 0
                return {'hands': 0, 'progress': len(self.video_frames) if self.model_name == 'easy' else len(self.frames),
                        'window': 32 if self.model_name == 'easy' else 20,
                        'prediction': easy_prediction, 'landmarks': []}
            self.missing = 0
            values = np.zeros(126, dtype=np.float32)
            detected = []
            for hand, world, image_landmarks in zip(result.handedness, result.hand_world_landmarks, result.hand_landmarks):
                # Android front-camera code maps the MediaPipe Left label to the first 63 values.
                side = hand[0].category_name
                start = 0 if side == 'Left' else 63
                if self.swap_hands:
                    start = 63 - start
                values[start:start + 63] = np.asarray([[p.x, p.y, p.z] for p in world], dtype=np.float32).reshape(-1)
                detected.append({'side': side, 'points': [[p.x, p.y] for p in image_landmarks]})
            self.frames.append(values)
            if len(self.frames) > 20:
                self.frames.pop(0)
            self.since_prediction += 1
            prediction = None
            if self.model_name == 'original' and len(self.frames) == 20 and self.since_prediction >= 5:
                data = np.stack(self.frames)[None, :, :].astype(self.input['dtype'])
                self.interpreter.set_tensor(self.input['index'], data)
                self.interpreter.invoke()
                scores = self.interpreter.get_tensor(self.output['index'])[0]
                index = int(np.argmax(scores))
                ranked = np.argsort(scores)[-3:][::-1]
                prediction = {'label': LABELS[index], 'score': float(scores[index]), 'index': index,
                              'alternatives': [{'label': LABELS[int(i)], 'score': float(scores[i])} for i in ranked]}
                self.since_prediction = 0
            return {'hands': len(detected), 'progress': len(self.video_frames) if self.model_name == 'easy' else len(self.frames),
                    'window': 32 if self.model_name == 'easy' else 20,
                    'prediction': easy_prediction if self.model_name == 'easy' else prediction, 'landmarks': detected}

@app.get('/')
def index():
    return FileResponse(ROOT / 'static/index.html')

@app.get('/api/health')
def health():
    return {'gesture_model': MODEL.is_file(), 'hand_landmarker': LANDMARKER.is_file()}

@app.post('/api/session')
def start_session(model: str = 'original', swap_hands: bool = False):
    if model not in ('easy', 'original', 'slovo_compare', 'slovo_world'):
        raise HTTPException(400, 'Неизвестная модель')
    if not MODEL.is_file() or not LANDMARKER.is_file():
        raise HTTPException(503, 'Не найдены файлы моделей. См. web/README.md')
    with sessions_lock:
        for key, session in list(sessions.items()):
            if time.monotonic() - session.last_used > 300:
                session.close()
                del sessions[key]
        key = uuid.uuid4().hex
        try:
            if model in ('slovo_compare', 'slovo_world'):
                from demo.live_slovo import LiveSession
                sessions[key] = LiveSession(include_body=model=='slovo_compare')
            else:
                sessions[key] = Session(model, swap_hands=swap_hands)
        except Exception as exc:
            raise HTTPException(503, f'Не удалось загрузить модель: {exc}') from exc
    return {'id': key}

@app.post('/api/session/{key}/capture/{action}')
def capture(key: str, action: str):
    with sessions_lock:
        session = sessions.get(key)
    if session is None:
        raise HTTPException(404, 'Сессия закончилась. Запустите камеру заново.')
    if not hasattr(session, 'begin') or action not in ('begin', 'finish'):
        raise HTTPException(400, 'Запись жеста недоступна для этой модели')
    return session.begin() if action == 'begin' else session.finish()

@app.post('/api/frame/{key}')
async def frame(key: str, request: Request, auto: bool = False):
    data = await request.body()
    if not data or len(data) > 2_000_000:
        raise HTTPException(413, 'Кадр пустой или слишком большой')
    with sessions_lock:
        session = sessions.get(key)
    if session is None:
        raise HTTPException(404, 'Сессия закончилась. Запустите камеру заново.')
    return session.process(data, auto=auto) if hasattr(session, 'begin') else session.process(data)

@app.delete('/api/session/{key}')
def stop_session(key: str):
    with sessions_lock:
        session = sessions.pop(key, None)
    if session:
        with session.lock:
            session.close()
    return {'ok': True}
