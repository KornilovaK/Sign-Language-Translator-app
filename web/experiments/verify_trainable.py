"""Compare restored PyTorch forward pass with TFLite and verify gradient flow."""
from pathlib import Path
import cv2
import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from demo.app import Session
from experiments.trainable_model import ROOT, load_dequantized

torch.set_num_threads(2)
model = load_dequantized().eval()
lite = Interpreter(model_path=str(ROOT.parent / 'android/hands/src/main/ml/model.tflite'))
lite.allocate_tensors()

inputs = [np.random.default_rng(i).normal(0, 0.1, (1, 20, 126)).astype(np.float32) for i in range(10)]
# The demo is exploratory only: capture a single actual landmarks window, with no quality claim.
capture = cv2.VideoCapture(str(ROOT.parent / 'android/hands/src/main/res/raw/hello.mp4'))
pipeline = Session('original')
try:
    while len(pipeline.frames) < 20:
        ok, frame = capture.read()
        if not ok:
            break
        _, jpeg = cv2.imencode('.jpg', cv2.flip(frame, 1))
        pipeline.process(jpeg.tobytes())
    real_window = len(pipeline.frames) == 20
    if real_window:
        inputs.append(np.stack(pipeline.frames)[None].astype(np.float32))
finally:
    capture.release()
    pipeline.close()

errors, agreement = [], 0
with torch.no_grad():
    for x in inputs:
        lite.set_tensor(lite.get_input_details()[0]['index'], x)
        lite.invoke()
        reference = lite.get_tensor(lite.get_output_details()[0]['index'])
        restored = torch.softmax(model(torch.from_numpy(x)), dim=1).numpy()
        errors.append(float(np.max(np.abs(reference-restored))))
        agreement += int(np.argmax(reference) == np.argmax(restored))

# A synthetic optimization step demonstrates gradients only, not model improvement.
before = model.conv1.weight.detach().clone()
model.train()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
loss = torch.nn.functional.cross_entropy(model(torch.from_numpy(inputs[0])), torch.tensor([0]))
loss.backward()
optimizer.step()
changed = not torch.equal(before, model.conv1.weight.detach())
print(f'Parity: {len(inputs)} inputs (real landmarks windows: {int(real_window)}); '
      f'max abs error {max(errors):.6f}; same top class {agreement}/{len(inputs)}')
print(f'Synthetic backward/optimizer step changed weights: {changed}')
if not changed or max(errors) > 0.03:
    raise SystemExit('Verification failed; checkpoint not written')

# Save untouched restored initialization, never the model after the synthetic update.
checkpoint = ROOT / 'models/original_trainable.pt'
torch.save({'state_dict': load_dequantized().state_dict(),
            'provenance': 'dequantized from android/hands/src/main/ml/model.tflite',
            'label_mapping': 'unverified', 'input_shape': [20, 126]}, checkpoint)
print(f'Restored trainable initialization: {checkpoint}')
