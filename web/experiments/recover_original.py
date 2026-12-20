"""Recover dequantized original weights and numerically check the reconstructed forward pass.

This is an experimental preparation step, not training. TFLite quantization is lossy.
"""
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).resolve().parents[1]
model = Interpreter(model_path=str(ROOT.parent / 'android/hands/src/main/ml/model.tflite'))
model.allocate_tensors()
tensors = {t['name']: t for t in model.get_tensor_details()}

def tensor(name):
    t = tensors['sequential_1/' + name]
    data = model.get_tensor(t['index'])
    q = t['quantization_parameters']
    if len(q['scales']):
        shape = [1] * data.ndim
        shape[q['quantized_dimension']] = len(q['scales'])
        data = (data.astype(np.float32) - q['zero_points'].reshape(shape)) * q['scales'].reshape(shape)
    return np.asarray(data, dtype=np.float32)

weights = {
    'conv1_kernel': tensor('conv1d_2/Conv1D')[:, 0, :, :],
    'conv1_bias': tensor('conv1d_2/BiasAdd/ReadVariableOp'),
    'conv2_kernel': tensor('conv1d_3/Conv1D')[:, 0, :, :],
    'conv2_bias': tensor('conv1d_3/BiasAdd/ReadVariableOp'),
    'dense1_kernel': tensor('dense_2/MatMul'),
    'dense1_bias': tensor('dense_2/BiasAdd/ReadVariableOp'),
    'dense2_kernel': tensor('dense_3/MatMul'),
    'dense2_bias': tensor('dense_3/BiasAdd/ReadVariableOp'),
}

def conv(x, kernel, bias):
    return np.maximum(np.stack([np.einsum('bki,oki->bo', x[:, i:i+3, :], kernel) + bias
                                for i in range(x.shape[1]-2)], axis=1), 0)

def forward(x):
    x = conv(x, weights['conv1_kernel'], weights['conv1_bias'])
    x = conv(x, weights['conv2_kernel'], weights['conv2_bias'])
    x = np.maximum(x[:, ::2, :], x[:, 1::2, :]).reshape(x.shape[0], -1)
    x = np.maximum(x @ weights['dense1_kernel'].T + weights['dense1_bias'], 0)
    x = x @ weights['dense2_kernel'].T + weights['dense2_bias']
    x = np.exp(x - x.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)

rng = np.random.default_rng(7)
max_error = 0.0
same_top = 0
for i in range(10):
    x = rng.normal(0, 0.1, (1, 20, 126)).astype(np.float32)
    model.set_tensor(model.get_input_details()[0]['index'], x)
    model.invoke()
    ref = model.get_tensor(model.get_output_details()[0]['index'])
    restored = forward(x)
    max_error = max(max_error, float(np.max(np.abs(restored - ref))))
    same_top += int(np.argmax(restored) == np.argmax(ref))

print(f'10 synthetic inputs: max absolute difference {max_error:.8f}; same top class {same_top}/10')
if not np.isfinite(max_error) or max_error > 0.02:
    raise SystemExit('Reconstruction check failed; weights not saved.')
output = ROOT / 'models/original_recovered.npz'
output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(output, **weights)
print(f'Dequantized weights saved to {output}')
