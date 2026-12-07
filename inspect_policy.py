import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("logs/g1/g1_flat/pre-trained/exported/policy.onnx", providers=["CPUExecutionProvider"])

for inp in session.get_inputs():
    print("Input:", inp.name, inp.shape, inp.type)

for out in session.get_outputs():
    print("Output:", out.name, out.shape, out.type)

inp = session.get_inputs()[0]
obs = np.zeros((1, inp.shape[-1]), dtype=np.float32)

action = session.run(None, {inp.name: obs})[0]

print("Action shape:", action.shape)
print("Action:", action)
