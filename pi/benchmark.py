# Measure TFLite inference latency of each model on the Raspberry Pi (no camera needed).
#   python benchmark.py
import glob, time
import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow.lite as tflite

x = np.random.randint(0, 256, (1, 64, 64, 3)).astype(np.float32)
for path in sorted(glob.glob('rps_*.tflite')):
    it = tflite.Interpreter(model_path=path, num_threads=2)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    for _ in range(20):  # warm-up
        it.set_tensor(i['index'], x); it.invoke()
    ts = []
    for _ in range(200):
        t = time.perf_counter()
        it.set_tensor(i['index'], x); it.invoke(); it.get_tensor(o['index'])
        ts.append((time.perf_counter() - t) * 1000)
    print(f'{path:22s} median {np.median(ts):6.2f} ms   p90 {np.percentile(ts, 90):6.2f} ms')
