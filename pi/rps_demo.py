# Raspberry Pi 5 rock-paper-scissors demo: base model vs. LoRA / BQ-LoRA adapters
# Based on the lab script EX_04_Board_RPS_PreTrained_DenseNet.py (same camera loop and I/O format).
#
# Keys:  1 = base model (CGI only)   2 = FP16 LoRA   3 = BQ-LoRA (1-bit)   q = quit
#
# Run (inside the lab venv, Python 3.11 + tflite-runtime):
#   python rps_demo.py
import time
import numpy as np
import cv2

try:
    import tflite_runtime.interpreter as tflite
except ImportError:  # PC test
    import tensorflow.lite as tflite

# file name, label shown on screen, adapter size incl. 3-class head (results/results.json)
MODELS = {
    ord('1'): ('rps_base.tflite',   'Base (CGI only)', '-'),
    ord('2'): ('rps_fp.tflite',     'FP16 LoRA',       '106.6 KB'),
    ord('3'): ('rps_binary.tflite', 'BQ-LoRA 1-bit',   '9.9 KB'),
}
ansToText = {0: 'scissors', 1: 'rock', 2: 'paper'}
colorList = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]


def load(path):
    it = tflite.Interpreter(model_path=path, num_threads=2)
    it.allocate_tensors()
    return it, it.get_input_details()[0], it.get_output_details()[0]


models = {k: load(v[0]) for k, v in MODELS.items()}
current = ord('3')


def processImage(frame):
    interpreter, inp, out = models[current]
    h, w = frame.shape[:2]
    s = min(h, w)                      # centre square = the region the model sees
    y0, x0 = (h - s) // 2, (w - s) // 2
    roi = frame[y0:y0 + s, x0:x0 + s]

    # Fix of the lab code: convert BGR -> RGB and actually use the converted image
    img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (64, 64))
    img = np.expand_dims(img, 0).astype(inp['dtype'])   # 0..255, normalisation is inside the model

    t = time.perf_counter()
    interpreter.set_tensor(inp['index'], img)
    interpreter.invoke()
    prob = interpreter.get_tensor(out['index'])[0]
    ms = (time.perf_counter() - t) * 1000

    ans = int(np.argmax(prob))
    cv2.rectangle(frame, (x0, y0), (x0 + s - 1, y0 + s - 1), (200, 200, 200), 1)
    cv2.putText(frame, f'{ansToText[ans]} {prob[ans]:.2f}', (x0 + 5, y0 + 50),
                cv2.FONT_HERSHEY_PLAIN, 1.6, colorList[ans], 2)
    _, name, kb = MODELS[current]
    cv2.putText(frame, f'[{chr(current)}] {name}', (5, h - 30), cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 255, 255), 1)
    cv2.putText(frame, f'adapter: {kb}  infer: {ms:.1f} ms', (5, h - 10),
                cv2.FONT_HERSHEY_PLAIN, 1.0, (0, 255, 255), 1)


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

startTime = time.time()
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    processImage(frame)
    curTime = time.time()
    fps = 1 / max(curTime - startTime, 1e-6)
    startTime = curTime
    cv2.putText(frame, f'FPS: {fps:.1f}', (5, 20), cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 255, 255), 1)
    cv2.imshow('cam', frame)
    key = cv2.waitKey(10) & 0xFF
    if key == ord('q'):
        break
    if key in models:
        current = key

cap.release()
cv2.destroyAllWindows()
