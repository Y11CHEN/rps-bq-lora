"""Rock-paper-scissors with a frozen base model + LoRA / BQ-LoRA adapters.

Story
  1. Base model  : ImageNet MobileNetV3-Small backbone (frozen) + classifier head trained on
                   CGI hand images (Laurence Moroney's dataset).  -> "shared public model"
  2. New domain  : real photos of hands (Roboflow).  The base model sees a domain shift.
  3. Adapters    : only small modules are trained for the new domain, base weights stay frozen.
                   head-only / FP16 LoRA / BQ-LoRA (1-bit)
  4. Export      : adapter merged into the weights -> .tflite with the same interface as the lab model
                   (input 1x64x64x3 float32 RGB 0..255, output 3 scores: 0=scissors 1=rock 2=paper)

Usage:  python prepare_data.py <data_root>   then   python train.py
"""
import json, os, time, argparse
import numpy as np
import tensorflow as tf
import keras
import keras_hub
import bqlora

p = argparse.ArgumentParser()
p.add_argument("--rank", type=int, default=8)
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--base_epochs", type=int, default=8)
p.add_argument("--img", type=int, default=96, help="internal resolution (model input stays 64x64)")
p.add_argument("--out", default="results")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--limit", type=int, default=None)
args = p.parse_args()
LIMIT = args.limit

tf.random.set_seed(args.seed); np.random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)
PRESET = "hf://keras/mobilenet_v3_small_100_imagenet"
# ImageNet normalisation used by the preset (x * scale + offset, x in 0..255)
SCALE = [0.017124753831663668, 0.01750700280112045, 0.017429193899782133]
OFFSET = [-2.1179039301310043, -2.0357142857142856, -1.8044444444444445]

cgi = np.load("data_npz/cgi.npz")
real = np.load("data_npz/real.npz")


def build_model():
    backbone = keras_hub.models.Backbone.from_preset(PRESET)
    backbone.trainable = False
    inp = keras.Input((64, 64, 3), name="image")             # same interface as the lab model
    x = keras.layers.Resizing(args.img, args.img)(inp)
    x = keras.layers.Rescaling(SCALE, OFFSET)(x)
    x = backbone(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.2)(x)
    out = keras.layers.Dense(3, activation="softmax", name="head")(x)
    return keras.Model(inp, out), backbone


def augment(x, y):
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_brightness(x, 40.0)
    x = tf.image.random_contrast(x, 0.7, 1.3)
    # random zoom/shift via crop-and-resize
    n = tf.shape(x)[0]
    s = tf.random.uniform([n, 1], 0.8, 1.0)
    o = tf.random.uniform([n, 2], 0.0, 1.0) * (1 - s)
    boxes = tf.concat([o, o + s], 1)
    x = tf.image.crop_and_resize(x, boxes, tf.range(n), (64, 64))
    return tf.clip_by_value(x, 0, 255), y


def dataset(x, y, bs=64, train=True):
    ds = tf.data.Dataset.from_tensor_slices((x.astype("float32"), y.astype("int32")))
    if train:
        ds = ds.shuffle(len(x), seed=args.seed).batch(bs).map(augment)
    else:
        ds = ds.batch(256)
    return ds.prefetch(2)


def evaluate(model, x, y):
    # eager call on purpose: a cached predict graph would keep the pre-merge forward pass
    pr = np.concatenate([model(x[i:i + 256].astype("float32"), training=False).numpy()
                         for i in range(0, len(x), 256)])
    return float((pr.argmax(1) == y).mean())


def fit(model, train_vars, x, y, epochs, lr):
    opt = keras.optimizers.Adam(lr)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()

    @tf.function
    def step(xb, yb):
        with tf.GradientTape() as tape:
            loss = loss_fn(yb, model(xb, training=True))
        g = tape.gradient(loss, train_vars)
        opt.apply_gradients(zip(g, train_vars))
        return loss

    ds = dataset(x[:LIMIT], y[:LIMIT])
    for ep in range(epochs):
        t = time.time(); ls = [float(step(xb, yb)) for xb, yb in ds]
        print(f"  epoch {ep+1}/{epochs} loss {np.mean(ls):.3f} ({time.time()-t:.0f}s)", flush=True)


def head_vars(model):
    return model.get_layer("head").trainable_weights


# ---------------- 1. base model on CGI ----------------
print("== base model (CGI)")
model, backbone = build_model()
fit(model, head_vars(model), cgi["x_train"], cgi["y_train"], args.base_epochs, 1e-3)
model.save_weights(f"{args.out}/base.weights.h5")
res = {"base_cgi_test": evaluate(model, cgi["x_test"], cgi["y_test"]),
       "base_real_test": evaluate(model, real["x_test"], real["y_test"])}
print(res)
HEAD_BITS = (576 * 3 + 3) * 16


def export_tflite(model, name):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    data = conv.convert()
    path = f"{args.out}/{name}.tflite"
    open(path, "wb").write(data)
    return path


export_tflite(model, "rps_base")
runs = {}

# ---------------- 2. adapters on real photos ----------------
for mode in ["head", "fp", "binary"]:
    print(f"== adapter: {mode}")
    model, backbone = build_model()
    model.load_weights(f"{args.out}/base.weights.h5")
    adapters = []
    if mode in ("fp", "binary"):
        adapters = bqlora.attach(bqlora.pointwise_convs(backbone), args.rank, mode)
        tv = [v for a in adapters for v in a.vars] + head_vars(model)
        lr = 1e-3 if mode == "fp" else 5e-3
    elif mode == "head":
        tv, lr = head_vars(model), 1e-3
    t0 = time.time()
    fit(model, tv, real["x_train"], real["y_train"], args.epochs, lr)
    train_s = time.time() - t0
    acc = evaluate(model, real["x_test"], real["y_test"])
    if mode in ("fp", "binary"):
        bits = sum(a.storage_bits() for a in adapters) + HEAD_BITS
        np.savez(f"{args.out}/adapter_{mode}.npz",
                 **{f"{i}_{k}": v for i, a in enumerate(adapters) for k, v in a.export_numpy().items()})
        bqlora.merge_and_detach(adapters)
        acc_merged = evaluate(model, real["x_test"], real["y_test"])
        assert abs(acc_merged - acc) < 0.02, (acc, acc_merged)
    else:
        bits = HEAD_BITS
    runs[mode] = {"real_test_acc": acc, "adapter_KB": bits / 8 / 1024,
                  "trainable_params": int(sum(np.prod(v.shape) for v in tv)),
                  "n_adapted_layers": len(adapters), "train_s": round(train_s)}
    print(mode, runs[mode], flush=True)
    export_tflite(model, f"rps_{mode}")

res["runs"] = runs
res["config"] = vars(args)
json.dump(res, open(f"{args.out}/results.json", "w"), indent=2)
print(json.dumps(res, indent=2))
