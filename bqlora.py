"""LoRA / BQ-LoRA for the 1x1 (pointwise) convolutions of a Keras CNN.

FP LoRA :  W' = W + (alpha / r) * A @ B                      A: cin x r, B: r x cout (FP16 when stored)
BQ-LoRA :  W' = W + s * sign(A) @ sign(B) / r                sign(.) in {-1, +1}, s: one shared FP16 scale per layer
           training keeps real-valued "latent" A, B; the forward pass uses sign(),
           the backward pass uses the straight-through estimator (STE).

The base weights W stay frozen. After training, the adapter is merged into W
(W' = W + dW), so the exported TFLite model has exactly the same structure and
speed as the base model; what changes is how much has to be stored/sent per task.
"""
import types
import numpy as np
import tensorflow as tf
import keras
from keras import ops


def binarize_ste(x):
    """sign(x) forward, clipped identity backward (|x| <= 1)."""
    xc = tf.clip_by_value(x, -1.0, 1.0)
    s = tf.where(x >= 0, 1.0, -1.0)
    return xc + tf.stop_gradient(s - xc)


class Adapter:
    def __init__(self, conv, rank, mode, alpha=None, seed=0):
        cin, cout = int(conv.kernel.shape[2]), int(conv.kernel.shape[3])
        self.conv, self.rank, self.mode = conv, rank, mode
        self.cin, self.cout = cin, cout
        rng = np.random.default_rng(seed)
        if mode == "fp":
            self.scale = (alpha or rank) / rank
            self.A = tf.Variable(rng.normal(0, 1 / np.sqrt(cin), (cin, rank)).astype("float32"), name="A")
            self.B = tf.Variable(np.zeros((rank, cout), "float32"), name="B")
            self.vars = [self.A, self.B]
        elif mode == "binary":
            self.A = tf.Variable(rng.uniform(-1, 1, (cin, rank)).astype("float32"), name="A_latent")
            self.B = tf.Variable(rng.uniform(-1, 1, (rank, cout)).astype("float32"), name="B_latent")
            self.s = tf.Variable(0.0, name="shared_scale")  # starts at 0 -> dW = 0, like B = 0 in LoRA
            self.vars = [self.A, self.B, self.s]
        else:
            raise ValueError(mode)

    def delta(self):
        if self.mode == "fp":
            d = self.scale * tf.matmul(self.A, self.B)
        else:
            d = self.s * tf.matmul(binarize_ste(self.A), binarize_ste(self.B)) / self.rank
        return tf.reshape(d, (1, 1, self.cin, self.cout))

    def storage_bits(self):
        n = self.cin * self.rank + self.rank * self.cout
        return n * 16 if self.mode == "fp" else n * 1 + 16

    def export_numpy(self):
        """What would actually be saved as the adapter file."""
        if self.mode == "fp":
            return {"A": self.A.numpy().astype(np.float16), "B": self.B.numpy().astype(np.float16)}
        return {"A_bits": np.packbits(self.A.numpy() >= 0), "B_bits": np.packbits(self.B.numpy() >= 0),
                "scale": np.float16(self.s.numpy()), "shape": np.array([self.cin, self.rank, self.cout])}


def pointwise_convs(backbone):
    """1x1 convs of the inverted-residual blocks (squeeze-excite convs excluded)."""
    out = []
    for l in backbone._flatten_layers(include_self=False, recursive=True):
        if type(l).__name__ != "Conv2D" or tuple(l.kernel.shape[:2]) != (1, 1):
            continue
        if "_se" in l.name or "squeeze" in l.name:
            continue
        if int(getattr(l, "groups", 1)) != 1:
            continue
        out.append(l)
    return out


def attach(convs, rank, mode, alpha=None):
    adapters = []
    for i, conv in enumerate(convs):
        ad = Adapter(conv, rank, mode, alpha, seed=i)
        conv._orig_call = conv.call

        def new_call(self, inputs, _ad=ad):
            k = self.kernel + _ad.delta()
            y = ops.conv(inputs, k, strides=self.strides, padding=self.padding,
                         data_format=self.data_format, dilation_rate=self.dilation_rate)
            if self.use_bias:
                y = y + self.bias
            return self.activation(y) if self.activation is not None else y

        conv.call = types.MethodType(new_call, conv)
        adapters.append(ad)
    return adapters


def merge_and_detach(adapters):
    """Write W + dW into the conv kernels and restore the plain forward pass."""
    for ad in adapters:
        ad.conv.kernel.assign(ad.conv.kernel + ad.delta())
        ad.conv.call = ad.conv._orig_call
        del ad.conv._orig_call
