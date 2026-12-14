"""Build 64x64 RGB datasets for the lab model interface.

Class order follows the lab script (EX_04_Board_RPS_PreTrained_DenseNet.py):
    0 = scissors, 1 = rock, 2 = paper

- base set  : Laurence Moroney's CGI hands (white background)  -> trains the shared base model
- adapt set : Roboflow real photos, hand boxes cropped         -> trains the LoRA / BQ-LoRA adapters
"""
import csv, glob, os, sys
import numpy as np
from PIL import Image

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = "data_npz"
S = 64
NAME2ID = {"scissors": 0, "rock": 1, "paper": 2}
YOLO2ID = {0: 1, 1: 2, 2: 0}  # roboflow ids: 0 rock, 1 paper, 2 scissors
os.makedirs(OUT, exist_ok=True)


def load_rgb(path):
    im = Image.open(path)
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    return im.convert("RGB")


def to_arr(im):
    return np.asarray(im.resize((S, S), Image.BILINEAR), dtype=np.uint8)


# ---- CGI base set ----
x, y = [], []
with open(f"{ROOT}/cgi/labels/batch-000/labels.csv") as f:
    for r in csv.DictReader(f):
        p = f"{ROOT}/cgi/images/batch-000/" + os.path.basename(r["image"])
        x.append(to_arr(load_rgb(p))); y.append(NAME2ID[r["label"]])
xt, yt = [], []
for name, cid in NAME2ID.items():
    for p in sorted(glob.glob(f"{ROOT}/cgi/test/{name}/*.png")):
        xt.append(to_arr(load_rgb(p))); yt.append(cid)
np.savez_compressed(f"{OUT}/cgi.npz", x_train=np.stack(x), y_train=np.array(y),
                    x_test=np.stack(xt), y_test=np.array(yt))
print("cgi", len(x), len(xt))


# ---- real-photo adapter set: crop each labelled hand box (square, 15% margin) ----
def crops(split):
    xs, ys = [], []
    for ip in sorted(glob.glob(f"{ROOT}/real/images/{split}/*.jpg")):
        lp = ip.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        if not os.path.exists(lp):
            continue
        im = load_rgb(ip); W, H = im.size
        for line in open(lp).read().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, bw, bh = map(float, line.split()[:5])
            side = max(bw * W, bh * H) * 1.15
            l, t = cx * W - side / 2, cy * H - side / 2
            box = tuple(int(round(v)) for v in (l, t, l + side, t + side))
            if box[2] - box[0] < 16:
                continue
            xs.append(to_arr(im.crop(box))); ys.append(YOLO2ID[int(c)])
    return np.stack(xs), np.array(ys)


xr, yr = crops("train")
xv, yv = crops("val")
np.savez_compressed(f"{OUT}/real.npz", x_train=xr, y_train=yr, x_test=xv, y_test=yv)
print("real", len(xr), np.bincount(yr), "test", len(xv), np.bincount(yv))
