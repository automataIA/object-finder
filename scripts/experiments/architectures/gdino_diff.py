"""GDINO: stessa immagine, stesso input all'export ONNX e al PyTorch originale.

Confronta logit, box e preprocessing: le box coincidono, gli score no.
"""

import numpy as np
import torch
from arch import GDINO_TORCH, GDINO_TORCH_REV, GroundingDino
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

REF, REV = GDINO_TORCH, GDINO_TORCH_REV
img = Image.open("datasets/d2s/subset/images/D2S_006615.jpg").convert("RGB")
text = [["bottle", "plastic bottle", "metal bar"]]
proc = AutoProcessor.from_pretrained(REF, revision=REV)
ref = AutoModelForZeroShotObjectDetection.from_pretrained(REF, revision=REV).eval()
gd = GroundingDino("onnx", "model")

inp = proc(images=img, text=text, return_tensors="pt", size={"height": 800, "width": 800})
print("ref text:", proc.tokenizer.decode(inp.input_ids[0]), "| pixel", tuple(inp.pixel_values.shape))
with torch.no_grad():
    o = ref(**inp)
feed = {k: inp[k].numpy() for k in ("pixel_values", "input_ids", "token_type_ids", "attention_mask")}
feed["pixel_mask"] = inp["pixel_mask"].numpy().astype(np.int64)
lo, bo = gd.sess.run(None, feed)
n = inp.input_ids.shape[1]
rl = o.logits[0, :, :n].numpy()
print("stesso input -> max|dlogit|", np.abs(rl - lo[0, :, :n]).max(), " max|dbox|", np.abs(o.pred_boxes[0].numpy() - bo[0]).max())
# il mio preprocessing contro quello del processor
px = np.asarray(img.resize((800, 800), Image.Resampling.BILINEAR), dtype=np.float32) / 255
px = ((px - gd.MEAN) / gd.STD).transpose(2, 0, 1)[None]
print("mio pixel vs processor: max|d|", np.abs(px - feed["pixel_values"]).max())
enc = gd.tok("bottle . plastic bottle . metal bar .", return_tensors="np")
print("mio testo:", gd.tok.decode(enc["input_ids"][0]), "ids uguali:", np.array_equal(enc["input_ids"], feed["input_ids"]))
print("ref max prob top5:", np.sort(1 / (1 + np.exp(-rl.max(1))))[-5:], " onnx:", np.sort(1 / (1 + np.exp(-lo[0, :, :n].max(1))))[-5:])


def boxes(logits, pb, thr=0.35):
    p = 1 / (1 + np.exp(-logits.max(1)))
    keep = p > thr
    b = pb[keep]
    return sorted((round(float(s), 2), *np.round(np.c_[b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2][i] * 800).astype(int).tolist()) for i, s in enumerate(p[keep]))


print("ref  (squash):", boxes(rl, o.pred_boxes[0].numpy()))
print("onnx (squash):", boxes(lo[0, :, :n], bo[0]))
inp2 = proc(images=img, text=text, return_tensors="pt")
with torch.no_grad():
    o2 = ref(**inp2)
print("ref (aspect", tuple(inp2.pixel_values.shape[2:]), "):", len(boxes(o2.logits[0, :, :n].numpy(), o2.pred_boxes[0].numpy())), "box")
