"""GDINO: export ONNX (800x800 squash, fp16/fp32) contro PyTorch originale, full pass su D2S.

Recall di box class-agnostic a IoU >= 0.5 (qualunque predizione: limite superiore).
Frasi per forward dell'ONNX da argv (default 16). Le frasi sono i concetti di out/arch/b-d2s.
"""

import json
import sys
from pathlib import Path

import arch
import torch
from arch import GDINO_THRESHOLD, GroundingDino
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from object_finder import geometry as g
from object_finder.types import Vocabulary

REF, REF_REV = arch.GDINO_TORCH, arch.GDINO_TORCH_REV
vocab = Vocabulary.load(Path("vocabulary.yaml"))
proc = AutoProcessor.from_pretrained(REF, revision=REF_REV)
ref = AutoModelForZeroShotObjectDetection.from_pretrained(REF, revision=REF_REV).cuda().eval()
arch.GDINO_MAX_PHRASES = int(sys.argv[1]) if len(sys.argv) > 1 else 16
onnx = {w: GroundingDino("onnx", w) for w in ("model_fp16", "model")}


def reference(img, phrases):
    out = []
    for i in range(0, len(phrases), 16):
        chunk = phrases[i : i + 16]
        inp = proc(images=img, text=[chunk], return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = ref(**inp)
        r = proc.post_process_grounded_object_detection(
            o, inp.input_ids, threshold=GDINO_THRESHOLD, text_threshold=0.25, target_sizes=[img.size[::-1]]
        )[0]
        out += [tuple(b) for b in r["boxes"].tolist()]
    return out


hit = {k: 0 for k in ["ref", *onnx]}
npred = dict.fromkeys(hit, 0)
ngt = 0
for f in sorted(Path("out/arch/b-d2s/stage2").glob("*.stage2.json")):
    meta = json.loads(f.read_text())["meta"]
    stem = f.name.split(".")[0]
    phrases = list(dict.fromkeys(p for lab in meta["concepts"] for p in vocab.resolve(lab).segmentation_prompts))
    img = g.load_image(Path("datasets/d2s/subset/images") / f"{stem}.jpg")
    gts = [tuple(i["box"]) for i in json.loads((Path("datasets/d2s/subset/labels") / f"{stem}.json").read_text())["instances"]]
    ngt += len(gts)
    preds = {"ref": reference(img, phrases)} | {w: [b for _, b, _ in m.detect(img, phrases)] for w, m in onnx.items()}
    for k, bs in preds.items():
        npred[k] += len(bs)
        hit[k] += sum(any(g.box_iou(gt, tuple(int(v) for v in b)) >= 0.5 for b in bs) for gt in gts)
for k in hit:
    print(f"{k:12s} recall {hit[k] / ngt:.3f}  ({hit[k]}/{ngt})  predizioni {npred[k]}")
