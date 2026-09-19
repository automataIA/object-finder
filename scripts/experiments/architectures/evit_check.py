"""EViT-SAM: box GT come prompt, IoU della maschera contro la maschera GT (D2S). Verifica di sanità."""

import json
import sys
from pathlib import Path

import numpy as np
from arch import EViTSam

from object_finder import geometry as g

sam = EViTSam(sys.argv[1] if len(sys.argv) > 1 else "l1")
ious = []
for lab in sorted(Path("datasets/d2s/subset/labels").glob("*.json"))[:12]:
    d = json.loads(lab.read_text())
    img = g.load_image(Path("datasets/d2s/subset/images") / d["image"])
    boxes = np.array([i["box"] for i in d["instances"]], dtype=np.float32)
    for inst, (m, _) in zip(d["instances"], sam.masks(sam.embed(img), boxes, img.size)):
        ious.append(g.mask_iou(g.encode_mask(m), inst["mask_rle"]))
print(f"{len(ious)} istanze, mask IoU media {np.mean(ious):.3f}, mediana {np.median(ious):.3f}, <0.5: {np.mean(np.array(ious) < 0.5):.2f}")
