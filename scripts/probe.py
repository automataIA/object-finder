"""Step 2 — vocabulary probe. Gate prima di scrivere la pipeline.

Domanda a cui risponde: SAM 3 regge il vocabolario di questa scena e i suoi
materiali (plastica trasparente, sacchetti), e i piccoli oggetti si vedono
solo nei tile o anche nel full?

Usa-e-getta: non fa parte del package.
"""

import os
import sys
import time

import torch
import yaml
from PIL import Image
from transformers import Sam3Model, Sam3Processor

MODEL_ID = "facebook/sam3"
TILE, STRIDE = 1024, 768
THRESHOLD = 0.5


def tiles(img):
    """(crop, (x0, y0)) per una griglia a passo STRIDE. Ultima riga/colonna allineate al bordo."""
    W, H = img.size
    xs = sorted({min(x, max(0, W - TILE)) for x in range(0, W, STRIDE)})
    ys = sorted({min(y, max(0, H - TILE)) for y in range(0, H, STRIDE)})
    for y in ys:
        for x in xs:
            yield img.crop((x, y, min(x + TILE, W), min(y + TILE, H))), (x, y)


def prompts_from_vocab(path="vocabulary.yaml"):
    v = yaml.safe_load(open(path))
    out = [(o["display_label"], o["segmentation_prompts"][0]) for o in v["objects"]]
    out.append(("__roi__", v["roi"]["segmentation_prompts"][0]))
    return out


def detect(model, proc, vision_embeds, texts, size):
    """Riusa vision_embeds per tutti i prompt: una sola encodifica immagine."""
    res = {}
    for t in texts:
        enc = proc(text=t, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model(vision_embeds=vision_embeds, **enc)
        r = proc.post_process_instance_segmentation(
            out, threshold=THRESHOLD, mask_threshold=0.5, target_sizes=[size]
        )[0]
        scores = r["scores"].tolist()
        res[t] = (len(scores), max(scores) if scores else 0.0)
    return res


def main():
    img = Image.open(sys.argv[1] if len(sys.argv) > 1 else "data/images/foto.jpg").convert("RGB")
    print(f"immagine {img.size[0]}x{img.size[1]}")

    proc = Sam3Processor.from_pretrained(MODEL_ID, token=os.environ["HF_TOKEN"])
    model = (
        Sam3Model.from_pretrained(MODEL_ID, dtype=torch.float16, token=os.environ["HF_TOKEN"])
        .to("cuda")
        .eval()
    )

    vocab = prompts_from_vocab()
    texts = [p for _, p in vocab]

    def embeds(im):
        px = proc(images=im, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            return model.get_vision_features(pixel_values=px["pixel_values"].half())

    t0 = time.time()
    full = detect(model, proc, embeds(img), texts, img.size[::-1])
    t_full = time.time() - t0
    print(f"full image: {t_full:.1f}s per {len(texts)} prompt\n")

    tl = list(tiles(img))
    print(f"{len(tl)} tile da {TILE}px, stride {STRIDE}")
    per_tile = {t: [0, 0.0] for t in texts}
    t0 = time.time()
    for i, (crop, _) in enumerate(tl):
        r = detect(model, proc, embeds(crop), texts, crop.size[::-1])
        for t, (n, s) in r.items():
            per_tile[t][0] += n
            per_tile[t][1] = max(per_tile[t][1], s)
        print(f"  tile {i + 1}/{len(tl)}", end="\r", flush=True)
    print(f"\ntile: {time.time() - t0:.1f}s\n")

    print(f"{'display_label':<34} {'prompt':<26} {'full':>5} {'s':>5} {'tiles':>6} {'s':>5}")
    print("-" * 88)
    for label, p in vocab:
        nf, sf = full[p]
        nt, st = per_tile[p]
        print(f"{label:<34} {p:<26} {nf:>5} {sf:>5.2f} {nt:>6} {st:>5.2f}")


if __name__ == "__main__":
    main()
