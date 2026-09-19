"""Bench delle architetture di proposta.md (risultati in bench-architetture.md).

Sperimentale: il pacchetto object_finder non importa niente da qui.

Ogni architettura produce lo stesso `*.stage2.json` della pipeline (detection grezze +
ROI + meta), così `object-finder bench --report` le misura con la stessa riconciliazione,
le stesse metriche e la stessa GT.

  a2  VLM (server esterno, o frasi già raccolte) → SAM 3, planner adattivo: discovery e
      SAM sul full, tile solo se scatta il trigger (--trigger small | missing | weak).
  b   VLM → Grounding DINO Tiny (ONNX) → EfficientViT-SAM (ONNX), full + tile.
  b-torch  come b, ma Grounding DINO coi pesi originali in PyTorch (16 frasi per forward).
  c   Florence-2-base-ft <OD> → EfficientViT-SAM (ONNX), full + tile.
  phrases  frasi grezze del VLM per passata, con i tempi, per a2 --phrases.

b e c vogliono onnxruntime-gpu: `uv run --with onnxruntime-gpu==1.30.0 python arch.py ...`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import httpx
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision.transforms.functional as TF  # noqa: N812
from huggingface_hub import hf_hub_download
from loguru import logger
from PIL import Image

from object_finder import geometry as g
from object_finder import stage2
from object_finder.discovery import Endpoint, _clean, ask, discover
from object_finder.types import Concept, Detection, Tile, Vocabulary

ROI = "__roi__"

GDINO_REPO, GDINO_REV = "onnx-community/grounding-dino-tiny-ONNX", "ff690b0a8050566c290287545bd059350f3e9096"
GDINO_TORCH, GDINO_TORCH_REV = "IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71"
EVIT_REPO, EVIT_REV = "mit-han-lab/efficientvit-sam", "a2f0c5929196a13ef1ffc9338d3f9e482e1e0e68"
FLOR_REPO, FLOR_REV = "florence-community/Florence-2-base-ft", "0b03b6f15a4a211370fb204aee4e7dd48887ea37"

# Grounding DINO: soglia di default del repo originale (box_threshold 0.35). Non tarata.
GDINO_THRESHOLD = 0.35
GDINO_MAX_TOKENS = 256  # limite del text encoder
# Frasi per forward. L'export ONNX non regge più frasi insieme: recall di box sul full pass
# D2S 0.387 a 16 frasi, 0.573 a 4, 0.834 a 1 (PyTorch originale a 16: 0.819). Box uguali,
# score diversi: gdino_check.py / gdino_diff.py.
GDINO_MAX_PHRASES = 1
# A2: un oggetto è "al limite" se a risoluzione SAM 3 è sotto la soglia COCO di "small"
SMALL_AT_SAM = 32
SAM_SIDE = 1008  # Sam3Processor: resize 1008x1008
# A2, trigger "weak" (variante D, candidata sperimentale, non default del prodotto): tile
# anche se il full ha almeno WEAK_MIN candidati deboli e small, con score in
# (WEAK_LO, soglia di istanza di SAM 3] e sotto SMALL_AT_SAM. Scelti dopo lo sweep sui 33
# D2S + scrivania e congelati prima di GraspNet: non si ritoccano (bench-architetture.md).
WEAK_LO = 0.2
WEAK_MIN = 20


def _providers():
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


class EViTSam:
    """box → maschera. Encoder a 512 px lato lungo, decoder in coordinate 1024 (SAM)."""

    MEAN = [123.675 / 255, 116.28 / 255, 103.53 / 255]
    STD = [58.395 / 255, 57.12 / 255, 57.375 / 255]

    def __init__(self, variant: str = "l1"):
        import onnxruntime as ort

        get = lambda f: hf_hub_download(EVIT_REPO, f"onnx/{variant}_{f}.onnx", revision=EVIT_REV)  # noqa: E731
        self.enc = ort.InferenceSession(get("encoder"), providers=_providers())
        self.dec = ort.InferenceSession(get("decoder"), providers=_providers())

    def embed(self, crop: Image.Image) -> np.ndarray:
        x = torch.from_numpy(np.asarray(crop.convert("RGB")).copy()).permute(2, 0, 1)
        h, w = x.shape[1:]
        s = 512 / max(h, w)
        nh, nw = int(h * s + 0.5), int(w * s + 0.5)
        x = TF.resize(x, [nh, nw]).float() / 255
        x = TF.normalize(x, self.MEAN, self.STD)
        x = F.pad(x, (0, 512 - nw, 0, 512 - nh))
        return self.enc.run(None, {"input_image": x[None].numpy()})[0]

    def masks(self, emb: np.ndarray, boxes: np.ndarray, size: tuple[int, int]):
        """Una maschera booleana (H, W) della porzione per box, + IoU predetta."""
        w, h = size
        s = 1024 / max(w, h)
        pts = (boxes.reshape(-1, 2, 2) * s).astype(np.float32)
        lab = np.tile(np.array([[2, 3]], dtype=np.float32), (len(boxes), 1))
        low, iou = self.dec.run(None, {"image_embeddings": emb, "point_coords": pts, "point_labels": lab})
        ph, pw = int(h * s + 0.5), int(w * s + 0.5)
        for i in range(len(boxes)):
            m = torch.from_numpy(low[i : i + 1]).cuda()
            m = F.interpolate(m, (1024, 1024), mode="bilinear", align_corners=False)[..., :ph, :pw]
            m = F.interpolate(m, (h, w), mode="bilinear", align_corners=False)[0, 0] > 0
            yield m.cpu().numpy(), float(iou[i, 0])


class GroundingDino:
    """Frasi → box. Il punteggio di un box per una frase è il massimo sui token della frase.

    backend "onnx": export onnx-community, 800x800 fisso, una frase per forward (vedi sopra).
    backend "torch": stessi pesi dal repo originale, resize 800/1333, 16 frasi per forward.
    """

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, backend: str = "onnx", weights: str = "model_fp16"):
        from transformers import AutoProcessor, AutoTokenizer

        self.backend = backend
        if backend == "onnx":
            import onnxruntime as ort

            self.sess = ort.InferenceSession(
                hf_hub_download(GDINO_REPO, f"onnx/{weights}.onnx", revision=GDINO_REV), providers=_providers()
            )
            self.tok = AutoTokenizer.from_pretrained(GDINO_REPO, revision=GDINO_REV)
            self.max_phrases = GDINO_MAX_PHRASES
        else:
            from transformers import AutoModelForZeroShotObjectDetection

            self.proc = AutoProcessor.from_pretrained(GDINO_TORCH, revision=GDINO_TORCH_REV)
            self.model = (
                AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_TORCH, revision=GDINO_TORCH_REV)
                .cuda()
                .eval()
            )
            self.tok = self.proc.tokenizer
            self.max_phrases = 16

    def _chunks(self, phrases: list[str]) -> list[list[str]]:
        out: list[list[str]] = [[]]
        for p in phrases:
            cand = [*out[-1], p]
            if out[-1] and (len(cand) > self.max_phrases or len(self.tok(" . ".join(cand) + " .")["input_ids"]) > GDINO_MAX_TOKENS):
                out.append([p])
            else:
                out[-1] = cand
        return [c for c in out if c]

    def _pixels(self, crop: Image.Image) -> dict:
        if self.backend == "onnx":  # il preprocessor dell'export è 800x800 fisso: si schiaccia, come fa lui
            px = np.asarray(crop.resize((800, 800), Image.Resampling.BILINEAR), dtype=np.float32) / 255
            px = ((px - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
            return {"pixel_values": px, "pixel_mask": np.ones((1, 800, 800), dtype=np.int64)}
        return dict(self.proc.image_processor(crop, return_tensors="pt").to("cuda"))

    def _forward(self, pixels: dict, enc) -> tuple[np.ndarray, np.ndarray]:
        text = {k: enc[k] for k in ("input_ids", "token_type_ids", "attention_mask")}
        if self.backend == "onnx":
            logits, boxes = self.sess.run(None, {**pixels, **text})
            return logits[0], boxes[0]
        with torch.inference_mode():
            o = self.model(**pixels, **{k: torch.from_numpy(v).cuda() for k, v in text.items()})
        return o.logits[0].float().cpu().numpy(), o.pred_boxes[0].float().cpu().numpy()

    def detect(self, crop: Image.Image, phrases: list[str]) -> list[tuple[str, tuple[float, ...], float]]:
        crop = crop.convert("RGB")
        pixels = self._pixels(crop)
        w, h = crop.size
        found = []
        for chunk in self._chunks(phrases):
            text = " . ".join(chunk) + " ."
            enc = self.tok(text, return_offsets_mapping=True, return_tensors="np")
            offs = enc.pop("offset_mapping")[0]
            spans, pos = [], 0
            for p in chunk:
                a = text.index(p, pos)
                b, pos = a + len(p), a + len(p)
                spans.append([i for i, (s, e) in enumerate(offs) if e > s and s >= a and e <= b])
            logits, boxes = self._forward(pixels, enc)
            prob = 1 / (1 + np.exp(-logits))
            per = np.stack([prob[:, idx].max(1) if idx else np.zeros(len(prob)) for idx in spans], 1)
            best, score = per.argmax(1), per.max(1)
            for q in np.nonzero(score > GDINO_THRESHOLD)[0]:
                cx, cy, bw, bh = boxes[q]
                found.append((chunk[best[q]], ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h), float(score[q])))
        return found


class Florence:
    def __init__(self):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        self.proc = AutoProcessor.from_pretrained(FLOR_REPO, revision=FLOR_REV)
        self.model = (
            Florence2ForConditionalGeneration.from_pretrained(FLOR_REPO, revision=FLOR_REV, dtype=torch.float16)
            .cuda()
            .eval()
        )

    def run(self, crop: Image.Image, task: str, text: str = "") -> dict:
        inputs = self.proc(text=task + text, images=crop.convert("RGB"), return_tensors="pt").to("cuda", torch.float16)
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=1024, num_beams=3)
        raw = self.proc.batch_decode(ids, skip_special_tokens=False)[0]
        return self.proc.post_process_generation(raw, task=task, image_size=crop.size)[task]


def _to_dets(found, sam: EViTSam, crop: Image.Image, tile: Tile | None, size, use_iou_score: bool) -> list[Detection]:
    """found = [(prompt, display_label, box nel crop, score)] → Detection con maschera."""
    if not found:
        return []
    offset = tile.offset if tile else (0, 0)
    cw, ch = crop.size
    boxes = np.array([[max(0, b[0]), max(0, b[1]), min(cw, b[2]), min(ch, b[3])] for _, _, b, _ in found], dtype=np.float32)
    out = []
    for (prompt, label, _, score), box, (mask, iou) in zip(found, boxes, sam.masks(sam.embed(crop), boxes, crop.size)):
        if not mask.any():
            continue
        gbox = g.clip_box(g.to_global(tuple(int(round(v)) for v in box), offset), size)
        out.append(Detection(
            prompt=prompt, display_label=label, box=gbox, mask_rle=g.encode_mask_at(mask, offset, size),
            score=iou if use_iou_score else score,
            source="tile" if tile else "full", tile_index=tile.index if tile else None,
            authoritative=g.contains(tile.core_box, g.centroid(gbox)) if tile else True,
            touches_inner_edge=g.touches_crop_edge(gbox, tile.crop_box, size) if tile else False,
        ))
    return out


def _passes(img: Image.Image):
    yield img, None
    for t in g.tiles(img.size):
        yield img.crop(t.crop_box), t


def run_b(img, vocab, ep, gd: GroundingDino, sam: EViTSam):
    t0 = time.perf_counter()
    concepts = discover(img, [img.crop(t.crop_box) for t in g.tiles(img.size)], vocab, ep)
    t1 = time.perf_counter()
    owners: dict[str, list[str]] = {}
    for c in concepts:
        for p in c.segmentation_prompts:
            owners.setdefault(p, []).append(c.display_label)
    dets, roi, t_det, t_seg = [], [], 0.0, 0.0
    for crop, tile in _passes(img):
        a = time.perf_counter()
        roi_p = [] if tile else vocab.roi_prompts  # ROI solo dal full, come in Segmenter.segment
        phrases = list(dict.fromkeys([*owners, *roi_p]))
        hits = gd.detect(crop, phrases)
        found = [(p, lab, b, s) for p, b, s in hits for lab in [*owners.get(p, []), *([ROI] if p in roi_p else [])]]
        b = time.perf_counter()
        d = _to_dets(found, sam, crop, tile, img.size, use_iou_score=False)
        t_det, t_seg = t_det + b - a, t_seg + time.perf_counter() - b
        roi += [x for x in d if x.display_label == ROI]
        dets += [x for x in d if x.display_label != ROI]
    return dets, roi, concepts, {"discovery": t1 - t0, "detection": t_det, "segmentation": t_seg}


def run_c(img, vocab, fl: Florence, sam: EViTSam):
    dets, roi, t_det, t_seg, labels = [], [], 0.0, 0.0, []
    for crop, tile in _passes(img):
        a = time.perf_counter()
        od = fl.run(crop, "<OD>")
        found = []
        for box, raw in zip(od["bboxes"], od["labels"]):
            p = next(iter(_clean([raw])), None)
            if p is None or vocab.ignores(p):
                continue
            c = vocab.resolve(p)
            found.append((p, c.display_label, box, 0.0))
            if c.display_label not in labels:
                labels.append(c.display_label)
        if tile is None:  # ROI: grounding delle frasi del piano, solo sul full
            for p in vocab.roi_prompts:
                gr = fl.run(crop, "<CAPTION_TO_PHRASE_GROUNDING>", p)
                found += [(p, ROI, box, 0.0) for box in gr["bboxes"]]
        b = time.perf_counter()
        d = _to_dets(found, sam, crop, tile, img.size, use_iou_score=True)
        t_det, t_seg = t_det + b - a, t_seg + time.perf_counter() - b
        roi += [x for x in d if x.display_label == ROI]
        dets += [x for x in d if x.display_label != ROI]
    return dets, roi, labels, {"detection": t_det, "segmentation": t_seg}


def side_at_sam(box: g.Box, size: tuple[int, int]) -> float:
    """Il lato medio del box a risoluzione SAM 3."""
    sx, sy = size[0] / SAM_SIDE, size[1] / SAM_SIDE
    x0, y0, x1, y1 = box
    return math.sqrt(max(0, (x1 - x0) / sx) * max(0, (y1 - y0) / sy))


def small_at_sam(dets: list[Detection], size: tuple[int, int]) -> int:
    """Quante detection del full sono sotto la soglia COCO di «small» a risoluzione SAM 3."""
    return sum(side_at_sam(d.box, size) < SMALL_AT_SAM for d in dets)


def candidates(o, i: int, size: tuple[int, int], threshold: float) -> list[tuple[g.Box, float]]:
    """Box e score del prompt `i` sopra `threshold`, senza maschere: i conti di
    `segmentation._instances`, anche sotto la soglia di istanza."""
    scores = o.pred_logits[i].sigmoid()
    if o.presence_logits is not None:
        scores = scores * o.presence_logits[i].sigmoid()
    keep = scores > threshold
    w, h = size
    boxes = o.pred_boxes[i][keep] * torch.tensor([w, h, w, h]).to(o.pred_boxes.device)
    return [
        (g.clip_box(tuple(int(v) for v in b), size), float(s))
        for b, s in zip(boxes.cpu().numpy(), scores[keep].cpu().numpy())
    ]


def full_pass(seg, img: Image.Image, concepts: list[Concept], roi_c: Concept) -> tuple[list[Detection], int]:
    """Il pass full di A2 (`run_pass`) e, dallo stesso forward, quanti candidati dei concetti
    (ROI esclusa) sono deboli e small: score in (WEAK_LO, THRESHOLD], lato sotto SMALL_AT_SAM."""
    from object_finder import segmentation

    seen: list[list[tuple[g.Box, float]]] = []
    inst = segmentation._instances

    def spy(o, i, size):
        seen.append(candidates(o, i, size, WEAK_LO))
        return inst(o, i, size)

    segmentation._instances = spy
    try:
        full = seg.run_pass(img, [*concepts, roi_c], img.size, None)
    finally:
        segmentation._instances = inst
    n = sum(len(c.segmentation_prompts) for c in concepts)  # i prompt della ROI vengono dopo
    weak = sum(
        s <= segmentation.THRESHOLD and side_at_sam(b, img.size) < SMALL_AT_SAM for got in seen[:n] for b, s in got
    )
    return full, weak


def collect_phrases(images: list[Path], ep: Endpoint, out: Path) -> None:
    """Frasi grezze del VLM per passata (full + tile), con i tempi. Per a2 con un VLM che
    non sta in VRAM insieme a SAM 3: prima il VLM da solo, poi a2 --phrases."""
    res = {}
    with httpx.Client(headers=ep.headers) as client:
        for p in images:
            img = g.load_image(p)
            passes, secs = [], []
            for im in [img, *(img.crop(t.crop_box) for t in g.tiles(img.size))]:
                t = time.perf_counter()
                passes.append(ask(client, ep.url, im, ep.model))
                secs.append(time.perf_counter() - t)
            res[p.stem] = {"passes": passes, "seconds": secs}
            logger.info("{}: {} frasi sul full, {:.1f}s", p.name, len(passes[0]), sum(secs))
    out.write_text(json.dumps(res, ensure_ascii=False))


def resolve(passes: list[list[str]], vocab: Vocabulary) -> list[Concept]:
    """La risoluzione di `discover`, su frasi già raccolte."""
    phrases: list[str] = []
    for got in passes:
        phrases += [p for p in got if not vocab.ignores(p) and p not in phrases]
    concepts: list[Concept] = []
    for p in phrases:
        c = vocab.resolve(p)
        if c not in concepts:
            concepts.append(c)
    return concepts


def plan(dets: list[Detection], concepts: list[Concept], size: tuple[int, int], trigger: str, weak: int = 0):
    """Il trigger di A2 sul full: (tile?, detection small a risoluzione SAM 3, concetti senza detection).

    trigger "small": tile se il full ha detection sotto la soglia COCO a risoluzione SAM 3.
    trigger "missing": anche se un concetto nominato dal VLM non ha detection nel full.
    trigger "weak": anche se il full ha almeno WEAK_MIN candidati deboli e small (`full_pass`).
    """
    n_small = small_at_sam(dets, size)
    missing = [c.display_label for c in concepts if not any(d.display_label == c.display_label for d in dets)]
    more = (trigger == "missing" and bool(missing)) or (trigger == "weak" and weak >= WEAK_MIN)
    return n_small > 0 or more, n_small, missing


def run_a2(img, vocab, disc, seg, trigger: str = "small"):
    """disc(which) → (concetti, secondi); which = "full" | "tiles". Trigger: `plan`."""
    size = img.size
    roi_c = Concept(display_label=ROI, segmentation_prompts=vocab.roi_prompts)
    concepts, t_disc = disc("full")
    t1 = time.perf_counter()
    full, weak = full_pass(seg, img, concepts, roi_c)
    roi = [d for d in full if d.display_label == ROI]
    dets = [d for d in full if d.display_label != ROI]
    t_seg = time.perf_counter() - t1
    tiled, n_small, missing = plan(dets, concepts, size, trigger, weak)
    if tiled:
        found, t = disc("tiles")
        more = [c for c in found if c not in concepts]
        b = time.perf_counter()
        dets += seg.run_pass(img, more, size, None)
        concepts += more
        for tile in g.tiles(size):
            dets += seg.run_pass(img.crop(tile.crop_box), concepts, size, tile)
        t_disc, t_seg = t_disc + t, t_seg + time.perf_counter() - b
    logger.info("{}: {} small a risoluzione SAM, {} concetti senza detection, {} candidati deboli small → {}",
                size, n_small, len(missing), weak, "tile" if tiled else "STOP")
    return dets, roi, concepts, {"discovery": t_disc, "segmentation": t_seg}, {"tiled": tiled, "small_at_sam": n_small, "missing": missing, "weak_small": weak}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=["a2", "b", "b-torch", "c", "phrases"])
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--stage2", type=Path, help="phrases: il file JSON di uscita")
    ap.add_argument("--phrases", type=Path, help="a2: frasi già raccolte con `phrases`")
    ap.add_argument("--trigger", choices=["small", "missing", "weak"], default="small", help="a2: quando scendere ai tile")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:47811/v1")
    ap.add_argument("--evit", default="l1")
    ap.add_argument("--gdino", default="model_fp16")
    a = ap.parse_args()
    if a.arch == "phrases":
        return collect_phrases(a.images, Endpoint(a.vlm_url), a.stage2)
    cache = json.loads(a.phrases.read_text()) if a.phrases else None

    if a.arch != "a2":
        import onnxruntime as ort

        ort.preload_dlls()
    vocab = Vocabulary.load(Path("vocabulary.yaml"))
    ep = Endpoint(a.vlm_url)
    t = time.perf_counter()
    if a.arch == "a2":
        from object_finder.segmentation import Segmenter

        models = {"seg": Segmenter()}
    elif a.arch in ("b", "b-torch"):
        models = {"gd": GroundingDino("onnx" if a.arch == "b" else "torch", a.gdino), "sam": EViTSam(a.evit)}
    else:
        models = {"fl": Florence(), "sam": EViTSam(a.evit)}
    logger.info("modelli caricati in {:.1f}s", time.perf_counter() - t)
    torch.cuda.reset_peak_memory_stats()

    for p in a.images:
        img = g.load_image(p)
        extra = {}
        if a.arch == "a2":
            def disc(which, img=img, stem=p.stem):
                if cache:
                    c = cache[stem]
                    sl = slice(0, 1) if which == "full" else slice(1, None)
                    return resolve(c["passes"][sl], vocab), sum(c["seconds"][sl])
                crops = [img] if which == "full" else [img.crop(t.crop_box) for t in g.tiles(img.size)]
                t = time.perf_counter()
                return discover(crops[0], crops[1:], vocab, ep), time.perf_counter() - t

            dets, roi, concepts, secs, extra = run_a2(img, vocab, disc, models["seg"], a.trigger)
            labels = [c.display_label for c in concepts]
        elif a.arch in ("b", "b-torch"):
            dets, roi, concepts, secs = run_b(img, vocab, ep, models["gd"], models["sam"])
            labels = [c.display_label for c in concepts]
        else:
            dets, roi, labels, secs = run_c(img, vocab, models["fl"], models["sam"])
        meta = {"concepts": labels, "discovery": True, "arch": a.arch, **extra,
                "seconds": {k: round(v, 2) for k, v in secs.items()}}
        stage2.save(stage2.Stage2(p.name, img.size, dets, roi, meta), stage2.path_for(a.stage2, p.stem))
        logger.info("{}: {} detection, {} roi, {} concetti, tempi {}", p.name, len(dets), len(roi), len(labels), meta["seconds"])
    logger.info("picco memoria torch: {:.2f} GiB", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    main()
