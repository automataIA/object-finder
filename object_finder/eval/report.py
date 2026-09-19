"""`bench --report`: ablation e baseline sulle detection congelate dello stage 2.

Ogni riga della tabella riusa le **stesse** maschere di SAM 3 (`stage2.py`) e cambia
solo la riconciliazione: la differenza fra due righe è il metodo, non il rumore di
una seconda inferenza. Gira su CPU in secondi.

Il report è in inglese perché è il documento che si mostra fuori; le immagini della
galleria d'errori restano in `out/`, che non si pubblica.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import yaml
from loguru import logger
from PIL import Image, ImageDraw

from object_finder import geometry as g
from object_finder import stage2
from object_finder.eval.metrics import BANDS, aggregate, bootstrap_ci, classify, evaluate, mask_ap
from object_finder.eval.run import _split, load_labels
from object_finder.reconcile import DEFAULT, Params, _inside, reconcile, roi_array
from object_finder.types import Detection, Instance

Variant = Callable[[stage2.Stage2], list[Instance]]

GALLERY_SIDE = 2048
COLOURS = {"tp": (40, 200, 60), "fp": (255, 150, 0), "dup": (230, 0, 230), "fn": (230, 20, 20)}


def nms(dets: list[Detection], roi: list[Detection], size: tuple[int, int], iou: float = 0.5) -> list[Instance]:
    """Baseline: NMS greedy sulle maschere, per concetto, per score decrescente.

    È ciò che si fa di solito con le detection da tile. Riceve lo stesso filtro ROI
    della pipeline, così il confronto isola la riconciliazione e non il tavolo.
    """
    roi_rle = g.encode_mask(roi_array(roi, size))
    groups: dict[str, list[Detection]] = defaultdict(list)
    for d in dets:
        if _inside(d.mask_rle, roi_rle, DEFAULT):
            groups[d.display_label].append(d)
    kept: list[Detection] = []
    for ds in groups.values():
        mine: list[Detection] = []
        for d in sorted(ds, key=lambda x: -x.score):
            if all(g.box_iou(d.box, k.box) == 0 or g.mask_iou(d.mask_rle, k.mask_rle) < iou for k in mine):
                mine.append(d)
        kept += mine
    return [
        Instance(id=i, display_label=d.display_label, box=d.box, mask_rle=d.mask_rle, score=d.score)
        for i, d in enumerate(kept)
    ]


def _ours(p: Params) -> Variant:
    return lambda s: reconcile(s.dets, s.roi, s.size, p)


BASELINES: list[tuple[str, Variant]] = [
    ("SAM 3 on full image + mask NMS", lambda s: nms([d for d in s.dets if d.source == "full"], s.roi, s.size)),
    ("Tiling + mask NMS", lambda s: nms(s.dets, s.roi, s.size)),
]
FULL = "**object-finder (full)**"
ABLATIONS: list[tuple[str, Variant]] = [
    (FULL, _ours(DEFAULT)),
    # Una vista, non un passo tolto: contro una GT piatta (D2S) i figli annidati — il
    # chicco stampato sulla confezione — sono per forza falsi positivi.
    ("top-level instances only", lambda s: [i for i in reconcile(s.dets, s.roi, s.size, DEFAULT) if i.parent_id is None]),
    ("− tiling (full-image pass only)", _ours(replace(DEFAULT, tiles=False))),
    ("− core-box ownership", _ours(replace(DEFAULT, ownership=False))),
    ("IoU dedup instead of IoS", _ours(replace(DEFAULT, dedup_metric="iou", suppress=0.5))),
    ("− seam stitching", _ours(replace(DEFAULT, stitch=False))),
    ("full-image mask may bridge groups", _ours(replace(DEFAULT, full_as_bridge=True))),
    ("− table ROI", _ours(replace(DEFAULT, roi=False))),
    ("− cross-concept merge", _ours(replace(DEFAULT, merge_ambiguous=False))),
]


# Una soglia per riga, le altre ai default. Non è una ricerca: con una o due foto
# etichettate scegliere il massimo di questa tabella sarebbe overfitting, e la tabella
# serve all'opposto — mostrare se il default sta su un plateau o su un filo.
SWEEP: dict[str, list[float]] = {
    "suppress": [0.5, 0.6, 0.7, 0.8, 0.9],
    "ios_nest": [0.75, 0.8, 0.85, 0.9, 0.95],
    "area_ratio_nest": [0.3, 0.4, 0.5, 0.6, 0.7],
    "roi_coverage": [0.05, 0.1, 0.2, 0.3, 0.4],
    "stitch_band": [0.7, 0.8, 0.85, 0.9, 0.95],
}


def _sensitivity(pairs) -> dict[str, list[tuple[float, float]]]:
    """`pairs` = [(Stage2, GT)] delle foto etichettate → F1 per ogni valore di SWEEP."""
    return {
        name: [
            (v, aggregate([evaluate(reconcile(s.dets, s.roi, s.size, replace(DEFAULT, **{name: v})), gts)
                           for s, gts in pairs])["f1"])
            for v in values
        ]
        for name, values in SWEEP.items()
    }


def _likely_dups(insts: list[Instance], iou: float = 0.5) -> int:
    """Coppie con la stessa label e maschere sovrapposte: duplicati quasi certi, senza GT."""
    by: dict[str, list[Instance]] = defaultdict(list)
    for i in insts:
        by[i.display_label].append(i)
    return sum(
        1
        for xs in by.values()
        for a in range(len(xs))
        for b in range(a + 1, len(xs))
        if g.box_iou(xs[a].box, xs[b].box) > 0 and g.mask_iou(xs[a].mask_rle, xs[b].mask_rle) >= iou
    )


def _run(variant: Variant, s: stage2.Stage2) -> tuple[list[Instance], float]:
    t0 = time.perf_counter()
    out = variant(s)
    return out, time.perf_counter() - t0


def _gallery(img: Image.Image, preds: list[Instance], gts, out: Path) -> None:
    """TP verde, FP arancio, duplicato magenta, mancato rosso. Solo box: resta leggibile
    a 2048 px con 80 oggetti, le maschere colorate no."""
    keep = [x for x in gts if "ignore" not in x.flags]
    c = classify(preds, keep)
    scale = GALLERY_SIDE / max(img.size)
    small = img.convert("RGB").resize((round(img.size[0] * scale), round(img.size[1] * scale)))
    draw = ImageDraw.Draw(small)
    dup = set(c["dup"])
    items = [(preds[pi].box, "tp") for pi, _ in c["pairs"]]
    items += [(preds[pi].box, "dup" if pi in dup else "fp") for pi in c["fp"]]
    items += [(keep[gi].box, "fn") for gi in c["fn"]]
    for box, kind in items:
        draw.rectangle([round(v * scale) for v in box], outline=COLOURS[kind], width=4 if kind == "tp" else 6)
    out.parent.mkdir(parents=True, exist_ok=True)
    small.save(out, quality=88)


def _f(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _ci(ci: tuple[float, float] | None) -> str:
    return "" if ci is None else f" [{ci[0]:.3f}, {ci[1]:.3f}]"


def report(data: Path, split: str, stage2_dir: Path, extra: list[Path], out: Path) -> Path:
    runs = {stage2_dir: sorted(stage2_dir.glob(f"*{stage2.SUFFIX}"))} | {
        d: sorted(d.glob(f"*{stage2.SUFFIX}")) for d in extra
    }
    for d, files in runs.items():
        if not files:
            raise SystemExit(f"nessun file *{stage2.SUFFIX} in {d}: esegui `find --stage2 {d}`")
    cached = {f: stage2.load(f) for files in runs.values() for f in files}
    labelled = set(_split(data, split))

    variants: list[tuple[str, Path, Variant]] = [(n, stage2_dir, v) for n, v in BASELINES + ABLATIONS]
    for d in extra:
        meta = cached[runs[d][0]].meta
        what = "seed vocabulary, no VLM discovery" if meta.get("discovery") is False else d.name
        variants.append((f"{FULL.strip('*')} · {what}", d, _ours(DEFAULT)))

    logger.disable("object_finder.reconcile")  # centinaia di righe per variante
    try:
        rows, counts_by_variant, full_preds = [], {}, {}
        for name, d, variant in variants:
            per_image, ap_in, secs, counts = [], [], [], {}
            for f in runs[d]:
                s = cached[f]
                preds, sec = _run(variant, s)
                secs.append(sec)
                stem = Path(s.image).stem
                counts[stem] = len(preds)
                if name == FULL:
                    full_preds[stem] = (s, preds)
                lab = data / "labels" / f"{stem}.json"
                if stem in labelled and lab.exists():
                    gts = load_labels(lab)
                    per_image.append(evaluate(preds, gts))
                    ap_in.append((preds, gts, s.size))
            counts_by_variant[name] = counts
            agg = aggregate(per_image) if per_image else {}
            rows.append((name, agg, mask_ap(ap_in) if ap_in else {}, bootstrap_ci(per_image), sum(secs) / len(secs)))
            logger.info("{}: F1 {}", name, _f(agg.get("f1")))
        pairs = [
            (s, load_labels(data / "labels" / f"{stem}.json"))
            for stem, (s, _) in full_preds.items()
            if stem in labelled and (data / "labels" / f"{stem}.json").exists()
        ]
        sens = _sensitivity(pairs) if pairs else {}
    finally:
        logger.enable("object_finder.reconcile")

    # galleria d'errori: solo la pipeline completa, solo le foto con label
    for stem, (s, preds) in full_preds.items():
        lab = data / "labels" / f"{stem}.json"
        if stem in labelled and lab.exists():
            _gallery(g.load_image(data / "images" / s.image), preds, load_labels(lab), out / "errors" / f"{stem}.jpg")

    md = _markdown(rows, sens, counts_by_variant, full_preds, cached, runs[stage2_dir], labelled, data, split)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.md"
    path.write_text(md)
    logger.info("report: {}", path)
    return path


def _ground_truth(data: Path) -> str:
    """Da dove viene la GT. La dichiara `split.yaml` (`ground_truth:`): cambia da un dataset
    all'altro, e cambia che cosa vogliono dire i numeri."""
    f = data / "split.yaml"
    declared = yaml.safe_load(f.read_text()).get("ground_truth") if f.exists() else None
    return declared or "Ground-truth provenance not declared (`ground_truth:` in `split.yaml`)."


def _markdown(rows, sens, counts_by_variant, full_preds, cached, main_files, labelled, data, split) -> str:
    n_img = max((r[1].get("images", 0) for r in rows), default=0)
    tuning = (
        "The thresholds were tuned on the dev images: dev numbers are optimistic. "
        "Holdout numbers are the ones to quote, measured once, at the end."
        if split == "dev"
        else f"No threshold was tuned on the `{split}` images."
    )
    lines = [
        "# object-finder — ablations and baselines",
        "",
        f"Stage-2 detections are frozen: every row reconciles the **same** SAM 3 masks, so row "
        f"differences come from reconciliation alone. Split `{split}`: {n_img} labelled image(s) "
        f"(`{data}/labels`). Matching: greedy 1-to-1, box IoU ≥ 0.5. Mask AP: COCO, class-agnostic.",
        "",
        "> **Read with care.**",
        f"> - {tuning}",
        f"> - {_ground_truth(data)}",
        *(["> - With fewer than 3 labelled images there is no confidence interval (`n/a`)."] if n_img < 3 else []),
        "",
        "## Quality",
        "",
        "| Variant | P | R | F1 [95% CI] | mask AP | AP50 | dup rate | merge rate | label acc | nesting | count MAE | reconcile s/img |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, a, ap, ci, sec in rows:
        if not a:
            lines.append(f"| {name} | " + " | ".join(["—"] * 10) + f" | {sec:.2f} |")
            continue
        lines.append(
            f"| {name} | {a['precision']:.3f} | {a['recall']:.3f} | {a['f1']:.3f}{_ci(ci)} | "
            f"{_f(ap.get('mask_ap'))} | {_f(ap.get('mask_ap50'))} | {a['duplicate_rate']:.3f} | "
            f"{a['merge_rate']:.3f} | {a['label_accuracy']:.3f} | {_f(a['nesting_accuracy'], 2)} | "
            f"{a['count_mae']:.2f} | {sec:.2f} |"
        )

    lines += ["", "## Recall by object size", "", "| Variant | " + " | ".join(n for n, _, _ in BANDS) + " |",
          "|---|" + "---|" * len(BANDS)]
    for name, a, *_ in rows:
        if a:
            r = a["recall_by_size"]
            lines.append(f"| {name} | " + " | ".join(_f(r.get(n), 2) for n, _, _ in BANDS) + " |")

    if sens:
        lines += ["", "## Threshold sensitivity (F1)", "",
                  "One threshold moves, the others stay at their default (**bold**). A flat row "
                  "means the default is not on a knife-edge; it does not license picking the "
                  "maximum on so few images.", "",
                  "| Threshold | F1 by value |", "|---|---|"]
        for name, pts in sens.items():
            cells = [
                f"**{v:g}: {f1:.3f}**" if v == getattr(DEFAULT, name) else f"{v:g}: {f1:.3f}"
                for v, f1 in pts
            ]
            lines.append(f"| `{name}` | " + " · ".join(cells) + " |")

    stems = sorted(counts_by_variant[FULL])
    if not set(stems) <= labelled:  # tutte con label: la tabella principale dice già tutto
        lines += ["", "## Instances per image (no ground truth needed)", "",
              "Unlabelled images cannot give precision or recall, but a variant that collapses or "
              "explodes the count is visible here.", "",
              "| Variant | " + " | ".join(f"`{s}`" + (" (GT)" if s in labelled else "") for s in stems) + " |",
              "|---|" + "---|" * len(stems)]
        for name, counts in counts_by_variant.items():
            lines.append(f"| {name} | " + " | ".join(str(counts.get(s, "—")) for s in stems) + " |")

    lines += ["", "## Full pipeline, per image", "",
          "| Image | raw dets | instances | likely dup pairs | fragments | stitched | nested | discovery s | SAM 3 s | reconcile s |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for f in main_files:
        s = cached[f]
        stem = Path(s.image).stem
        preds = full_preds[stem][1]
        sec = s.meta.get("seconds", {})
        lines.append(
            f"| `{s.image}` | {len(s.dets)} | {len(preds)} | {_likely_dups(preds)} | "
            f"{sum('fragment' in i.flags for i in preds)} | {sum('stitched' in i.flags for i in preds)} | "
            f"{sum(i.parent_id is not None for i in preds)} | {_f(sec.get('discovery'), 1)} | "
            f"{_f(sec.get('segmentation'), 1)} | {_f(sec.get('reconcile'), 2)} |"
        )

    lines += ["", "Error gallery (local only, never published): `errors/<image>.jpg` — "
          "green TP, orange FP, magenta duplicate, red missed.", ""]
    return "\n".join(lines)
