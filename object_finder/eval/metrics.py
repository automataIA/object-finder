"""Metriche di inventario.

Il conteggio da solo si autoinganna: 4 rondelle reali, 3 trovate + 1 duplicata dà
conteggio 4 e metrica perfetta, con dentro un'omissione **e** un'allucinazione.
Per questo tutto qui si appoggia a un matching 1-a-1 fra istanze.
"""

from __future__ import annotations

import io
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass, field

import numpy as np

from object_finder.geometry import box_ios, box_iou, mask_area

IOU_MATCH = 0.5
BANDS = [("tiny", 0, 32**2), ("small", 32**2, 96**2), ("medium", 96**2, 256**2), ("large", 256**2, 10**12)]


@dataclass
class GT:
    """Istanza annotata a mano.

    `id` è stabile e **non** posizionale: `parent` ci punta, così cancellare
    un'istanza in mezzo non riscrive in silenzio le relazioni delle altre.
    """

    id: int
    label: str
    box: tuple[int, int, int, int]
    parent: int | None = None
    flags: list[str] = field(default_factory=list)
    mask_rle: dict | None = None

    @property
    def area(self) -> int:
        return (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])


def match(preds, gts, iou: float = IOU_MATCH) -> list[tuple[int, int]]:
    """Greedy 1-a-1 sul miglior IoU. Ogni GT e ogni predizione usati al più una volta."""
    pairs = sorted(
        (
            (box_iou(p.box, g.box), pi, gi)
            for pi, p in enumerate(preds)
            for gi, g in enumerate(gts)
        ),
        reverse=True,
    )
    used_p, used_g, out = set(), set(), []
    for score, pi, gi in pairs:
        if score < iou or pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        out.append((pi, gi))
    return out


def classify(preds, gts, iou: float = IOU_MATCH) -> dict[str, list]:
    """Ogni predizione e ogni GT nella sua classe d'errore, per indice.

    È la definizione unica: `evaluate` ne conta le liste, la galleria d'errori di
    `bench --report` le disegna. `gts` arriva già senza le istanze `ignore`.
    """
    m = match(preds, gts, iou)
    matched_p = {pi for pi, _ in m}
    matched_g = {gi for _, gi in m}

    # duplicato: predizione non appaiata che copre comunque un GT già preso
    dup = [
        pi
        for pi, p in enumerate(preds)
        if pi not in matched_p
        and any(box_ios(p.box, gts[gi].box) >= 0.7 for gi in matched_g)
    ]
    # fusione: GT mancato ma inghiottito da una predizione nettamente più grande.
    # Non si richiede che quella predizione ne abbia appaiato un altro: la maschera
    # che fonde due oggetti vicini spesso non raggiunge IoU 0.5 con *nessuno* dei due,
    # e quel caso — il peggiore — resterebbe invisibile.
    merged = [
        gi
        for gi, g in enumerate(gts)
        if gi not in matched_g
        and any(
            box_ios(g.box, p.box) >= 0.7
            and (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]) > 1.5 * g.area
            for p in preds
        )
    ]
    return {
        "pairs": m,
        "fp": [pi for pi in range(len(preds)) if pi not in matched_p],
        "fn": [gi for gi in range(len(gts)) if gi not in matched_g],
        "dup": dup,
        "merged": merged,
    }


def evaluate(preds, gts, iou: float = IOU_MATCH) -> dict:
    """`preds` = Instance, `gts` = GT. Gli oggetti con flag `ignore` escono da tutto."""
    keep = [i for i, g in enumerate(gts) if "ignore" not in g.flags]
    gts = [gts[i] for i in keep]

    c = classify(preds, gts, iou)
    m = c["pairs"]
    matched_g = {gi for _, gi in m}
    tp, fp, fn = len(m), len(c["fp"]), len(c["fn"])
    dup, merged = len(c["dup"]), len(c["merged"])

    band = {}
    for name, lo, hi in BANDS:
        idx = [gi for gi, g in enumerate(gts) if lo <= g.area < hi]
        if idx:
            band[name] = (sum(gi in matched_g for gi in idx), len(idx))

    # nesting: fra le coppie appaiate, il genitore predetto è il genitore vero?
    # Si traduce l'id di predizione nell'id di GT a cui quella predizione è appaiata,
    # e si confrontano id con id: gli indici di lista cambiano appena una GT viene
    # cancellata o filtrata da `ignore`.
    # Si conta anche il caso opposto — la predizione dichiara un genitore dove la GT
    # è radice — altrimenti inventare annidamenti non costa niente. Un genitore
    # predetto che non è appaiato a nessuna GT non è confermabile e conta come errore.
    pred_to_gt = {preds[pi].id: gts[gi].id for pi, gi in m}
    nest_total = nest_ok = 0
    for pi, gi in m:
        truth, claimed = gts[gi].parent, preds[pi].parent_id
        if truth is None and claimed is None:
            continue
        nest_total += 1
        nest_ok += truth == pred_to_gt.get(claimed)

    # categoria: fra le coppie appaiate, la label è quella giusta (o fra le candidate)?
    label_ok = sum(
        gts[gi].label in [preds[pi].display_label, *preds[pi].candidate_labels] for pi, gi in m
    )

    pc, gc = Counter(p.display_label for p in preds), Counter(g.label for g in gts)
    keys = set(pc) | set(gc)
    count_abs, count_keys = sum(abs(pc[k] - gc[k]) for k in keys), len(keys)

    counts = {
        "n_pred": len(preds),
        "n_gt": len(gts),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dup": dup,
        "merged": merged,
        "label_ok": label_ok,
        "nest_ok": nest_ok,
        "nest_total": nest_total,
        "band": band,
        "count_abs": count_abs,
        "count_keys": count_keys,
    }
    return counts | rates(counts)


def rates(c: dict) -> dict:
    """Conteggi → rapporti. Unica definizione di ogni metrica.

    Esiste perché `aggregate` calcolava i propri rapporti a parte, e due di quelli
    (`recall_by_size`, `nesting_accuracy`) finivano macro-mediati sulle foto pur
    dichiarando la micro-media: una foto con 3 oggetti pesava quanto una con 80.
    Sommando i conteggi e derivando qui, il problema non si può ripresentare.
    """
    tp, n_pred, n_gt = c["tp"], c["n_pred"], c["n_gt"]
    return {
        "precision": tp / n_pred if n_pred else 0.0,
        "recall": tp / n_gt if n_gt else 0.0,
        "f1": 2 * tp / (2 * tp + c["fp"] + c["fn"]) if tp else 0.0,
        "duplicate_rate": c["dup"] / n_pred if n_pred else 0.0,
        "merge_rate": c["merged"] / n_gt if n_gt else 0.0,
        "recall_by_size": {k: hit / tot for k, (hit, tot) in c["band"].items()},
        "label_accuracy": c["label_ok"] / tp if tp else 0.0,
        "nesting_accuracy": c["nest_ok"] / c["nest_total"] if c["nest_total"] else None,
        "count_mae": c["count_abs"] / c["count_keys"] if c["count_keys"] else 0.0,
    }


def aggregate(per_image: list[dict]) -> dict:
    """Micro-media: le istanze pesano, non le foto. Una foto con 3 oggetti non vale
    quanto una con 80. Si sommano i conteggi e si deriva con `rates`, la stessa
    funzione usata per la singola foto."""
    if not per_image:
        return {}
    total: dict[str, object] = {k: sum(d[k] for d in per_image) for k in per_image[0] if k not in ("band",) and isinstance(per_image[0][k], int)}
    total["band"] = {
        name: (
            sum(d["band"][name][0] for d in per_image if name in d["band"]),
            sum(d["band"][name][1] for d in per_image if name in d["band"]),
        )
        for name, _, _ in BANDS
        if any(name in d["band"] for d in per_image)
    }
    return {"images": len(per_image)} | total | rates(total)


def mask_ap(images: list[tuple[list, list[GT], tuple[int, int]]]) -> dict[str, float]:
    """AP COCO sulle maschere (pycocotools), su tutte le foto insieme.

    **Class-agnostic**: una sola categoria. Il vocabolario è aperto e le label vere sono
    scritte a mano, quindi «busta» contro «envelope» farebbe crollare un AP per classe
    senza che la geometria sia sbagliata. Localizzare e nominare si misurano separati:
    qui la geometria, in `label_accuracy` il nome.

    Le GT `ignore` diventano `iscrowd`: una predizione che ci cade sopra non è né vera
    né falsa, che è il significato di `ignore` anche in `evaluate`. Le immagini con GT
    senza maschera restano fuori (le label vecchie avevano solo il box).
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    imgs, gt_ann, dt_ann = [], [], []
    for img_id, (preds, gts, (w, h)) in enumerate(images, start=1):
        if any(gt.mask_rle is None for gt in gts):
            continue
        imgs.append({"id": img_id, "width": w, "height": h})
        # id da 1: COCOeval usa 0 come «non appaiato»
        for gt in gts:
            assert gt.mask_rle is not None  # le foto con GT senza maschera sono saltate sopra
            gt_ann.append({
                "id": len(gt_ann) + 1, "image_id": img_id, "category_id": 1,
                "segmentation": gt.mask_rle, "area": float(mask_area(gt.mask_rle)),
                "bbox": [gt.box[0], gt.box[1], gt.box[2] - gt.box[0], gt.box[3] - gt.box[1]],
                "iscrowd": int("ignore" in gt.flags),
            })
        for p in preds:
            dt_ann.append({
                "id": len(dt_ann) + 1, "image_id": img_id, "category_id": 1,
                "segmentation": p.mask_rle, "area": float(mask_area(p.mask_rle)),
                "bbox": [p.box[0], p.box[1], p.box[2] - p.box[0], p.box[3] - p.box[1]],
                "score": float(p.score), "iscrowd": 0,
            })
    if not imgs:
        return {}

    cats = [{"id": 1, "name": "object"}]
    with redirect_stdout(io.StringIO()):  # pycocotools stampa su stdout
        coco_gt, coco_dt = COCO(), COCO()
        # gli stub di typeshed vogliono anche file_name e supercategory, che a COCOeval non servono
        coco_gt.dataset = {"images": imgs, "annotations": gt_ann, "categories": cats}  # pyright: ignore[reportAttributeAccessIssue]
        coco_dt.dataset = {"images": imgs, "annotations": dt_ann, "categories": cats}  # pyright: ignore[reportAttributeAccessIssue]
        coco_gt.createIndex()
        coco_dt.createIndex()
        e = COCOeval(coco_gt, coco_dt, "segm")
        e.params.maxDets = [1000]  # il default 100 taglierebbe gli inventari più densi
        e.evaluate()
        e.accumulate()

    # ty non usa lo stub di typeshed: legge `eval` dal sorgente, un dict dai valori misti
    prec = e.eval["precision"][:, :, 0, :, 0]  # [IoU, recall, area]; area 0=all 1=S 2=M 3=L  # ty: ignore[not-subscriptable, invalid-argument-type]

    def ap(x: np.ndarray) -> float:
        v = x[x > -1]
        return float(v.mean()) if v.size else float("nan")

    return {
        "mask_ap": ap(prec[:, :, 0]),
        "mask_ap50": ap(prec[0, :, 0]),
        "mask_ap75": ap(prec[5, :, 0]),
        "mask_ap_small": ap(prec[:, :, 1]),
        "mask_ap_medium": ap(prec[:, :, 2]),
        "mask_ap_large": ap(prec[:, :, 3]),
    }


def bootstrap_ci(
    per_image: list[dict], key: str = "f1", n: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float] | None:
    """Intervallo percentile ricampionando le **foto**, non le istanze.

    Le istanze di una foto non sono indipendenti — stessa luce, stessa scena, stessi
    errori sistematici — e ricampionarle darebbe intervalli falsamente stretti. Sotto 3
    foto l'intervallo non ha senso e si restituisce None: meglio «n/d» che un numero.
    """
    if len(per_image) < 3:
        return None
    rng = np.random.default_rng(seed)
    k = len(per_image)
    vals = [aggregate([per_image[i] for i in rng.integers(0, k, k)])[key] for _ in range(n)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
