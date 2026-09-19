"""Esecuzione dell'eval su uno split.

Il tuning si fa su `dev`. `holdout` si guarda alla fine: tarare e riportare sulle
stesse foto misura la memoria, non il metodo.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from loguru import logger

from object_finder import geometry as g
from object_finder.eval.metrics import GT, aggregate, evaluate
from object_finder.types import Instance


def _split(data: Path, name: str) -> list[str]:
    f = data / "split.yaml"
    if not f.exists():
        stems = sorted(p.stem for p in (data / "images").iterdir() if p.suffix.lower() in g.IMAGE_EXT)
        logger.warning("nessuno split.yaml: uso tutte le {} immagini come '{}'", len(stems), name)
        return stems
    return list(yaml.safe_load(f.read_text())[name])


def load_labels(path: Path) -> list[GT]:
    raw = json.loads(path.read_text())
    inst = raw["instances"]
    if inst and "id" in inst[0]:
        pass
    elif inst:
        raise ValueError(
            f"{path}: schema di label vecchio, senza `id`. `parent` era posizionale e "
            "cancellare un'istanza spostava in silenzio le relazioni delle altre. "
            "Ricrea il file con `bench --bootstrap` (dopo averlo spostato via)."
        )
    gts = [
        GT(
            id=i["id"],
            label=i["label"],
            box=tuple(i["box"]),
            parent=i.get("parent"),
            flags=list(i.get("flags") or []),
            mask_rle=i.get("mask_rle"),
        )
        for i in inst
    ]
    ids = {g.id for g in gts}
    if len(ids) != len(gts):
        raise ValueError(f"{path}: id duplicati")
    orfani = {g.parent for g in gts if g.parent is not None} - ids
    if orfani:
        raise ValueError(f"{path}: `parent` che non esistono: {sorted(orfani)}")
    if any(g.parent == g.id for g in gts):
        raise ValueError(f"{path}: un'istanza è genitore di sé stessa")
    return gts


def load_predictions(path: Path) -> list[Instance]:
    raw = json.loads(path.read_text())
    return [Instance(**i) for i in raw["instances"]]


def prefill(instances: list[dict]) -> list[dict]:
    """Istanze di un inventario → istanze di label, da correggere a mano.

    Unica conversione: la usano `bench --bootstrap` e l'editor, che pre-compila una foto
    ancora senza label.
    """
    return [
        {
            "id": i["id"],
            "label": i["display_label"],
            # il box si deriva dalla maschera: sono la stessa cosa, e tenerli indipendenti
            # li lascia divergere (due box delle predizioni escono già dall'immagine).
            "box": list(g.mask_to_box(g.decode_mask(i["mask_rle"]))),
            "mask_rle": i["mask_rle"],
            "parent": i["parent_id"],
            "flags": [],  # occluded / truncated / pile / ambiguous / ignore
        }
        for i in instances
    ]


def bootstrap(data: Path, out: Path) -> None:
    """Scrive label pre-compilate dall'output della pipeline: si corregge, non si disegna.

    Non sovrascrive mai un file esistente: le correzioni fatte a mano sono il dato
    più costoso del progetto.
    """
    labels = data / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    for pred in sorted(out.glob("*.json")):
        target = labels / pred.name
        if target.exists():
            skipped += 1
            continue
        inv = json.loads(pred.read_text())
        target.write_text(
            json.dumps(
                {
                    "image": inv["image"],
                    "width": inv["width"],
                    "height": inv["height"],
                    "instances": prefill(inv["instances"]),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        written += 1
    logger.info("label pre-compilate: {} scritte, {} già esistenti (non toccate)", written, skipped)


def _fmt(d: dict) -> str:
    bands = "  ".join(f"{k} {v:.2f}" for k, v in d.get("recall_by_size", {}).items())
    nest = "n/d" if d.get("nesting_accuracy") is None else f"{d['nesting_accuracy']:.2f}"
    return (
        f"  istanze   pred {d['n_pred']:<5} gt {d['n_gt']:<5}\n"
        f"  P/R/F1    {d['precision']:.3f} / {d['recall']:.3f} / {d['f1']:.3f}\n"
        f"  recall x dimensione   {bands}\n"
        f"  duplicati {d['duplicate_rate']:.3f}   fusioni {d['merge_rate']:.3f}\n"
        f"  label     {d['label_accuracy']:.3f}   nesting {nest}   count MAE {d['count_mae']:.2f}"
    )


def bench(data: Path, split: str, out: Path) -> None:
    stems = _split(data, split)
    per_image = []
    for stem in stems:
        pred_f, lab_f = out / f"{stem}.json", data / "labels" / f"{stem}.json"
        if not pred_f.exists():
            logger.warning("{}: nessuna predizione in {} — esegui prima `find`", stem, out)
            continue
        if not lab_f.exists():
            logger.warning("{}: nessuna label in {} — esegui `bench --bootstrap` e correggi", stem, data / "labels")
            continue
        d = evaluate(load_predictions(pred_f), load_labels(lab_f))
        per_image.append(d)
        logger.debug("{}: F1 {:.3f}", stem, d["f1"])

    if not per_image:
        logger.error("nessuna coppia predizione/label: niente da misurare")
        return
    print(f"\nsplit '{split}' — {len(per_image)}/{len(stems)} immagini misurate")
    print(_fmt(aggregate(per_image)))
