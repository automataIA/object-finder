"""Importa un subset di MVTec D2S (validation) nel formato di `bench`.

D2S (Follmann et al., ECCV 2018): 1920x1440, camera dall'alto, "every instance is labeled
comprehensively", quindi anche la precision si misura. Licenza CC BY-NC-SA 4.0: immagini
e label restano in `datasets/`, fuori da git.

La regola di selezione è fissata prima di eseguire la pipeline sul subset:
- validation: le label del test non sono pubbliche;
- fuori le scene del subset `clutter`: contengono un oggetto di disturbo non annotato, che
  un inventario class-agnostic troverebbe e che conterebbe come falso positivo;
- fuori le scene con confezioni di più pezzi annotate come un'istanza sola (rete di arance,
  casco di banane, …): CONTEXT.md conta i pezzi fisicamente separati, D2S la confezione;
- almeno MIN_OBJECTS istanze: il caso d'uso è un tavolo pieno, non due oggetti;
- una foto per scena, con seed fisso: le 30 foto di una scena sono la stessa disposizione,
  ruotata e con luci diverse.

    uv run scripts/import_d2s.py list datasets/d2s/annotations > subset.txt
    (estrai `subset.txt` dall'archivio delle immagini)
    uv run scripts/import_d2s.py write datasets/d2s/annotations datasets/d2s datasets/d2s/subset
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

MIN_OBJECTS = 4
SEED = 0
# più pezzi separati, un'istanza sola in D2S
GROUP = frozenset(
    {"banana_bundle", "oranges", "clementine", "apple_braeburn_bundle", "vine_tomatoes", "roma_vine_tomatoes"}
)


def select(coco: dict, clutter: set[int], min_objects: int = MIN_OBJECTS, seed: int = SEED) -> list[dict]:
    """Le immagini del subset, una per scena, in ordine di id."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    per_image: dict[int, list[str]] = defaultdict(list)
    for a in coco["annotations"]:
        per_image[a["image_id"]].append(names[a["category_id"]])
    scenes: dict[int, list[dict]] = defaultdict(list)
    for im in coco["images"]:
        scenes[im["id"] // 100].append(im)  # id = scena * 100 + indice nella scena

    rng = random.Random(seed)
    out = []
    for key in sorted(scenes):
        ims = sorted(scenes[key], key=lambda im: im["id"])
        if any(im["id"] in clutter or GROUP & set(per_image[im["id"]]) for im in ims):
            continue
        im = rng.choice(ims)
        if len(per_image[im["id"]]) >= min_objects:
            out.append(im)
    return out


def labels(coco: dict, image: dict) -> dict:
    """Il file di label di `bench` per una immagine D2S."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    anns = sorted((a for a in coco["annotations"] if a["image_id"] == image["id"]), key=lambda a: a["id"])
    return {
        "image": image["file_name"],
        "width": image["width"],
        "height": image["height"],
        "instances": [
            {
                "id": k,
                "label": names[a["category_id"]],
                "box": [round(a["bbox"][0]), round(a["bbox"][1]),
                        round(a["bbox"][0] + a["bbox"][2]), round(a["bbox"][1] + a["bbox"][3])],
                "mask_rle": a["segmentation"],  # già RLE COCO compresso, {"size": [h, w], "counts": str}
                "parent": None,
                "flags": [],
            }
            for k, a in enumerate(anns, start=1)
        ],
    }


def _load(annotations: Path) -> tuple[dict, list[dict]]:
    coco = json.loads((annotations / "D2S_validation.json").read_text())
    clutter = json.loads((annotations / "D2S_validation_clutter.json").read_text())
    return coco, select(coco, {im["id"] for im in clutter["images"]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="i membri dell'archivio da estrarre")
    ls.add_argument("annotations", type=Path)
    wr = sub.add_parser("write", help="immagini, label e split.yaml nel formato di bench")
    wr.add_argument("annotations", type=Path)
    wr.add_argument("images", type=Path, help="la cartella che contiene images/ estratta dall'archivio")
    wr.add_argument("out", type=Path)
    a = ap.parse_args()

    coco, chosen = _load(a.annotations)
    if a.cmd == "list":
        print("\n".join(f"images/{im['file_name']}" for im in chosen))
        return
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    for im in chosen:
        shutil.copy2(a.images / "images" / im["file_name"], a.out / "images" / im["file_name"])
        stem = Path(im["file_name"]).stem
        (a.out / "labels" / f"{stem}.json").write_text(json.dumps(labels(coco, im), indent=1))
    stems = "\n".join(f"  - {Path(im['file_name']).stem}" for im in chosen)
    (a.out / "split.yaml").write_text(
        "# MVTec D2S validation, subset di scripts/import_d2s.py. Tutto holdout: nessuna soglia\n"
        "# si tara su queste foto.\n"
        f"dev: []\nholdout:\n{stems}\n"
        "ground_truth: >-\n"
        "  MVTec D2S validation annotations, drawn by hand by the dataset authors (CC BY-NC-SA 4.0).\n"
        "  Class-agnostic metrics only: D2S labels are product names, the pipeline's are open nouns.\n"
    )
    print(f"{len(chosen)} immagini in {a.out}")


if __name__ == "__main__":
    main()
