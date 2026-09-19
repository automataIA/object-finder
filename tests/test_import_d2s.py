"""L'importer di D2S: la regola di selezione e il formato delle label."""

import importlib.util
import json
from pathlib import Path

import numpy as np

from object_finder import geometry as g
from object_finder.eval.run import load_labels

_spec = importlib.util.spec_from_file_location("import_d2s", Path(__file__).parent.parent / "scripts" / "import_d2s.py")
assert _spec and _spec.loader
d2s = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d2s)


def _rle(box, size=(40, 30)):
    m = np.zeros((size[1], size[0]), bool)
    m[box[1] : box[3], box[0] : box[2]] = True
    return g.encode_mask(m)


def _coco(scenes: dict[int, list[str]], per_scene: int = 3) -> dict:
    """Una scena = `per_scene` foto con gli stessi oggetti, id = scena * 100 + indice."""
    cats = sorted({c for objs in scenes.values() for c in objs})
    images, anns = [], []
    for s, objs in scenes.items():
        for k in range(per_scene):
            iid = s * 100 + k
            images.append({"id": iid, "file_name": f"D2S_{iid:06d}.jpg", "width": 40, "height": 30})
            for j, c in enumerate(objs):
                anns.append({"id": iid * 1000 + j, "image_id": iid, "category_id": cats.index(c),
                             "bbox": [1.4, 2.6, 10.0, 5.0], "segmentation": _rle((1, 3, 11, 8))})
    return {"images": images, "annotations": anns,
            "categories": [{"id": i, "name": c} for i, c in enumerate(cats)]}


def test_selezione_una_foto_per_scena_con_le_esclusioni():
    coco = _coco({
        8: ["kiwi"] * 4,             # tenuta
        9: ["kiwi"] * 3,             # sotto MIN_OBJECTS
        11: ["pear"] * 5,            # scena clutter
        12: ["kiwi", "oranges"] * 2,  # confezione di più pezzi
        13: ["pear", "kiwi"] * 3,    # tenuta
    })
    clutter = {1101}  # basta una foto clutter per escludere la scena intera
    chosen = d2s.select(coco, clutter)
    assert [im["id"] // 100 for im in chosen] == [8, 13]
    assert chosen == d2s.select(coco, clutter)  # seed fisso: stessa scelta


def test_label_nel_formato_di_bench(tmp_path):
    coco = _coco({8: ["kiwi", "pear"]}, per_scene=1)
    lab = d2s.labels(coco, coco["images"][0])
    assert lab["image"] == "D2S_000800.jpg" and (lab["width"], lab["height"]) == (40, 30)
    assert [i["id"] for i in lab["instances"]] == [1, 2]
    assert lab["instances"][0]["box"] == [1, 3, 11, 8]  # xywh → xyxy, arrotondato
    assert {i["label"] for i in lab["instances"]} == {"kiwi", "pear"}

    f = tmp_path / "D2S_000800.json"
    f.write_text(json.dumps(lab))
    gts = load_labels(f)
    assert len(gts) == 2 and all(gt.parent is None for gt in gts)
    assert gts[0].mask_rle is not None and g.mask_area(gts[0].mask_rle) == 50
