"""`bench --report` su un caso minimo costruito a mano: niente GPU, niente foto vere."""

import json

import numpy as np
import pytest
import yaml
from PIL import Image

from object_finder import geometry as g
from object_finder import stage2
from object_finder.eval.report import ABLATIONS, FULL, nms, report
from object_finder.types import Detection

SIZE = (2048, 1536)


def det(rect, label, source="full", tile=None, score=0.9):
    m = np.zeros((SIZE[1], SIZE[0]), bool)
    m[rect[1]:rect[3], rect[0]:rect[2]] = True
    return Detection(
        prompt=label, display_label=label, box=rect, mask_rle=g.encode_mask(m), score=score,
        source=source, tile_index=tile, authoritative=True,
    )


def test_nms_sopprime_dentro_il_concetto_non_fra_concetti():
    a = det((100, 100, 200, 200), "clip", score=0.9)
    a2 = det((102, 100, 200, 200), "clip", score=0.8)  # stesso oggetto, visto due volte
    b = det((100, 100, 200, 200), "molletta")  # altro concetto, stessa maschera
    out = nms([a, a2, b], [], SIZE)
    assert sorted((i.display_label, i.score) for i in out) == [("clip", 0.9), ("molletta", 0.9)]


def test_vista_a_primo_livello_scarta_solo_i_figli():
    s = stage2.Stage2("scena.jpg", SIZE, [det((100, 100, 600, 600), "box"), det((200, 200, 260, 260), "clip")], [], {})
    varianti = dict(ABLATIONS)
    tutte = varianti[FULL](s)
    assert sorted(i.parent_id is None for i in tutte) == [False, True]  # la clip è dentro la scatola
    assert [i.display_label for i in varianti["top-level instances only"](s)] == ["box"]


@pytest.mark.parametrize(("split", "extra", "avvertenze"), [
    ("dev", {}, ["tuned on the dev images", "provenance not declared"]),
    ("holdout", {"ground_truth": "Drawn by hand."},
     ["> - No threshold was tuned on the `holdout` images.", "> - Drawn by hand."]),
])
def test_report_end_to_end(tmp_path, split, extra, avvertenze):
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    Image.new("RGB", SIZE, "white").save(data / "images" / "scena.jpg")
    (data / "split.yaml").write_text(yaml.safe_dump({"dev": [], "holdout": [], split: ["scena"], **extra}))

    oggetti = [(100, 100, 200, 200), (400, 100, 500, 200)]
    dets = [det(r, "clip") for r in oggetti] + [det(oggetti[0], "clip", source="tile", tile=0)]
    stage2.save(
        stage2.Stage2("scena.jpg", SIZE, dets, [], {"discovery": True, "seconds": {"segmentation": 1.0}}),
        stage2.path_for(tmp_path / "s2", "scena"),
    )
    (data / "labels").mkdir()
    (data / "labels" / "scena.json").write_text(json.dumps({
        "image": "scena.jpg", "width": SIZE[0], "height": SIZE[1],
        "instances": [
            {"id": k, "label": "clip", "box": list(r), "mask_rle": d.mask_rle, "parent": None, "flags": []}
            for k, (r, d) in enumerate(zip(oggetti, dets))
        ],
    }))

    md = report(data, split, tmp_path / "s2", [], tmp_path / "rep").read_text()
    assert all(a in md for a in avvertenze)  # avvertenze dai dati, non fisse
    assert "bootstrapped" not in md
    assert "## Instances per image" not in md  # una foto sola, e con label
    assert "fewer than 3 labelled images" in md

    riga = next(line for line in md.splitlines() if line.startswith("| **object-finder (full)**"))
    assert "| 1.000 | 1.000 | 1.000 |" in riga  # P, R, F1
    assert "Tiling + mask NMS" in md and "− table ROI" in md
    assert "| `suppress` |" in md and "**0.7: 1.000**" in md  # default in grassetto
    assert (tmp_path / "rep" / "errors" / "scena.jpg").exists()
